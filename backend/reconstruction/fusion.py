"""v3: görünüm başına nokta bulutlarını tek temiz baş yüzeyine birleştirme (görselleştirme / iç kullanım).

Sözleşmedeki ``VggtBundle`` değişmez; bu modül bundle'ı okur ve şunları üretir:
  1. Kenar temizleme: derinliğin sıçradığı ve baş maskesi sınırındaki "uçuşan" pikseller atılır.
  2. Güvene göre seçim: aynı bölgeyi birden çok görünüm görüyorsa, o bölgede skoru (model güveni x
     yüzeye bakış açısı) en yüksek görünüm kalır; diğer katmanlar atılır.
  3. Renk eşitleme: her görünümün renk kazancı, örtüşen bölgede ön (veya komşu) görünüme eşitlenir.
  4. Aykırı nokta temizliği ve Poisson yüzey (mesh) çıkarma (Open3D).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.contracts import VggtBundle, ViewObservation
from backend.reconstruction.alignment import NEIGHBOR_REFERENCE, face_diameter


@dataclass(frozen=True)
class FusionConfig:
    conf_percentile: float = 20.0       # görünüm içi en düşük güvenli %20 atılır (v2 ile aynı)
    white_threshold: int = 250          # model girdisinde beyaz = arka plan
    edge_erode_px: int = 2              # baş maskesi sınırından içeri bu kadar piksel atılır
    depth_jump_rel: float = 0.02        # komşu piksele göre derinlik sıçraması > %2 → uçuşan nokta
    min_view_cos: float = 0.17          # yüzeye 80°'den sığ bakılan noktalar atılır
    voxel_frac: float = 0.02            # seçim hücresi = yüz çapının %2'si
    color_gain_limits: tuple[float, float] = (0.7, 1.4)
    outlier_neighbors: int = 20
    outlier_std_ratio: float = 2.0
    poisson_depth: int = 8               # 9: daha çok delik ve 4-5 kat yavaş (kisi3: açık kenar %1.5 → %0.2)
    poisson_threads: int = -1            # A/B runner uses 1 to reduce parallel Poisson variation
    mesh_density_quantile: float = 0.02  # Poisson'un düşük yoğunluklu (uydurulmuş) bölgeleri atılır
    mesh_max_dist_frac: float = 0.05     # noktalara bu uzaklıktan (çap oranı) uzak yüzey atılır
    mesh_max_triangles: int = 300_000


@dataclass
class FusedHead:
    points: np.ndarray        # [N,3] float32, dünya (ön kamera) uzayı
    colors: np.ndarray        # [N,3] uint8
    view_ids: np.ndarray      # [N] uint8, bundle.views sırası
    normals: np.ndarray       # [N,3] float32
    diameter: float
    stats: dict = field(default_factory=dict)
    mesh_vertices: np.ndarray | None = None   # [V,3] float32
    mesh_faces: np.ndarray | None = None      # [F,3] int32
    mesh_colors: np.ndarray | None = None     # [V,3] uint8


# ---------------------------------------------------------------------------------------------- yardımcılar
def _camera(view: ViewObservation):
    R = view.world_to_camera[:3, :3].astype(np.float64)
    t = view.world_to_camera[:3, 3].astype(np.float64)
    return R, t, -R.T @ t


def _erode(mask: np.ndarray, px: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(px):
        inner = out.copy()
        inner[1:] &= out[:-1]
        inner[:-1] &= out[1:]
        inner[:, 1:] &= out[:, :-1]
        inner[:, :-1] &= out[:, 1:]
        out = inner
    return out


def depth_jump_mask(depth: np.ndarray, rel: float) -> np.ndarray:
    """Dört komşudan birine göre bağıl derinlik farkı ``rel``'i aşan pikseller (True = sıçrama)."""
    jump = np.zeros(depth.shape, bool)
    safe = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    with np.errstate(invalid="ignore"):
        dv = np.abs(safe[1:] - safe[:-1]) / np.minimum(safe[1:], safe[:-1])
        dh = np.abs(safe[:, 1:] - safe[:, :-1]) / np.minimum(safe[:, 1:], safe[:, :-1])
    dv, dh = np.nan_to_num(dv, nan=np.inf) > rel, np.nan_to_num(dh, nan=np.inf) > rel
    jump[1:] |= dv
    jump[:-1] |= dv
    jump[:, 1:] |= dh
    jump[:, :-1] |= dh
    return jump


def grid_normals(world: np.ndarray, camera_center: np.ndarray) -> np.ndarray:
    """Piksel ızgarasındaki komşulardan yüzey normali; kameraya bakacak şekilde yönlendirilir."""
    p = world.astype(np.float64)
    dx = np.zeros_like(p)
    dy = np.zeros_like(p)
    dx[:, 1:-1] = p[:, 2:] - p[:, :-2]
    dy[1:-1] = p[2:] - p[:-2]
    n = np.cross(dx, dy)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    to_cam = camera_center - p
    flip = (n * to_cam).sum(-1) < 0
    n[flip] *= -1
    return n


def _voxel_keys(points: np.ndarray, size: float) -> np.ndarray:
    q = np.floor(points / size).astype(np.int64)
    q -= q.min(0)
    span = q.max(0) + 1
    return (q[:, 0] * span[1] + q[:, 1]) * span[2] + q[:, 2]


# ---------------------------------------------------------------------------------------------- adımlar
def _view_points(bundle: VggtBundle, model_images: np.ndarray, cfg: FusionConfig, stats: dict):
    out = []
    for i, view in enumerate(bundle.views):
        rgb = model_images[i]
        R, t, center = _camera(view)
        world = view.world_points.astype(np.float64)
        depth = (world @ R.T + t)[..., 2]
        head = ~np.all(rgb >= cfg.white_threshold, axis=-1)
        finite = np.isfinite(world).all(-1) & np.isfinite(depth) & (depth > 0)
        conf = view.point_confidence.astype(np.float64)
        base = head & finite
        threshold = np.percentile(conf[base], cfg.conf_percentile) if base.any() else np.inf
        keep_v2 = base & (conf >= threshold)

        inner = _erode(head, cfg.edge_erode_px)
        jump = depth_jump_mask(depth, cfg.depth_jump_rel)
        normals = grid_normals(world, center)
        ray = center - world
        ray /= np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-12)
        cos = np.clip((normals * ray).sum(-1), 0, 1)
        keep = keep_v2 & inner & ~jump & (cos >= cfg.min_view_cos)
        stats.setdefault("per_view", {})[view.slot] = {
            "v2_points": int(keep_v2.sum()),
            "removed_edge": int((keep_v2 & ~inner).sum()),
            "removed_depth_jump": int((keep_v2 & inner & jump).sum()),
            "removed_grazing": int((keep_v2 & inner & ~jump & (cos < cfg.min_view_cos)).sum()),
            "after_cleanup": int(keep.sum()),
        }
        out.append({
            "points": world[keep], "colors": rgb[keep].astype(np.float64), "normals": normals[keep],
            "score": (conf * cos)[keep], "slot": view.slot,
        })
    return out


def _harmonize_colors(views: list[dict], keys: list[np.ndarray], cfg: FusionConfig, stats: dict) -> None:
    """Her görünümün RGB kazancını, örtüşen hücrelerde referans görünüme eşitle (ön → 45 → 90 sırası)."""
    slots = [v["slot"] for v in views]
    lo, hi = cfg.color_gain_limits

    def cell_means(k, colors):
        uniq, inv = np.unique(k, return_inverse=True)
        sums = np.zeros((len(uniq), 3))
        np.add.at(sums, inv, colors)
        return uniq, sums / np.bincount(inv)[:, None]

    for i in range(1, len(views)):
        ref_slot = NEIGHBOR_REFERENCE.get(slots[i])
        j = slots.index(ref_slot) if ref_slot in slots else 0
        ui, mi = cell_means(keys[i], views[i]["colors"])
        uj, mj = cell_means(keys[j], views[j]["colors"])
        common, ii, jj = np.intersect1d(ui, uj, return_indices=True)
        if len(common) < 30:
            gain = np.ones(3)
        else:
            gain = np.clip(np.median(mj[jj] / np.maximum(mi[ii], 1.0), axis=0), lo, hi)
        views[i]["colors"] = np.clip(views[i]["colors"] * gain, 0, 255)
        stats["per_view"][slots[i]]["color_gain"] = np.round(gain, 3).tolist()
        stats["per_view"][slots[i]]["color_reference"] = slots[j]


def _select_by_confidence(views: list[dict], keys: list[np.ndarray], stats: dict) -> list[np.ndarray]:
    """Her hücrede ortalama skoru en yüksek görünümün noktaları kalır."""
    all_keys = np.concatenate(keys)
    view_index = np.concatenate([np.full(len(k), i) for i, k in enumerate(keys)])
    score = np.concatenate([v["score"] for v in views])
    n_views = len(views)
    pair = all_keys * n_views + view_index
    uniq_pair, inv = np.unique(pair, return_inverse=True)
    mean_score = np.bincount(inv, weights=score) / np.bincount(inv)
    cell = uniq_pair // n_views
    owner_view = uniq_pair % n_views
    order = np.lexsort((-mean_score, cell))  # hücre içinde en yüksek skor önce
    first = np.ones(len(order), bool)
    first[1:] = cell[order][1:] != cell[order][:-1]
    win_cells = cell[order][first]          # artan sırada (lexsort birincil anahtarı hücre)
    win_views = owner_view[order][first]
    winner_of_point = win_views[np.searchsorted(win_cells, all_keys)]
    keep = winner_of_point == view_index
    stats["overlap_removed_points"] = int((~keep).sum())
    out, start = [], 0
    for i, k in enumerate(keys):
        out.append(keep[start:start + len(k)])
        stats["per_view"][views[i]["slot"]]["after_selection"] = int(out[-1].sum())
        start += len(k)
    return out


def surface_thickness_pct(points: np.ndarray, diameter: float, k: int = 20, sample: int = 60_000) -> float:
    """Yerel yüzey kalınlığı: k komşunun en küçük temel bileşen std'si (medyan), çapa oranla %.

    Tek ince yüzeyde küçük; üst üste katman ve uçuşan noktalarda büyür.
    """
    import open3d as o3d

    rng = np.random.default_rng(0)
    pts = points if len(points) <= sample else points[rng.choice(len(points), sample, replace=False)]
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
    pcd.estimate_covariances(o3d.geometry.KDTreeSearchParamKNN(k))
    eig = np.linalg.eigvalsh(np.asarray(pcd.covariances))
    return float(np.median(np.sqrt(np.clip(eig[:, 0], 0, None))) / diameter * 100)


# ---------------------------------------------------------------------------------------------- ana giriş
def fuse_head(bundle: VggtBundle, model_images: np.ndarray, cfg: FusionConfig | None = None,
              build_mesh: bool = True) -> FusedHead:
    import open3d as o3d

    cfg = cfg or FusionConfig()
    stats: dict = {}
    diameter = face_diameter(bundle.views[0])
    voxel = diameter * cfg.voxel_frac
    views = _view_points(bundle, model_images, cfg, stats)
    if sum(len(v["points"]) for v in views) == 0:
        raise ValueError("Birleştirilecek nokta kalmadı")
    origin = np.concatenate([v["points"] for v in views]).min(0)
    keys_all = _voxel_keys(np.concatenate([v["points"] for v in views]) - origin, voxel)
    keys, start = [], 0
    for v in views:
        keys.append(keys_all[start:start + len(v["points"])])
        start += len(v["points"])

    _harmonize_colors(views, keys, cfg, stats)
    keeps = _select_by_confidence(views, keys, stats)

    points = np.concatenate([v["points"][m] for v, m in zip(views, keeps)])
    colors = np.concatenate([v["colors"][m] for v, m in zip(views, keeps)])
    normals = np.concatenate([v["normals"][m] for v, m in zip(views, keeps)])
    view_ids = np.concatenate([np.full(int(m.sum()), i, np.uint8) for i, m in enumerate(keeps)])

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)
    pcd.normals = o3d.utility.Vector3dVector(normals)
    _, inliers = pcd.remove_statistical_outlier(cfg.outlier_neighbors, cfg.outlier_std_ratio)
    inliers = np.asarray(inliers, dtype=np.int64)
    stats["outliers_removed"] = int(len(points) - len(inliers))
    points, colors, normals, view_ids = points[inliers], colors[inliers], normals[inliers], view_ids[inliers]
    pcd = pcd.select_by_index(inliers)
    stats["fused_points"] = int(len(points))
    fused = FusedHead(points.astype(np.float32), colors.round().astype(np.uint8), view_ids,
                      normals.astype(np.float32), diameter, stats)
    if build_mesh:
        _poisson_mesh(fused, pcd, cfg)
    return fused


def sample_surface(vertices, faces, colors, reference_points, reference_ids, count):
    """Üçgen alanlarına göre düzenli örnekle, renkleri yüzeyden ve görünüm etiketlerini en yakın girdiden al."""
    import open3d as o3d

    triangles = vertices[faces]
    edge_a, edge_b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    areas = np.linalg.norm(np.cross(edge_a, edge_b), axis=1)
    cumulative = np.cumsum(areas, dtype=np.float64)
    if not len(cumulative) or not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0 or count <= 0:
        raise ValueError("Nokta örneklemek için geçerli yüzey gerekli")
    rng = np.random.default_rng(8)
    sample = (np.arange(count) + rng.random(count)) * cumulative[-1] / count
    ids = np.searchsorted(cumulative, sample, side="right")
    u, v = rng.random((2, count), dtype=np.float32)
    root = np.sqrt(u)
    weights = np.stack((1 - root, root * (1 - v), root * v), axis=1)
    points = np.einsum("ni,nij->nj", weights, triangles[ids]).astype(np.float32)
    rgb = np.rint(np.einsum("ni,nij->nj", weights, colors[faces[ids]])).astype(np.uint8)
    knn = o3d.core.nns.NearestNeighborSearch(o3d.core.Tensor(reference_points))
    knn.knn_index()
    nearest, _ = knn.knn_search(o3d.core.Tensor(points), 1)
    return points, rgb, reference_ids[nearest.numpy()[:, 0]]


def _poisson_mesh(fused: FusedHead, pcd, cfg: FusionConfig) -> None:
    import open3d as o3d

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=cfg.poisson_depth, n_threads=cfg.poisson_threads
    )
    densities = np.asarray(densities)
    drop = densities < np.quantile(densities, cfg.mesh_density_quantile)
    vertices = o3d.geometry.PointCloud(mesh.vertices)
    dist = np.asarray(vertices.compute_point_cloud_distance(pcd))
    drop |= dist > cfg.mesh_max_dist_frac * fused.diameter
    mesh.remove_vertices_by_mask(drop)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > cfg.mesh_max_triangles:
        mesh = mesh.simplify_quadric_decimation(cfg.mesh_max_triangles)
    # küçük kopuk parçaları at (en büyük bileşen + ona yakın büyüklükler kalsın)
    clusters, counts, _ = mesh.cluster_connected_triangles()
    clusters, counts = np.asarray(clusters), np.asarray(counts)
    if len(counts):
        mesh.remove_triangles_by_mask(counts[clusters] < 0.02 * counts.max())
        mesh.remove_unreferenced_vertices()
    fused.mesh_vertices = np.asarray(mesh.vertices, dtype=np.float32)
    fused.mesh_faces = np.asarray(mesh.triangles, dtype=np.int32)
    fused.mesh_colors = (np.clip(np.asarray(mesh.vertex_colors), 0, 1) * 255).round().astype(np.uint8)
    fused.stats["mesh_vertices"] = int(len(fused.mesh_vertices))
    fused.stats["mesh_triangles"] = int(len(fused.mesh_faces))
