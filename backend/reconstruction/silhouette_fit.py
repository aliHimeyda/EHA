"""v6: 3B baş modelini fotoğraflardaki gerçek dış hatta (silüet) zorlar. Sözleşme dışı, iç kullanım.

Fotoğraftaki baş maskesi (segmentasyon) "doğru" kabul edilir; VGGT'nin 3B tahmini ona uydurulur:
  1. Profil kamerası oturtma: diğer görünümlerin (ön + 45°) noktaları profil kamerasından bakılınca yüzün dış
     hattı fotoğraftakiyle örtüşene kadar profil kamerasının konumu/yönü küçük adımlarla düzeltilir. Profil
     görünümünün kendi noktaları da düzeltilmiş kameraya göre yeniden yerleştirilir.
  2. Taşanı kes: fotoğraf maskesinin dışına düşen 3B noktalar silinir.
  3. İçeride kalanı it: profil fotoğrafında yüz hattı 3B modelden dışarıdaysa, o satırdaki en dıştaki noktalar
     fotoğraf hattına kadar (kamera görüntü düzleminde) dışarı itilir. Saç satırları itilmez.
  4. Alttan görünüm yalnız burun deliği bölgesine nokta verir; önce yüze ölçekli ICP ile oturtulur.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from backend.contracts import VggtBundle, ViewObservation
from backend.reconstruction import nose_silhouette as NS

PROFILE_SLOTS = ("right_90", "left_90")
CARVE_SLOTS = ("front", "right_45", "left_45", "right_90", "left_90")
MODEL_SLOTS = ("front", "right_45", "left_45")
HEAD_CATEGORIES = (1, 2, 3)   # saç, vücut derisi, yüz derisi
SKIN_CATEGORIES = (2, 3)


@dataclass(frozen=True)
class SilhouetteConfig:
    work_height: int = 900                 # maskeler bu yüksekliğe küçültülerek işlenir
    refine_max_rot_deg: float = 20.0
    refine_max_shift_io: float = 0.6       # gözler arası mesafe cinsinden
    carve_tolerance_frac: float = 0.012    # maske, baş yüksekliğinin bu oranı kadar genişletilir
    carve_profile_tolerance_frac: float = 0.012  # profil görünümleri için (v7: 0.004)
    carve_max_removed: float = 0.12        # bir görünüm bundan fazlasını silecekse o görünüm atlanır (hizasız)
    carve_min_views: int = 1               # nokta en az bu kadar görünümün dışında kalırsa silinir (v7: 2)
    push_min_px_frac: float = 0.004        # baş yüksekliğine oran; bundan küçük boşluk itilmez
    push_max_io: float = 0.35              # bundan büyük boşluk güvenilmez sayılır, itilmez
    push_passes: int = 1                   # itme turu (her tur yeniden ölçer)
    push_mesh: bool = False                # Poisson yüzeyi burun ucunu yuvarlayıp içeri çeker: yüzey de itilir
    snap_nose: bool = False                # burun satırlarında 3B hat doğrudan fotoğraf hattına taşınır (iki yön)
    snap_row_sigma: float = 0.7
    nose_only: bool = False                # v8: yalnız burun satırları ve burun çevresi (yan) noktaları oynar
    nose_lateral_sigma_io: float = 0.35    # v8: burun ortasından yana doğru etkinin azalması (Gauss)
    snap_gain: float = 1.0                 # her turda farkın uygulanan oranı (v8: 0.5 → iki profil uzlaşır)
    snap_any_head: bool = False            # v8: burun satırında hat bıyık/saç da olsa (fotoğraftaki gerçek hat) taşınır
    push_falloff_io: float = 0.35          # itme, en dıştaki noktadan içeri bu derinliğe kadar azalarak uygulanır
    push_row_sigma: float = 2.0            # satırlar arası yumuşatma (küçültülmüş piksel)
    below_icp_max_rmse_io: float = 0.04    # alttan görünüm ICP sonrası bu hatadan büyükse kullanılmaz
    nostril_halfwidth_io: float = 0.45
    nostril_above_tip_io: float = 0.05
    nostril_below_tip_io: float = 0.40
    nostril_depth_io: float = 0.45


# v7: maviyi (fotoğraf hattı) esas alan ayar. Kesim için en az 2 görünümün onayı (tek kameranın küçük hatası yüzde
# delik açmasın), profillerde dar tolerans, itmede eşik yok ve iki tur.
V7 = SilhouetteConfig(carve_profile_tolerance_frac=0.004, carve_min_views=2, push_min_px_frac=0.0005,
                      push_max_io=0.6, push_passes=3, push_mesh=True, snap_nose=True)


# v8: v3 birleştirmesine dokunmaz; yalnız burun (göz hizası → burun altı, orta hat çevresi) profil fotoğraflarının
# hattına iki yönde taşınır. Kesim yok.
V8 = SilhouetteConfig(push_min_px_frac=0.0005, push_max_io=0.6, push_passes=8, push_mesh=True, snap_nose=True,
                      nose_only=True, snap_gain=0.5, snap_any_head=True)


# ---------------------------------------------------------------------------------------------- yardımcılar
def _rot(rx: float, ry: float, rz: float) -> np.ndarray:
    a, b, c = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class Camera:
    """Görünümün dünya → orijinal fotoğraf pikseli izdüşümü (küçültme katsayısıyla)."""

    def __init__(self, view: ViewObservation, scale: float, w2c: np.ndarray | None = None):
        w2c = view.world_to_camera.astype(np.float64) if w2c is None else w2c
        self.w2c = w2c
        self.R, self.t = w2c[:3, :3], w2c[:3, 3]
        self.K = view.camera_k.astype(np.float64)
        self.inv = np.linalg.inv(view.original_to_model_px.astype(np.float64))
        self.scale = scale
        # orijinal piksel başına model pikseli (kırpma + ölçek; dönme yok)
        self.model_per_orig = float(np.sqrt(abs(np.linalg.det(view.original_to_model_px[:2, :2].astype(np.float64)))))

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cam = pts @ self.R.T + self.t
        z = cam[:, 2]
        uvw = cam @ self.K.T
        uv = uvw[:, :2] / np.where(np.abs(uvw[:, 2:]) < 1e-12, 1e-12, uvw[:, 2:])
        h = np.c_[uv, np.ones(len(uv))] @ self.inv.T
        return h[:, :2] / h[:, 2:3] * self.scale, z

    def px_to_world_x(self, px: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Küçültülmüş görüntüde yatay px kayma → dünya uzayında kamera x ekseni boyunca kayma vektörü."""
        meters = px / self.scale * self.model_per_orig / self.K[0, 0] * z
        return meters[:, None] * self.R[0][None, :]


def _work_scale(view: ViewObservation, cfg: SilhouetteConfig) -> float:
    return cfg.work_height / view.original_rgb.shape[0]


def _small(mask: np.ndarray, scale: float) -> np.ndarray:
    import cv2

    h, w = mask.shape
    return cv2.resize(mask.astype(np.uint8), (max(int(w * scale), 1), max(int(h * scale), 1)),
                      interpolation=cv2.INTER_NEAREST)


@dataclass
class _Photo:
    cats: np.ndarray       # küçültülmüş kategori haritası
    head: np.ndarray       # bool
    height_px: float       # baş maskesinin yüksekliği (küçültülmüş px)


def _photo(view: ViewObservation, categories: np.ndarray, scale: float) -> _Photo:
    cats = _small(categories, scale)
    head = np.isin(cats, HEAD_CATEGORIES)
    rows = np.nonzero(head.any(1))[0]
    return _Photo(cats, head, float(rows[-1] - rows[0] + 1) if len(rows) else 1.0)


def _side(cam: Camera, frame: NS.FaceFrame) -> float:
    """Görüntüde burnun baktığı yön: +1 sağ, −1 sol."""
    tip = frame.to_world(frame.tip[None])
    back = frame.to_world((frame.tip - np.array([0, 0, 2.0 * frame.interocular]))[None])
    (u_tip, _), (u_back, _) = cam.project(tip)[0][0], cam.project(back)[0][0]
    return 1.0 if u_tip > u_back else -1.0


def _rows(cam: Camera, frame: NS.FaceFrame, shape) -> tuple[int, int, float]:
    """Karşılaştırma satır aralığı (alın → çene altı) ve gözler arası mesafenin px karşılığı."""
    io = frame.interocular
    top = frame.to_world(np.array([[frame.tip[0], -1.0 * io, 0.0]]))
    bottom = frame.to_world(np.array([[frame.tip[0], frame.mouth_down + 0.9 * io, 0.0]]))
    (_, y0), (_, y1) = cam.project(top)[0][0], cam.project(bottom)[0][0]
    lo, hi = int(np.clip(min(y0, y1), 0, shape[0] - 1)), int(np.clip(max(y0, y1), 0, shape[0] - 1))
    tip_uv, tip_z = cam.project(frame.to_world(frame.tip[None]))
    io_px = io / max(float(tip_z[0]), 1e-9) * cam.K[0, 0] / cam.model_per_orig * cam.scale
    return lo, hi, io_px


def _nose_rows(cam: Camera, frame: NS.FaceFrame, lo: int, hi: int) -> tuple[int, int]:
    """Burun kökü (göz hizası) ile burun altı arasındaki satırlar, [lo, hi) aralığına göre."""
    io = frame.interocular
    y_top = -0.05 * io
    y_bottom = frame.tip[1] + 0.45 * (frame.mouth_down - frame.tip[1])
    ends = frame.to_world(np.array([[frame.tip[0], y_top, frame.tip[2]], [frame.tip[0], y_bottom, frame.tip[2]]]))
    v = cam.project(ends)[0][:, 1]
    a, b = int(np.floor(v.min())) - lo, int(np.ceil(v.max())) - lo
    return int(np.clip(a, 0, hi - lo)), int(np.clip(b, 0, hi - lo))


def _model_extreme(uv: np.ndarray, side: float, lo: int, hi: int) -> np.ndarray:
    finite = np.isfinite(uv).all(axis=1)
    in_band = finite & (uv[:,1] >= lo-1)&(uv[:,1] <= hi+1)
    rows = np.rint(np.where(in_band, uv[:,1], lo-1)).astype(np.int64)
    ok = finite & (rows >= lo) & (rows < hi)
    ext = np.full(hi - lo, -np.inf)
    np.maximum.at(ext, rows[ok] - lo, side * uv[ok, 0])
    return ext


def _photo_extreme(photo: _Photo, side: float, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Her satırda fotoğraf baş maskesinin burun tarafındaki en dış pikseli ve o pikselin deri olup olmadığı."""
    w = photo.head.shape[1]
    cols = np.arange(w)[None, :] * side
    band = photo.head[lo:hi]
    ext = np.where(band, cols, -np.inf).max(1)
    idx = np.rint(np.where(np.isfinite(ext), ext * side, 0)).astype(np.int64)
    skin = np.isin(photo.cats[np.arange(lo, hi), np.clip(idx, 0, w - 1)], SKIN_CATEGORIES) & np.isfinite(ext)
    return ext, skin


def _smooth1d(x: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or not valid.any():
        return np.where(valid, x, 0.0)
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    num = np.convolve(np.where(valid, x, 0.0), k, "same")
    den = np.convolve(valid.astype(float), k, "same")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)


# ---------------------------------------------------------------------------------------------- 1) kamera
def refine_profile_camera(view: ViewObservation, categories: np.ndarray, model_points: np.ndarray,
                          frame: NS.FaceFrame, cfg: SilhouetteConfig, *, exclude_nose: bool = False
                          ) -> tuple[np.ndarray, dict]:
    """Profil görünümünün kamera düzeltmesi T (4x4, dünya→dünya): model noktaları T ile taşınıp eski kameradan
    bakılınca yüz hattı fotoğrafa oturur. Yeni kamera = eski ∘ T; görünümün kendi noktaları T⁻¹ ile taşınır."""
    scale = _work_scale(view, cfg)
    cam = Camera(view, scale)
    photo = _photo(view, categories, scale)
    side = _side(cam, frame)
    lo, hi, io_px = _rows(cam, frame, photo.head.shape)
    p_ext, skin = _photo_extreme(photo, side, lo, hi)
    if exclude_nose:
        start, stop = _nose_rows(cam, frame, lo, hi)
        margin = int(0.06 * io_px)
        skin[max(start - margin, 0):stop + margin] = False
    rng = np.random.default_rng(0)
    pts = model_points[rng.choice(len(model_points), min(len(model_points), 80_000), replace=False)]
    center = np.median(pts, 0)
    io = frame.interocular

    def transform(p):
        T = np.eye(4)
        R = _rot(*p[:3])
        T[:3, :3] = R
        T[:3, 3] = center - R @ center + np.asarray(p[3:]) * io
        return T

    def uncached_loss(p):
        T = transform(p)
        uv, _ = cam.project(pts @ T[:3, :3].T + T[:3, 3])
        m = _model_extreme(uv, side, lo, hi)
        ok = skin & np.isfinite(m)
        if ok.sum() < 0.3 * (hi - lo):
            return 1e9
        r = np.abs(p_ext[ok] - m[ok])
        r = np.sort(r)[: max(int(0.8 * len(r)), 1)]  # en kötü %20 satır (kulak, sakal kenarı) sayılmaz
        return float(r.mean()) / io_px

    losses = {}
    requests = 0
    def loss(p):
        nonlocal requests
        requests += 1
        key = tuple(p)
        if key not in losses:losses[key] = uncached_loss(p)
        return losses[key]

    p = np.zeros(6)
    step = np.array([4.0, 4.0, 4.0, 0.08, 0.08, 0.08])
    best = loss(p)
    before = best
    for _ in range(400):
        improved = False
        for i in range(6):
            for s in (1, -1):
                q = p.copy()
                q[i] += s * step[i]
                if np.any(np.abs(q[:3]) > cfg.refine_max_rot_deg) or np.any(np.abs(q[3:]) > cfg.refine_max_shift_io):
                    continue
                v = loss(q)
                if v < best:
                    p, best, improved = q, v, True
        if not improved:
            step /= 2
            if step[0] < 0.05:
                break
    T = transform(p)
    report = {"loss_before_io": round(before, 4), "loss_after_io": round(best, 4),
              "rotation_deg": [round(float(x), 2) for x in p[:3]],
                "shift_io": [round(float(x), 3) for x in p[3:]],
                "evaluations":len(losses),"cached_evaluations":requests-len(losses)}
    if not best < before:
        return np.eye(4), {**report, "status": "no_gain"}
    return T, {**report, "status": "applied"}


def apply_camera_fix(view: ViewObservation, T: np.ndarray) -> ViewObservation:
    inv = np.linalg.inv(T)
    pts = view.world_points.astype(np.float64)
    moved = pts @ inv[:3, :3].T + inv[:3, 3]
    w2c = view.world_to_camera.astype(np.float64) @ T
    return replace(view, world_points=moved.astype(view.world_points.dtype),
                   world_to_camera=w2c.astype(view.world_to_camera.dtype))


def refine_cameras(bundle: VggtBundle, segment_categories: Callable[[np.ndarray], np.ndarray],
                   model_points: np.ndarray, frame: NS.FaceFrame, cfg: SilhouetteConfig,
                   stats: dict) -> tuple[VggtBundle, dict]:
    cats = {}
    views = list(bundle.views)
    for i, view in enumerate(views):
        if view.slot not in PROFILE_SLOTS:
            continue
        cats[view.slot] = segment_categories(view.original_rgb)
        T, rep = refine_profile_camera(view, cats[view.slot], model_points, frame, cfg)
        stats.setdefault("camera_fit", {})[view.slot] = rep
        if rep["status"] == "applied":
            views[i] = apply_camera_fix(view, T)
    return replace(bundle, views=tuple(views)), cats


# ---------------------------------------------------------------------------------------------- 2) kes
def carve(points: np.ndarray, bundle: VggtBundle, cats: dict, cfg: SilhouetteConfig, stats: dict) -> np.ndarray:
    """Fotoğraf baş maskesinin (genişletilmiş) dışına düşen noktalar için False dönen maske."""
    import cv2

    outside_count = np.zeros(len(points), np.int32)
    report = {}
    for view in bundle.views:
        if view.slot not in CARVE_SLOTS or view.slot not in cats:
            continue
        scale = _work_scale(view, cfg)
        cam = Camera(view, scale)
        photo = _photo(view, cats[view.slot], scale)
        tol = cfg.carve_profile_tolerance_frac if view.slot in PROFILE_SLOTS else cfg.carve_tolerance_frac
        r = max(int(tol * photo.height_px), 1)
        mask = cv2.dilate(photo.head.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        uv, z = cam.project(points)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inside_img = (z > 0) & (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
        out = np.zeros(len(points), bool)
        out[inside_img] = ~mask[v[inside_img], u[inside_img]]
        frac = float(out.mean())
        if frac > cfg.carve_max_removed:
            report[view.slot] = {"status": "skipped_misaligned", "would_remove_pct": round(100 * frac, 2)}
            continue
        report[view.slot] = {"status": "applied", "outside": int(out.sum())}
        outside_count += out
    keep = outside_count < cfg.carve_min_views
    report["removed"] = int((~keep).sum())
    stats["carve"] = report
    return keep


# ---------------------------------------------------------------------------------------------- 3) it
def push_out(points: np.ndarray, bundle: VggtBundle, cats: dict, frame: NS.FaceFrame, cfg: SilhouetteConfig,
             stats: dict) -> np.ndarray:
    pts = points.astype(np.float64).copy()
    report = {}
    for view in [v for _ in range(cfg.push_passes) for v in bundle.views]:
        if view.slot not in PROFILE_SLOTS or view.slot not in cats:
            continue
        scale = _work_scale(view, cfg)
        cam = Camera(view, scale)
        photo = _photo(view, cats[view.slot], scale)
        side = _side(cam, frame)
        lo, hi, io_px = _rows(cam, frame, photo.head.shape)
        p_ext, skin = _photo_extreme(photo, side, lo, hi)
        uv, z = cam.project(pts)
        m_ext = _model_extreme(uv, side, lo, hi)
        gap = p_ext - m_ext
        ok = skin & np.isfinite(gap) & (gap > cfg.push_min_px_frac * photo.height_px) & (gap < cfg.push_max_io * io_px)
        gap = _smooth1d(np.where(ok, gap, 0.0), np.isfinite(m_ext) & np.isfinite(p_ext) & skin, cfg.push_row_sigma)
        gap = np.where(ok | (gap > 0) & skin, np.maximum(gap, 0), 0.0)
        snapped = 0
        if cfg.nose_only:
            gap = np.zeros_like(gap)
        if cfg.snap_nose:
            # burun kökü (göz hizası) → burun altı: kırmızı hat mavi hatta birebir taşınır (dışarı ya da içeri)
            n0, n1 = _nose_rows(cam, frame, lo, hi)
            raw = p_ext[n0:n1] - m_ext[n0:n1]
            row_ok = np.isfinite(p_ext[n0:n1]) if cfg.snap_any_head else skin[n0:n1]
            valid = row_ok & np.isfinite(raw) & (np.abs(raw) < cfg.push_max_io * io_px)
            gap[n0:n1] = np.where(valid, cfg.snap_gain * _smooth1d(np.where(valid, raw, 0.0), valid, cfg.snap_row_sigma),
                                  gap[n0:n1])
            snapped = int(valid.sum())
        rows = np.round(uv[:, 1]).astype(int)
        in_rows = (rows >= lo) & (rows < hi) & (z > 0)
        g = np.zeros(len(pts))
        depth_behind = np.full(len(pts), np.inf)
        g[in_rows] = gap[rows[in_rows] - lo]
        depth_behind[in_rows] = m_ext[rows[in_rows] - lo] - side * uv[in_rows, 0]
        weight = np.clip(1.0 - depth_behind / (cfg.push_falloff_io * io_px), 0.0, 1.0)
        if cfg.nose_only:
            lateral = frame.to_face(pts)[:, 0] - frame.tip[0]
            weight *= np.exp(-0.5 * (lateral / (cfg.nose_lateral_sigma_io * frame.interocular)) ** 2)
        shift_px = side * g * weight
        move = cam.px_to_world_x(shift_px, z)
        moved = np.abs(shift_px) > 0.05
        pts[moved] += move[moved]
        report[f"{view.slot}#{sum(k.startswith(view.slot) for k in report) + 1}"] = {"rows_pushed": int(ok.sum()), "nose_rows_snapped": snapped, "rows": int(hi - lo),
                             "points_moved": int(moved.sum()),
                             "max_push_io": round(float(gap.max() / io_px) if len(gap) else 0.0, 4)}
    stats["push_out"] = report
    return pts.astype(points.dtype)


# ---------------------------------------------------------------------------------------------- 4) alttan
def nostril_zone(q: np.ndarray, frame: NS.FaceFrame, cfg: SilhouetteConfig) -> np.ndarray:
    io = frame.interocular
    tx, ty, tz = frame.tip
    return ((np.abs(q[:, 0] - tx) < cfg.nostril_halfwidth_io * io)
            & (q[:, 1] > ty - cfg.nostril_above_tip_io * io)
            & (q[:, 1] < min(ty + cfg.nostril_below_tip_io * io, frame.mouth_down - 0.15 * io))
            & (q[:, 2] > tz - cfg.nostril_depth_io * io))


def fit_below(points: np.ndarray, reference: np.ndarray, frame: NS.FaceFrame, cfg: SilhouetteConfig
              ) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """Alttan görünümün noktalarını ölçekli ICP ile yüze oturtur. (dönüşüm 4x4, burun deliği maskesi, rapor)."""
    import open3d as o3d

    io = frame.interocular
    q_ref = frame.to_face(reference)
    # burun + dudak üstü + çene: alttan görünümün de gördüğü bölge
    near = (np.abs(q_ref[:, 0] - frame.tip[0]) < 1.2 * io) & (q_ref[:, 1] > frame.tip[1] - 0.6 * io)
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(reference[near]))
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    tgt = tgt.voxel_down_sample(0.01 * io)
    src_d = src.voxel_down_sample(0.01 * io)
    T = np.eye(4)
    # kaba başlangıç: ağırlık merkezleri ve ölçek (yüzün alt yarısı)
    est = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True)
    result = None
    for dist in (0.5 * io, 0.25 * io, 0.12 * io, 0.06 * io):
        result = o3d.pipelines.registration.registration_icp(
            src_d, tgt, dist, T, est, o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
        T = result.transformation
    rmse = float(result.inlier_rmse) / io if result is not None else np.inf
    fitness = float(result.fitness) if result is not None else 0.0
    report = {"icp_rmse_io": round(rmse, 4), "icp_fitness": round(fitness, 3),
              "scale": round(float(np.cbrt(abs(np.linalg.det(T[:3, :3])))), 4)}
    if not (rmse < cfg.below_icp_max_rmse_io and fitness > 0.3):
        return None, None, {**report, "status": "rejected_fit"}
    moved = points @ T[:3, :3].T + T[:3, 3]
    zone = nostril_zone(frame.to_face(moved), frame, cfg)
    return T, zone, {**report, "status": "applied", "nostril_points": int(zone.sum())}
