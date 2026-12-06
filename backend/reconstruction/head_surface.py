"""Açık baş yüzeyini tamamlar ve kulak çevresinde çakışan ölçümleri azaltır."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from backend.reconstruction.fusion import FusedHead
from backend.reconstruction.nose_relief import _smoothstep
from backend.reconstruction.nose_silhouette import face_frame


def _nearest(reference, queries, k):
    import open3d as o3d

    index = o3d.core.nns.NearestNeighborSearch(o3d.core.Tensor(reference.astype(np.float32)))
    index.knn_index()
    ids, d2 = index.knn_search(o3d.core.Tensor(queries.astype(np.float32)), k)
    return ids.numpy(), np.sqrt(d2.numpy())


def _ear_keep(points, q, source_ids, bundle, frame, origin, radius):
    keep = np.ones(len(q), dtype=bool)
    for i, view in enumerate(bundle.views):
        if view.slot not in ("right_90", "left_90"):
            continue
        R = view.world_to_camera[:3, :3].astype(np.float64)
        t = view.world_to_camera[:3, 3].astype(np.float64)
        camera_side = np.sign(frame.to_face((-R.T @ t)[None])[0, 0] / frame.interocular - origin[0])
        ear = ((q[:, 0] - origin[0]) * camera_side > 0.57 * radius[0])
        ear &= (q[:, 1] > -0.14) & (q[:, 1] < 0.76) & (q[:, 2] > -1.47) & (q[:, 2] < -0.65)
        same = np.flatnonzero(ear & (source_ids == i))
        other = np.flatnonzero(ear & (source_ids != i))
        if len(same) < 100 or not len(other):
            continue
        pc = points @ R.T + t
        h = pc @ view.camera_k.T
        uv = h[:, :2] / h[:, 2:3]
        near, distance = _nearest(uv[same], uv[other], 3)
        visible_depth = np.median(pc[same[near], 2], axis=1)
        depth_error = (pc[other, 2] - visible_depth) / frame.interocular
        covered = (distance[:, -1] < 2.4) & ((depth_error > 0.075) | (depth_error < -0.105))
        keep[other[covered]] = False
    return keep


def _completion_samples(vertices, faces, colors, origin, radius, points, point_colors):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(((vertices - origin) / radius).astype(np.float32)),
                        o3d.core.Tensor(faces.astype(np.uint32)))
    n = 26_000
    i = np.arange(n) + 0.5
    y = i * 2 / n - 1
    angle = np.pi * (3 - np.sqrt(5)) * i
    horizontal = np.sqrt(1 - y**2)
    rays = np.column_stack((horizontal * np.cos(angle), y, horizontal * np.sin(angle)))
    hit = scene.cast_rays(o3d.core.Tensor(np.c_[2.5 * rays, -rays].astype(np.float32)))
    radial = 2.5 - hit["t_hit"].numpy()
    # Zayıf uçlar ve karşı duvardan gelen ışınlar yama için referans sayılmaz.
    seen = np.isfinite(radial) & (radial > 0.57) & (radial < 1.38)
    gap = np.flatnonzero(~seen & ((rays[:, 2] < 0.13) | (np.abs(rays[:, 1]) > 0.76)))
    if seen.sum() < n // 3 or not len(gap):
        return None
    ids, dist = _nearest(rays[seen], rays[gap], 48)
    select = dist[:, 0] > 0.024
    if not select.any():
        return None
    ids, dist, direction = ids[select], dist[select], rays[gap[select]]
    weight = np.exp(-dist * 12)
    weight /= weight.sum(axis=1, keepdims=True)
    edge_radius = (radial[seen][ids] * weight).sum(axis=1)
    r = 1.0 + (edge_radius - 1.0) * np.exp(-dist[:, 0] * 2.5)
    fill = origin + direction * r[:, None] * radius
    normals = direction / radius
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    uv = hit["primitive_uvs"].numpy()[seen]
    bary = np.c_[1 - uv.sum(axis=1), uv]
    tri = hit["primitive_ids"].numpy()[seen]
    visible_rgb = np.einsum("ni,nic->nc", bary, colors[faces[tri]])
    rgb = (visible_rgb[ids] * weight[:, :, None]).sum(axis=1)
    # Desteksiz arkanın rengi aynı yükseklikteki gerçek saç örneklerinden yumuşakça devam eder.
    rear = points[:, 2] < origin[2] - 0.30 * radius[2]
    height = np.linspace(origin[1] - radius[1], origin[1] + radius[1], 12)
    swatches = []
    for level in height:
        sample = rear & (np.abs(points[:, 1] - level) < 0.22 * radius[1])
        swatches.append(np.median(point_colors[sample], axis=0) if sample.sum() >= 30 else np.median(point_colors, axis=0))
    palette = np.column_stack([np.interp(fill[:, 1], height, np.array(swatches)[:, c]) for c in range(3)])
    blend = 0.88 * _smoothstep((dist[:, 0] - 0.025) / 0.14) * (direction[:, 2] < 0.2)
    return fill, normals, rgb * (1 - blend[:, None]) + palette * blend[:, None]


def _open_edges(faces):
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return int((counts == 1).sum())


<<<<<<< HEAD
def _clean_topology(mesh):
    """Remove invalid connectivity without inventing new triangles or moving vertices.

    Poisson + decimation may leave >2 faces on an edge even with zero open
    edges. Removing those faces can expose small boundaries; report them.
    """
    before = len(mesh.triangles)
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    if not mesh.orient_triangles():
        raise ValueError("Completed surface could not be consistently oriented")
    return before - len(mesh.triangles)


def complete_head(fused: FusedHead, bundle, *, poisson_threads=8) -> FusedHead:
=======
def complete_head(fused: FusedHead, bundle) -> FusedHead:
>>>>>>> 5d731f08cfcaceb7d208e0fa2ed66a20a0d3f219
    import open3d as o3d

    frame = face_frame(bundle.views[0])
    if (frame is None or not np.isfinite(frame.rot).all() or not np.isfinite(frame.interocular)
            or frame.interocular <= 0 or fused.mesh_vertices is None or not len(fused.mesh_faces)):
        fused.stats["head_completion"] = {"applied": False, "reason": "Baş yüzeyi için referans bulunamadı"}
        return fused
    io = frame.interocular
    observed = frame.to_face(fused.points) / io
    lo, hi = np.quantile(observed, [0.012, 0.988], axis=0)
    origin, radius = (lo + hi) * 0.5, (hi - lo) * 0.5
    if np.any(radius < 0.18):
        fused.stats["head_completion"] = {"applied": False, "reason": "Baş hacmi güvenilir bulunamadı"}
        return fused
    keep = _ear_keep(fused.points, observed, fused.view_ids, bundle, frame, origin, radius)
    inferred = _completion_samples(frame.to_face(fused.mesh_vertices) / io, fused.mesh_faces, fused.mesh_colors,
                                   origin, radius, observed[keep], fused.colors[keep])
    if inferred is None:
        fused.stats["head_completion"] = {"applied": False, "reason": "Tamamlanabilir açıklık bulunamadı"}
        return fused
    fill, normals, colors = inferred
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([fused.points[keep], frame.to_world(fill * io)])))
    cloud.normals = o3d.utility.Vector3dVector(np.vstack([fused.normals[keep], normals @ frame.rot]))
    cloud.colors = o3d.utility.Vector3dVector(np.vstack([fused.colors[keep], colors]) / 255.0)
<<<<<<< HEAD
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=8, n_threads=poisson_threads)
=======
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=8, n_threads=8)
>>>>>>> 5d731f08cfcaceb7d208e0fa2ed66a20a0d3f219
    labels, count, _ = mesh.cluster_connected_triangles()
    if not len(count):
        fused.stats["head_completion"] = {"applied": False, "reason": "Tamamlanan yüzey boş çıktı"}
        return fused
    mesh.remove_triangles_by_mask(np.asarray(labels) != np.argmax(count))
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > 360_000:
        mesh = mesh.simplify_quadric_decimation(360_000)
<<<<<<< HEAD
    try:
        removed_triangles = _clean_topology(mesh)
    except ValueError:
        return replace(fused, stats={**fused.stats, "head_completion": {
            "applied": False,
            "reason": "Tamamlama adayı tutarlı yönlendirilemedi; kaynak yüzey korundu",
        }})
=======
>>>>>>> 5d731f08cfcaceb7d208e0fa2ed66a20a0d3f219
    q = frame.to_face(np.asarray(mesh.vertices)) / io
    _, distance = _nearest(np.vstack([observed[keep], fill]), q, 1)
    # Poisson'un örneklerden uzağa taşan bölümlerini yaklaşık baş zarfına geri çek.
    offset = (q - origin) / radius
    norm = np.linalg.norm(offset, axis=1)
    unsupported = _smoothstep((distance[:, 0] - 0.035) / 0.16)
    factor = 1.0 - unsupported * np.maximum(0, 1.0 - 1.08 / np.maximum(norm, 1e-6))
    vertices = frame.to_world((origin + offset * (radius * factor[:, None])) * io)
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    before, after = _open_edges(fused.mesh_faces), _open_edges(faces)
    if after > 0.8 * before:
        fused.stats["head_completion"] = {"applied": False, "reason": "Baş açıklığı güvenilir biçimde azalmadı",
                                          "open_edges_before": before, "open_edges_candidate": after}
        return fused
    rgb = np.asarray(mesh.vertex_colors) * 255
    # Derin boşlukta Poisson bir sınırın parlak pikselini tüm yamaya taşıyabilir.
    # Fotoğraf geometrisine yakın köşeler özgün renklerini korur.
    _, capture_dist = _nearest(observed[keep], q, 1)
    approx = np.flatnonzero(capture_dist[:, 0] > 0.038)
    if len(approx):
        nearest_fill, fill_dist = _nearest(fill, q[approx], min(8, len(fill)))
        match = fill_dist[:, 0] < 0.85 * capture_dist[approx, 0]
        strength = 0.90 * _smoothstep((capture_dist[approx, 0] - 0.038) / 0.12) * match
        color_weights = 1.0 / np.maximum(fill_dist, 0.012)
        color_weights /= color_weights.sum(axis=1, keepdims=True)
        shade = (colors[nearest_fill] * color_weights[:, :, None]).sum(axis=1)
        rgb[approx] = rgb[approx] * (1 - strength[:, None]) + shade * strength[:, None]
    rgb = np.clip(rgb, 0, 255).round().astype(np.uint8)
    stats = {**fused.stats, "head_completion": {
        "applied": True, "estimated_points": len(fill), "ear_overlap_removed": int((~keep).sum()),
        "triangles": len(faces), "open_edges_before": before, "open_edges_after": after,
<<<<<<< HEAD
        "topology_removed_triangles": removed_triangles,
        "edge_manifold": bool(mesh.is_edge_manifold(allow_boundary_edges=True)),
        "completion_is_measured_anatomy": False,
=======
>>>>>>> 5d731f08cfcaceb7d208e0fa2ed66a20a0d3f219
    }}
    return replace(fused, points=fused.points[keep], colors=fused.colors[keep], view_ids=fused.view_ids[keep],
                   normals=fused.normals[keep], stats=stats, mesh_vertices=vertices.astype(np.float32),
                   mesh_faces=faces, mesh_colors=rgb)
