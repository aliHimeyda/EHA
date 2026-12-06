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


def _hair_samples(fused, bundle, segment_categories):
    import cv2

    hair = np.zeros(len(fused.points), dtype=bool)
    for i, view in enumerate(bundle.views):
        ids = np.flatnonzero(fused.view_ids == i)
        if not len(ids):
            continue
        cat = segment_categories(view.original_rgb)
        height, width = view.world_points.shape[:2]
        mask = cv2.warpPerspective((cat == 1).astype(np.uint8), view.original_to_model_px, (width, height),
                                   flags=cv2.INTER_NEAREST)
        R, t = view.world_to_camera[:3, :3], view.world_to_camera[:3, 3]
        camera = fused.points[ids] @ R.T + t
        h = camera @ view.camera_k.T
        xy = np.rint(h[:, :2] / h[:, 2:3]).astype(int)
        px, py = xy.T
        valid = (camera[:, 2] > 0) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
        hair[ids[valid]] = mask[py[valid], px[valid]] > 0
    return hair


def _extend_rear_scalp(fill, direction, distance, points, hair, origin, radius):
    scalp = points[hair & (points[:, 2] < origin[2] - 0.32 * radius[2])]
    if len(scalp) < 300:
        return fill
    y_samples = np.linspace(origin[1] - 0.90 * radius[1], origin[1] + 0.32 * radius[1], 17)
    rear = []
    for y in y_samples:
        section = scalp[np.abs(scalp[:, 1] - y) < 0.12 * radius[1]]
        sides = [section[(section[:, 0] - origin[0]) * sign > 0.26 * radius[0], 2] for sign in (-1, 1)]
        rear.append(np.mean([np.quantile(z, 0.10) for z in sides]) if min(map(len, sides)) >= 35 else np.nan)
    valid = np.isfinite(rear)
    if valid.sum() < 5:
        return fill
    target = np.interp(fill[:, 1], y_samples[valid], np.array(rear)[valid])
    lateral = 1 - _smoothstep((np.abs(direction[:, 0]) - 0.17) / 0.55)
    rearward = _smoothstep((-direction[:, 2] - 0.32) / 0.40)
    height = _smoothstep((fill[:, 1] - y_samples[valid][0] + 0.10) / 0.20)
    height *= 1 - _smoothstep((fill[:, 1] - y_samples[valid][-1] + 0.04) / 0.21)
    strength = lateral * rearward * height * _smoothstep((distance - 0.035) / 0.18)
    corrected = fill.copy()
    corrected[:, 2] -= np.clip(fill[:, 2] - target, 0, 0.34) * strength
    return corrected


def _completion_samples(vertices, faces, colors, origin, radius, points, point_colors, *, open_base=False,
                        hair=None):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(((vertices - origin) / radius).astype(np.float32)),
                        o3d.core.Tensor(faces.astype(np.uint32)))
    n = 48_000 if hair is not None else 26_000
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
    if open_base:
        gap = gap[rays[gap, 1] < 0.52]
    if hair is not None:
        scalp = (((rays[:, 2] < 0.27) & (rays[:, 1] < 0.15)) | (rays[:, 1] < -0.72)
                 | ((rays[:, 2] < -0.59) & (rays[:, 1] < 0.53)))
        gap = np.flatnonzero(~seen & scalp)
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
    if hair is not None:
        # Tepedeki karşılıklı kenarların arasına düzenli hacim ver, saç tellerini yalnız ölçülü tarafta bırak.
        scalp_core = _smoothstep((dist[:, 0] - 0.03) / 0.26)
        r += scalp_core * ((direction[:, 1] < -0.28) | (direction[:, 2] < -0.63)) * 0.075
    fill = origin + direction * r[:, None] * radius
    if hair is not None:
        fill = _extend_rear_scalp(fill, direction, dist[:, 0], points, hair, origin, radius)
    normals = direction / radius
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    uv = hit["primitive_uvs"].numpy()[seen]
    bary = np.c_[1 - uv.sum(axis=1), uv]
    tri = hit["primitive_ids"].numpy()[seen]
    visible_rgb = np.einsum("ni,nic->nc", bary, colors[faces[tri]])
    rgb = (visible_rgb[ids] * weight[:, :, None]).sum(axis=1)
    # Desteksiz arkanın rengi aynı yükseklikteki gerçek saç örneklerinden yumuşakça devam eder.
    rear = points[:, 2] < origin[2] - 0.30 * radius[2]
    if hair is not None and int((rear & hair).sum()) >= 200:
        rear &= hair
    fallback = np.median(point_colors[rear], axis=0) if hair is not None and rear.sum() >= 30 else np.median(point_colors, axis=0)
    height = np.linspace(origin[1] - radius[1], origin[1] + radius[1], 12)
    swatches = []
    for level in height:
        sample = rear & (np.abs(points[:, 1] - level) < 0.22 * radius[1])
        swatches.append(np.median(point_colors[sample], axis=0) if sample.sum() >= 30 else fallback)
    palette = np.column_stack([np.interp(fill[:, 1], height, np.array(swatches)[:, c]) for c in range(3)])
    blend = 0.88 * _smoothstep((dist[:, 0] - 0.025) / 0.14) * (direction[:, 2] < 0.2)
    if hair is not None:
        blend = np.maximum(blend, 0.92 * _smoothstep((dist[:, 0] - 0.014) / 0.12) * scalp[gap[select]])
    return fill, normals, rgb * (1 - blend[:, None]) + palette * blend[:, None]


def _open_edges(faces):
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return int((counts == 1).sum())


def _rear_depths(q, rows):
    depth = np.full((2, len(rows)), np.nan)
    for i, side in enumerate((-1, 1)):
        section = q[(q[:, 0] * side > 0.31) & (q[:, 0] * side < 1.11) & (q[:, 2] < -0.98)]
        for j, row in enumerate(rows):
            z = section[np.abs(section[:, 1] - row) < 0.13, 2]
            if len(z) >= 30:
                depth[i, j] = np.quantile(z, 0.07)
    return depth


def _rebalance_rear(vertices, observed):
    rows = np.linspace(-1.16, 0.78, 22)
    depth = _rear_depths(observed, rows)
    paired = np.isfinite(depth).all(axis=0)
    if paired.sum() < 6:
        return vertices, {"applied": False}
    difference = depth[0, paired] - depth[1, paired]
    correction = np.clip(0.78 * np.maximum(np.abs(difference) - 0.075, 0.0), 0.0, 0.37)
    shifts = np.sign(difference) * correction
    smooth = np.convolve(np.pad(shifts, 2, mode="edge"), np.array([1, 2, 3, 2, 1]) / 9, mode="valid")
    y, side, z = vertices[:, 1], vertices[:, 0], vertices[:, 2]
    profile = np.interp(y, rows[paired], smooth)
    support = _smoothstep((-z - 1.05) / 0.88)
    support *= _smoothstep((side * np.sign(profile) - 0.01) / 0.50)
    support *= _smoothstep((y + 1.50) / 0.27)
    moved = vertices.copy()
    moved[:, 2] += np.abs(profile) * support
    before, after = _rear_depths(vertices, rows), _rear_depths(moved, rows)
    valid = np.isfinite(before).all(axis=0) & np.isfinite(after).all(axis=0)
    return moved, {"applied": bool(np.any(np.abs(profile) * support)),
                   "depth_gap_before_io": round(float(np.median(np.abs(before[0, valid] - before[1, valid]))), 4)
                   if valid.any() else None,
                   "depth_gap_after_io": round(float(np.median(np.abs(after[0, valid] - after[1, valid]))), 4)
                   if valid.any() else None}


def _restore_front(q, rgb, reference, faces, colors, nasal_frame=None):
    import open3d as o3d

    x, y, z = q.T
    weight = (1.0 - _smoothstep((np.abs(x) - 0.57) / 0.34)) * _smoothstep((z + 0.43) / 0.42)
    weight *= _smoothstep((y + 0.64) / 0.20)
    if nasal_frame is not None:
        from backend.reconstruction.nose_surface import nasal_weight

        weight *= 1.0 - _smoothstep(nasal_weight(q, nasal_frame) / 0.45)
    ids = np.flatnonzero(weight > 0.01)
    if not len(ids):
        return q, rgb
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(reference.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    rays = np.zeros((len(ids), 6), dtype=np.float32)
    rays[:, :2] = q[ids, :2]
    rays[:, 2], rays[:, 5] = 2.0, -1.0
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    depth = 2.0 - hit["t_hit"].numpy()
    visible = np.isfinite(depth) & (np.abs(depth - z[ids]) < 0.18)
    ids = ids[visible]
    mix = weight[ids] * (1.0 - _smoothstep((np.abs(depth[visible] - z[ids]) - 0.09) / 0.09))
    uv = hit["primitive_uvs"].numpy()[visible]
    bary = np.c_[1 - uv.sum(axis=1), uv]
    sampled = np.einsum("ni,nic->nc", bary, colors[faces[hit["primitive_ids"].numpy()[visible]]])
    q[ids, 2] += mix * (depth[visible] - z[ids])
    rgb[ids] = rgb[ids] * (1.0 - mix[:, None]) + sampled * mix[:, None]
    return q, rgb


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


def complete_head(fused: FusedHead, bundle, *, open_base=False, nasal_cleanup=False,
                  scalp_segmenter=None, poisson_threads=8, clean_topology=True) -> FusedHead:
    """clean_topology: FLAME/GLB hattı için manifold temizliği (main). Yerel sürüm arayüzü (v12–v20) kapalı çalışır,
    böylece önceki sürüm çıktıları aynı kalır."""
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
    reference = frame.to_face(fused.mesh_vertices) / io
    hair = _hair_samples(fused, bundle, scalp_segmenter)[keep] if scalp_segmenter is not None else None
    inferred = _completion_samples(reference, fused.mesh_faces, fused.mesh_colors,
                                   origin, radius, observed[keep], fused.colors[keep], open_base=open_base, hair=hair)
    if inferred is None:
        fused.stats["head_completion"] = {"applied": False, "reason": "Tamamlanabilir açıklık bulunamadı"}
        return fused
    fill, normals, colors = inferred
    observed_points, observed_rgb = fused.points[keep], fused.colors[keep]
    observed_normals, observed_ids = fused.normals[keep], fused.view_ids[keep]
    refinements = {}
    if nasal_cleanup:
        from backend.reconstruction.nose_surface import reconcile_nose

        ear_clean = replace(fused, points=observed_points, colors=observed_rgb,
                            normals=observed_normals, view_ids=observed_ids)
        observed_points, observed_rgb, observed_normals, observed_ids, refinements["nasal_cleanup"] = reconcile_nose(
            ear_clean, bundle.views[0], frame, preserve_base=hair is not None,
        )
    clean = frame.to_face(observed_points) / io if nasal_cleanup else observed[keep]
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([observed_points, frame.to_world(fill * io)])))
    cloud.normals = o3d.utility.Vector3dVector(np.vstack([observed_normals, normals @ frame.rot]))
    cloud.colors = o3d.utility.Vector3dVector(np.vstack([observed_rgb, colors]) / 255.0)
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=8, n_threads=poisson_threads)
    labels, count, _ = mesh.cluster_connected_triangles()
    if not len(count):
        fused.stats["head_completion"] = {"applied": False, "reason": "Tamamlanan yüzey boş çıktı"}
        return fused
    mesh.remove_triangles_by_mask(np.asarray(labels) != np.argmax(count))
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > 360_000:
        mesh = mesh.simplify_quadric_decimation(360_000)
    if clean_topology:
        try:
            refinements["topology_removed_triangles"] = _clean_topology(mesh)
        except ValueError:
            return replace(fused, stats={**fused.stats, "head_completion": {
                "applied": False,
                "reason": "Tamamlama adayı tutarlı yönlendirilemedi; kaynak yüzey korundu",
            }})
        refinements["edge_manifold"] = bool(mesh.is_edge_manifold(allow_boundary_edges=True))
    q = frame.to_face(np.asarray(mesh.vertices)) / io
    _, distance = _nearest(np.vstack([clean, fill]), q, 1)
    # Poisson'un örneklerden uzağa taşan bölümlerini yaklaşık baş zarfına geri çek.
    offset = (q - origin) / radius
    norm = np.linalg.norm(offset, axis=1)
    unsupported = _smoothstep((distance[:, 0] - 0.035) / 0.16)
    factor = 1.0 - unsupported * np.maximum(0, 1.0 - 1.08 / np.maximum(norm, 1e-6))
    surface = origin + offset * (radius * factor[:, None])
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    before, after = _open_edges(fused.mesh_faces), _open_edges(faces)
    if not open_base and after > 0.8 * before:
        fused.stats["head_completion"] = {"applied": False, "reason": "Baş açıklığı güvenilir biçimde azalmadı",
                                          "open_edges_before": before, "open_edges_candidate": after}
        return fused
    rgb = np.asarray(mesh.vertex_colors) * 255
    # Derin boşlukta Poisson bir sınırın parlak pikselini tüm yamaya taşıyabilir.
    # Fotoğraf geometrisine yakın köşeler özgün renklerini korur.
    _, capture_dist = _nearest(clean, q, 1)
    approx = np.flatnonzero(capture_dist[:, 0] > 0.038)
    if len(approx):
        nearest_fill, fill_dist = _nearest(fill, q[approx], min(8, len(fill)))
        match = fill_dist[:, 0] < 0.85 * capture_dist[approx, 0]
        strength = 0.90 * _smoothstep((capture_dist[approx, 0] - 0.038) / 0.12) * match
        color_weights = 1.0 / np.maximum(fill_dist, 0.012)
        color_weights /= color_weights.sum(axis=1, keepdims=True)
        shade = (colors[nearest_fill] * color_weights[:, :, None]).sum(axis=1)
        rgb[approx] = rgb[approx] * (1 - strength[:, None]) + shade * strength[:, None]
    if open_base:
        # Ölçülen çene kenarını koru, altındaki ve arkasındaki boşluğu açık bırak.
        unsupported = capture_dist[:, 0] > 0.070
        if hair is not None:
            # Arka saç hattı ile çene altındaki açıklığı her başta ayrı tut.
            rear_z = origin[2] - 0.51 * radius[2]
            below_jaw = (q[:, 1] > 0.56) & (q[:, 2] > rear_z) & (q[:, 2] < -0.13)
            below_jaw |= (q[:, 1] > origin[1] + 0.73 * radius[1]) & (q[:, 2] < -0.22)
        else:
            below_jaw = (q[:, 1] > 0.61) & (q[:, 2] < -0.16) & (q[:, 2] > -1.80)
        open_faces = ~(unsupported & below_jaw)[faces].any(axis=1)
        faces = faces[open_faces]
        surface, refinements["rear_balance"] = _rebalance_rear(surface, observed)
        surface, rgb = _restore_front(surface, rgb, reference, fused.mesh_faces, fused.mesh_colors,
                                      nasal_frame=frame if nasal_cleanup else None)
        used, compact = np.unique(faces, return_inverse=True)
        faces = compact.reshape(-1, 3).astype(np.int32)
        surface, rgb = surface[used], rgb[used]
        refinements["open_base"] = True
        refinements["under_jaw_triangles_removed"] = int((~open_faces).sum())
        if hair is not None:
            refinements["hair_reference_points"] = int(hair.sum())
        after = _open_edges(faces)
    vertices = frame.to_world(surface * io)
    rgb = np.clip(rgb, 0, 255).round().astype(np.uint8)
    stats = {**fused.stats, "head_completion": {
        "applied": True, "estimated_points": len(fill), "ear_overlap_removed": int((~keep).sum()),
        "triangles": len(faces), "open_edges_before": before, "open_edges_after": after, **refinements,
        "completion_is_measured_anatomy": False,
    }}
    return replace(fused, points=observed_points, colors=observed_rgb, view_ids=observed_ids,
                   normals=observed_normals, stats=stats, mesh_vertices=vertices.astype(np.float32),
                   mesh_faces=faces, mesh_colors=rgb)
