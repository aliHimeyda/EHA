"""Alttan fotoğrafla burun tabanının görünür kısmını düzeltir."""

from __future__ import annotations

import cv2
import numpy as np

from backend.reconstruction import nose_silhouette as NS
from backend.reconstruction.face_analysis import FaceAnalysis
from backend.reconstruction.nose_relief import _smoothstep
from backend.reconstruction.preprocess import apply_homogeneous


def center_tip(vertices, frame, front):
    """Yüzeydeki uç konumunu ön fotoğraftaki uç ve burun kanadı işaretlerine yaklaştır."""
    io = frame.interocular
    q = frame.to_face(vertices) / io
    tip = frame.tip / io
    band = (np.abs(q[:, 1] - tip[1] + 0.075) < 0.11) & (np.abs(q[:, 0] - tip[0]) < 0.34)
    if band.sum() < 30:
        return vertices, {"applied": False}
    near = q[band]
    is_crest = near[:, 2] >= np.quantile(near[:, 2], 0.94)
    crest = near[is_crest]
    observed = float(np.median(crest[:, 0]))
    target = tip[0]
    if front.landmark_valid[5:7].all():
        wing_a, wing_b = (NS._landmark_world(front, i) for i in (5, 6))
        if wing_a is not None and wing_b is not None:
            wings_mid = frame.to_face(((wing_a + wing_b) / 2)[None])[0, 0] / io
            target = 0.82 * target + 0.18 * wings_mid
    amount = float(np.clip(0.78 * (target - observed), -0.055, 0.055))
    vertical = 1.0 - _smoothstep(np.abs(q[:, 1] - tip[1] + 0.075) / 0.28)
    lateral = 1.0 - _smoothstep((np.abs(q[:, 0] - observed) - 0.05) / 0.31)
    behind = 1.0 - _smoothstep((np.median(crest[:, 2]) - q[:, 2] - 0.06) / 0.21)
    shift = vertical * lateral * behind * amount
    effective = float(np.median(shift[np.flatnonzero(band)[is_crest]]))
    moved = vertices + (shift * io)[:, None] * frame.rot[0]
    return moved.astype(vertices.dtype), {"applied": bool(np.any(shift)), "observed_x_io": round(observed, 4),
                                         "target_x_io": round(float(target), 4),
                                         "residual_before_io": round(abs(observed - target), 4),
                                         "residual_after_io": round(abs(observed + effective - target), 4)}


def _cavities(rgb, landmarks, *, wide=False):
    """Göz doğrultusuna göre döndürülmüş burun altı yamasında iki koyu bileşen ara."""
    eye_a, eye_b = landmarks[[33, 263]]
    axis = eye_b - eye_a
    width = float(np.linalg.norm(landmarks[294] - landmarks[64]))
    length = float(np.linalg.norm(axis))
    if width < 16 or length < width or not np.isfinite([width, length]).all():
        return [], None
    axis = axis / length
    down = np.array([-axis[1], axis[0]])
    basis = np.stack([axis, down], axis=1) * width
    tip = landmarks[1]
    u, v = np.meshgrid(np.linspace(-0.52, 0.52, 161), np.linspace(-0.16, 0.40, 88))
    unit = np.stack([u, v], axis=-1)
    px = unit @ basis.T + tip
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    patch = cv2.remap(gray, px[:, :, 0].astype(np.float32), px[:, :, 1].astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    patch = cv2.GaussianBlur(patch, (3, 3), 0.7)
    cavities = []
    for side in (-1, 1):
        zone = (u * side > 0.10) & (u * side < 0.48) & (v < 0.32)
        skin = float(np.percentile(patch[zone], 70))
        dark = (patch < skin * 0.64) & zone
        count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
        if count < 2 or skin < 40:
            continue
        component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        selected = labels == component
        if wide:
            if not 70 <= selected.sum() <= 2200:
                continue
        # Yakın alttan çekimde delik daha büyük görünür (main): arama alanına oranla da kabul edilir.
        elif not (70 <= selected.sum() <= 1400 or 0.015 <= selected.sum() / max(int(zone.sum()), 1) <= 0.45):
            continue
        positions = unit[selected]
        center = positions.mean(axis=0)
        if not (0.14 < center[0] * side < 0.42 and -0.08 < center[1] < 0.24):
            continue
        distance = cv2.distanceTransform(selected.astype(np.uint8), cv2.DIST_L2, 5)
        alpha = _smoothstep(distance / max(2.0, 0.40 * float(distance.max())))
        alpha = cv2.GaussianBlur(alpha, (5, 5), 1.1)
        ratio = float(np.median(patch[selected])) / skin
        cavities.append((side, tip + basis @ center, alpha, ratio))
    return cavities, (tip, basis, (u[0, 0], v[0, 0]), (u[0, 1] - u[0, 0], v[1, 0] - v[0, 0]))


def _register(front, front_face: FaceAnalysis, below_face: FaceAnalysis, shape, frame, *, texture=False,
              base_anchors=False):
    """Yüz işaretlerinden alttan kamerayı, burun işaretlerinden yerel fotoğraf hizasını kur."""
    ids = [33, 133, 362, 263, 61, 291, 0, 17, 199, 168, 205, 425, 64, 294, 1]
    if base_anchors:
        ids.insert(-1, 2)
    front_px = apply_homogeneous(front.original_to_model_px, front_face.mesh_px[ids, :2])
    h0, w0 = front.world_points.shape[:2]
    front_xy = np.rint(front_px).astype(int)
    if not np.all((front_xy[:, 0] > 0) & (front_xy[:, 0] < w0 - 1)
                  & (front_xy[:, 1] > 0) & (front_xy[:, 1] < h0 - 1)):
        return None
    points = np.stack([np.median(front.world_points[y-1:y+2, x-1:x+2].reshape(-1, 3), axis=0)
                       for x, y in front_xy]).astype(np.float64)
    if not np.isfinite(points).all():
        return None
    points = (points - frame.origin) / frame.interocular
    uv = below_face.mesh_px[ids, :2].astype(np.float64)
    eye_px = float(np.linalg.norm(uv[3] - uv[0]))
    if eye_px < 30:
        return None
    h, w = shape[:2]
    best = None
    for factor in (0.85, 1.0, 1.25, 1.5, 1.8):
        k = np.array([[w * factor, 0.0, w / 2], [0.0, w * factor, h / 2], [0.0, 0.0, 1.0]])
        fit = slice(None, -2 if base_anchors else -1)
        ok, r, t = cv2.solvePnP(points[fit], uv[fit], k, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        r, t = cv2.solvePnPRefineLM(points[fit], uv[fit], k, None, r, t)
        rotation = cv2.Rodrigues(r)[0]
        location = -rotation.T @ t.ravel()
        face_location = frame.rot @ location
        if face_location[1] <= 0.7 or face_location[2] <= 0.35:
            continue
        projected = cv2.projectPoints(points, r, t, k, None)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected[fit] - uv[fit]) ** 2, axis=1)))) / eye_px
        tip_error = float(np.linalg.norm(projected[-1] - uv[-1])) / eye_px
        score = rms + 0.20 * tip_error + 0.008 * abs(1.2 - factor)
        if best is None or score < best[0]:
            best = (score, rms, tip_error, k, rotation, t.ravel(), location, projected[-4 if base_anchors else -3:])
    if best is None or best[1] > 0.065 or best[2] > 0.13:
        return None
    _, rms, tip_error, k, rotation, t, location, projected = best
    if texture:
        # Kanatlar yerel ölçek ve konum verir. Uçtaki poz farkı deliklerin arasına makaslama olarak yansımasın.
        if rms > 0.045 or tip_error > 0.085:
            return None
        if base_anchors:
            source, target = uv[-4:-1], projected[:3]
            source_center, target_center = source.mean(axis=0), target.mean(axis=0)
            x, y = source - source_center, target - target_center
            den = float((x**2).sum())
            if den < 1.0:
                return None
            a = float((x * y).sum()) / den
            b = float((x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]).sum()) / den
            linear = np.array([[a, -b], [b, a]])
            scale = float(np.hypot(a, b))
            offset = target_center - linear @ source_center
            errors = source @ linear.T + offset - target
            width = float(np.linalg.norm(source[1] - source[0]))
            local_error = float(np.linalg.norm(errors, axis=1).max() / max(width, 1e-6))
            if local_error > 0.14 and abs(errors[2, 0]) < 0.08 * width:
                # Ortadaki noktanın derinliği önden kapanabiliyor. Yüksekliği deliklere paylaştırma.
                x, y = source[1] - source[0], target[1] - target[0]
                den = float(x @ x)
                if den < 1.0:
                    return None
                a, b = float(x @ y) / den, float(x[0] * y[1] - x[1] * y[0]) / den
                linear = np.array([[a, -b], [b, a]])
                scale = float(np.hypot(a, b))
                offset = target[:2].mean(axis=0) - linear @ source[:2].mean(axis=0)
                error = source[2] @ linear.T + offset - target[2]
                local_error = float(abs(error[0]) / max(width, 1e-6))
            if not 0.79 <= scale <= 1.22 or abs(np.arctan2(b, a)) > 0.24 or local_error > 0.14:
                return None
            warp = np.column_stack((linear, offset))
            return k, rotation, t, location, warp, {
                "rms_io": round(rms, 4), "tip_error_io": round(tip_error, 4),
                "nasal_base_max_error_width": round(local_error, 4),
            }
        a, b = uv[-2] - uv[-3], projected[1] - projected[0]
        scale = float(np.linalg.norm(b) / max(np.linalg.norm(a), 1e-6))
        offset = projected[:2].mean(axis=0) - uv[-3:-1].mean(axis=0)
        width = float(np.linalg.norm(a))
        if not 0.84 <= scale <= 1.18 or np.linalg.norm(offset) > 0.18 * width:
            return None
        center = uv[-3:-1].mean(axis=0)
        warp = np.column_stack((np.eye(2) * scale, center * (1.0 - scale) + 0.7 * offset))
        return k, rotation, t, location, warp, {"rms_io": round(rms, 4), "tip_error_io": round(tip_error, 4)}
    warp = cv2.getAffineTransform(uv[-3:].astype(np.float32), projected.astype(np.float32))
    scales = np.linalg.svd(warp[:, :2], compute_uv=False)
    if scales[0] > 1.55 or scales[-1] < 0.55 or np.linalg.det(warp[:, :2]) <= 0:
        # Burun üçgeni kararsızsa kalibre kamerayı uç işaretine göre yalnızca ötele.
        warp = np.column_stack((np.eye(2), projected[-1] - uv[-1]))
    return k, rotation, t, location, warp, {"rms_io": round(rms, 4), "tip_error_io": round(tip_error, 4)}


def shape_nostrils(vertices, faces, colors, front, front_face, rgb, below_face, frame):
    if front_face is None or below_face is None:
        return vertices, colors, {"applied": False, "reason": "Alttan görüntüde yüz işaretleri bulunamadı"}
    cavities, patch = _cavities(rgb, below_face.mesh_px[:, :2])
    if len(cavities) != 2:
        return vertices, colors, {"applied": False, "reason": "İki burun deliği güvenle bulunamadı"}
    camera = _register(front, front_face, below_face, rgb.shape, frame)
    if camera is None:
        return vertices, colors, {"applied": False, "reason": "Alttan fotoğrafın hizası güvenilir bulunmadı"}
    import open3d as o3d

    k, rotation, t, location, warp, report = camera
    q = (vertices.astype(np.float64) - frame.origin) / frame.interocular
    canonical = q @ frame.rot.T
    tip = frame.tip / frame.interocular
    camera_points = q @ rotation.T + t
    projected = camera_points @ k.T
    uv = projected[:, :2] / projected[:, 2:3]
    centers = np.stack([warp[:, :2] @ center + warp[:, 2] for _, center, _, _ in cavities])
    direction = np.column_stack((centers, np.ones(2))) @ np.linalg.inv(k).T @ rotation
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(q.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    rays = np.column_stack((np.broadcast_to(location, (2, 3)), direction)).astype(np.float32)
    hits = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    if not np.isfinite(hits).all():
        return vertices, colors, {"applied": False, "reason": "Burun deliği ışınları yüzeye oturmadı"}
    anchors = location + hits[:, None] * direction
    local = anchors @ frame.rot.T
    safe = ((np.abs(local[:, 0] - tip[0]) < 0.36) & (local[:, 1] > tip[1] - 0.14)
            & (local[:, 1] < tip[1] + 0.20) & (local[:, 2] > tip[2] - 0.25))
    if not safe.all() or not local[0, 0] < local[1, 0]:
        return vertices, colors, {"applied": False, "reason": "Fotoğraftaki delikler burun altıyla örtüşmedi"}
    depth = np.zeros(len(q))
    tone = np.ones(len(q))
    counts = {}
    patch_tip, basis, start, step = patch
    photo_uv = (uv - warp[:, 2]) @ np.linalg.inv(warp[:, :2]).T
    patch_xy = ((photo_uv - patch_tip) @ np.linalg.inv(basis).T - start) / step
    for i, (side, _, alpha, ratio) in enumerate(cavities):
        py, px = np.nonzero(alpha > 0.001)
        match = np.flatnonzero((patch_xy[:, 0] >= px.min() - 1) & (patch_xy[:, 0] <= px.max() + 1)
                               & (patch_xy[:, 1] >= py.min() - 1) & (patch_xy[:, 1] <= py.max() + 1))
        shape = np.zeros(len(q))
        for indices in np.array_split(match, max(1, (len(match) + 3999) // 4000)):
            if len(indices):
                xy = patch_xy[indices].astype(np.float32)
                shape[indices] = cv2.remap(alpha, xy[:, :1], xy[:, 1:], cv2.INTER_LINEAR).ravel()
        visibility = 1.0 - _smoothstep((np.abs(camera_points[:, 2] - hits[i]) - 0.02) / 0.11)
        zone = (1.0 - _smoothstep((np.abs(canonical[:, 0] - tip[0]) - 0.26) / 0.11))
        zone *= 1.0 - _smoothstep((np.abs(canonical[:, 1] - local[i, 1]) - 0.08) / 0.10)
        weight = shape * visibility * zone
        depth = np.maximum(depth, 0.030 * weight)
        tone = np.minimum(tone, 1.0 - np.clip(1.0 - ratio, 0.30, 0.66) * weight)
        counts["right" if side < 0 else "left"] = int((weight > 0.05).sum())
    if min(counts.values()) < 8:
        return vertices, colors, {"applied": False, "reason": "Burun deliği başına yeterli yüzey örneği yok"}
    # Fotoğraf yönünde geriye doğru sığ içbükeylik. Üçgen bağlantıları korunur.
    ray = q - location
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    moved = vertices + (depth * frame.interocular)[:, None] * ray
    shaded = np.rint(colors * tone[:, None]).astype(colors.dtype)
    return moved.astype(vertices.dtype), shaded, {
        **report, "applied": True, "vertices_by_nostril": counts, "max_recess_io": round(float(depth.max()), 4),
    }


def blend_under_nose_texture(vertices, faces, colors, front, front_face, rgb, below_face, frame, *, limit_dark=False,
                             strict_dark=False):
    """İki deliği ve çevresindeki teni tek fotoğraf yaması olarak, yalnız görülebilen yüzeye aktar."""
    if front_face is None or below_face is None:
        return colors, {"applied": False, "reason": "Alttan fotoğrafta yüz işaretleri bulunamadı"}
    cavities, patch = _cavities(rgb, below_face.mesh_px[:, :2], wide=limit_dark)
    if len(cavities) != 2:
        return colors, {"applied": False, "reason": "Fotoğrafta iki burun deliği doğrulanamadı"}
    camera = _register(front, front_face, below_face, rgb.shape, frame, texture=True, base_anchors=limit_dark)
    if camera is None:
        return colors, {"applied": False, "reason": "Alttan fotoğrafın burun hizası kararsız"}
    import open3d as o3d

    k, rotation, t, location, warp, report = camera
    q = (vertices.astype(np.float64) - frame.origin) / frame.interocular
    local = q @ frame.rot.T
    tip = frame.tip / frame.interocular
    camera_points = q @ rotation.T + t
    projection = camera_points @ k.T
    uv = projection[:, :2] / projection[:, 2:3]
    photo_uv = (uv - warp[:, 2]) @ np.linalg.inv(warp[:, :2]).T
    patch_tip, basis, _, _ = patch
    face_uv = (photo_uv - patch_tip) @ np.linalg.inv(basis).T
    u, v = face_uv.T
    width = 1.0 - _smoothstep((np.abs(u) - 0.42) / 0.10)
    height = _smoothstep((v + 0.23) / 0.14) * (1.0 - _smoothstep((v - 0.27) / 0.14))
    weight = width * height * (1.0 - _smoothstep((np.abs(local[:, 0] - tip[0]) - 0.32) / 0.10))
    weight *= _smoothstep((local[:, 1] - tip[1] + 0.22) / 0.09)
    weight *= 1.0 - _smoothstep((local[:, 1] - tip[1] - 0.17) / 0.11)
    weight *= _smoothstep((local[:, 2] - tip[2] + 0.38) / 0.13)
    ids = np.flatnonzero(weight > 0.002)
    if len(ids) < 30:
        return colors, {"applied": False, "reason": "Burun altı için yeterli ortak yüzey bulunamadı"}
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(q.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    centers = np.stack([warp[:, :2] @ center + warp[:, 2] for _, center, _, _ in cavities])
    center_directions = np.c_[centers, np.ones(2)] @ np.linalg.inv(k).T @ rotation
    directions = np.vstack([center_directions, (q[ids] - location) / camera_points[ids, 2:3]])
    rays = np.hstack([np.broadcast_to(location, directions.shape), directions]).astype(np.float32)
    hits = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    if not np.isfinite(hits[:2]).all():
        return colors, {"applied": False, "reason": "Burun deliği çiftinin yüzey karşılığı bulunamadı"}
    anchors = (location + hits[:2, None] * center_directions) @ frame.rot.T
    pair = anchors - tip
    if not (pair[0, 0] < -0.025 and pair[1, 0] > 0.025 and abs(pair[0, 1] - pair[1, 1]) < 0.11
            and np.all(np.abs(pair[:, 1]) < 0.19) and np.all(np.abs(pair[:, 0]) < 0.32)):
        return colors, {"applied": False, "reason": "Delikler burun kanatlarının karşılıklı bölgelerine oturmadı"}
    visibility_gap = np.abs(camera_points[ids, 2] - hits[2:])
    # Ağ köşelerinde ışın sayısal olarak kenara değebilir. Arka yüzeye renk aktarılmasın.
    weight = weight[ids] * (1.0 - _smoothstep((visibility_gap - 0.008) / 0.032))
    xy = photo_uv[ids].astype(np.float32)
    samples = cv2.remap(rgb, xy[:, :1], xy[:, 1:], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    samples = samples.reshape(-1, 3).astype(np.float32)
    # Renk eşlemesini deliklerden ve modelin eski koyu çizgilerinden uzaktaki ten üzerinden yap.
    rim = (weight > 0.20) & (v[ids] < -0.045) & (np.abs(u[ids]) < 0.37)
    if rim.sum() < 12:
        return colors, {"applied": False, "reason": "Yama ile yüz dokusunu eşlemek için ortak ten bulunamadı"}
    gain = np.clip(np.median(colors[ids[rim]], axis=0) / np.maximum(np.median(samples[rim], axis=0), 1), 0.68, 1.52)
    replacement = np.clip(samples * gain, 0, 255)
    if limit_dark:
        # Yandan görülen burun duvarına, deliğin koyu iç kısmını taşırma.
        surface = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(q), o3d.utility.Vector3iVector(faces))
        surface.compute_vertex_normals()
        facing_down = np.asarray(surface.vertex_normals)[ids] @ frame.rot[1]
        delta = np.mean(colors[ids] - replacement, axis=1)
        darkness = _smoothstep((delta - 16) / 48)
        underside = 0.24 + 0.76 * _smoothstep((facing_down - 0.12) / 0.52)
        if strict_dark:
            # v16: delik karanlığı yalnız net aşağı bakan yüzeye; önden ve yandan görülen yüzeye hiç taşmasın.
            underside = _smoothstep((facing_down - 0.40) / 0.30)
        weight *= 1.0 - darkness * (1.0 - underside)
    result = colors.copy()
    result[ids] = np.rint(colors[ids] * (1.0 - weight[:, None]) + replacement * weight[:, None]).astype(np.uint8)
    return result, {**report, "applied": True, "changed_vertices": int(np.any(result != colors, axis=1).sum()),
                    "max_recess_io": 0.0}


def _vertex_normals(q, faces):
    import open3d as o3d

    surface = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(q), o3d.utility.Vector3iVector(faces))
    surface.compute_vertex_normals()
    return np.asarray(surface.vertex_normals)


def carve_nostrils(vertices, faces, front, front_face, rgb, below_face, frame, *, depth_io=0.05):
    """v16: alttan fotoğraftaki iki deliği, burun altında gerçek oval çukur olarak oy.

    Köşeler alttan kameranın ışını boyunca içeri itilir; böylece fotoğraftaki yerleri değişmez ve sonra
    aktarılan doku deliklerle aynı yere düşer. Yalnız aşağı bakan ve kameradan görülen burun altı oynar.
    """
    if front_face is None or below_face is None:
        return vertices, {"applied": False, "reason": "Alttan fotoğrafta yüz işaretleri bulunamadı"}
    cavities, patch = _cavities(rgb, below_face.mesh_px[:, :2], wide=True)
    if len(cavities) != 2:
        return vertices, {"applied": False, "reason": "Fotoğrafta iki burun deliği doğrulanamadı"}
    camera = _register(front, front_face, below_face, rgb.shape, frame, texture=True, base_anchors=True)
    if camera is None:
        return vertices, {"applied": False, "reason": "Alttan fotoğrafın burun hizası kararsız"}
    import open3d as o3d

    k, rotation, t, location, warp, report = camera
    q = (vertices.astype(np.float64) - frame.origin) / frame.interocular
    local = q @ frame.rot.T
    tip = frame.tip / frame.interocular
    camera_points = q @ rotation.T + t
    uv = (camera_points @ k.T)[:, :2] / (camera_points @ k.T)[:, 2:3]
    photo_uv = (uv - warp[:, 2]) @ np.linalg.inv(warp[:, :2]).T
    patch_tip, basis, start, step = patch
    patch_xy = ((photo_uv - patch_tip) @ np.linalg.inv(basis).T - start) / step
    zone = ((np.abs(local[:, 0] - tip[0]) < 0.34) & (local[:, 1] > tip[1] - 0.12) & (local[:, 1] < tip[1] + 0.22)
            & (local[:, 2] > tip[2] - 0.45))
    ids = np.flatnonzero(zone)
    if len(ids) < 30:
        return vertices, {"applied": False, "reason": "Burun altında yeterli yüzey yok"}
    # Kameradan görülen ilk yüzey mi?
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(q.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    directions = (q[ids] - location) / camera_points[ids, 2:3]
    rays = np.hstack([np.broadcast_to(location, directions.shape), directions]).astype(np.float32)
    hits = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    visible = np.abs(camera_points[ids, 2] - hits) < 0.02
    facing_down = _vertex_normals(q, faces)[ids] @ frame.rot[1]
    down = _smoothstep((facing_down - 0.40) / 0.30)
    shape = np.zeros(len(ids))
    counts = {}
    for side, _, alpha, _ in cavities:
        sample = cv2.remap(alpha, patch_xy[ids, :1].astype(np.float32), patch_xy[ids, 1:].astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()
        weight = sample * visible * down
        counts["right" if side < 0 else "left"] = int((weight > 0.3).sum())
        shape = np.maximum(shape, weight)
    if min(counts.values(), default=0) < 8:
        return vertices, {**report, "applied": False, "reason": "Delikler burun altına oturmadı", "vertices_by_nostril": counts}
    # Kenar tırtıklı olmasın: oyma şeklini yüzey üzerinde birkaç halka yumuşat, yalnız burun altında tut.
    field = np.zeros(len(q))
    field[ids] = shape
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    degree = np.bincount(edges[:, 0], minlength=len(q)).astype(float) + 1
    for _ in range(3):
        total = field.copy()
        np.add.at(total, edges[:, 0], field[edges[:, 1]])
        field = total / degree
    shape = _smoothstep(field[ids] / 0.6) * down
    # İki delik arasındaki köprü (columella) oyulmasın. Genişliği fotoğraftaki iki deliğin iç kenarlarından.
    inner = []
    for side, _, alpha, _ in cavities:
        cols = np.flatnonzero(alpha.max(axis=0) > 0.3)
        if len(cols):
            u = start[0] + (cols.min() if side > 0 else cols.max()) * step[0]
            inner.append(abs(u))
    half = float(np.clip(0.5 * np.mean(inner) if inner else 0.08, 0.035, 0.10)) if inner else 0.06
    offset = np.abs(local[ids, 0] - tip[0])
    shape *= _smoothstep((offset - 0.6 * half) / (0.8 * half))
    ray = q[ids] - location
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    moved = vertices.astype(np.float64).copy()
    moved[ids] += (depth_io * shape * frame.interocular)[:, None] * ray
    return moved.astype(vertices.dtype), {**report, "applied": True, "vertices_by_nostril": counts,
                                          "depth_io": depth_io}


def clean_nose_specks(vertices, faces, colors, frame, *, rounds=2):
    """Burnun üst ve yan yüzündeki tek tük koyu benekleri komşu renkle değiştir (burun altı ve delikler hariç)."""
    io = frame.interocular
    q = (vertices.astype(np.float64) - frame.origin) / io
    local = q @ frame.rot.T
    tip = frame.tip / io
    facing_down = _vertex_normals(q, faces) @ frame.rot[1]
    zone = ((np.abs(local[:, 0] - tip[0]) < 0.40) & (local[:, 1] > -0.30) & (local[:, 1] < tip[1] + 0.05)
            & (facing_down < 0.25))
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    result = colors.astype(np.float32).copy()
    fixed = np.zeros(len(colors), bool)
    for _ in range(rounds):
        # İki halka komşu ortalaması
        mean = result.copy()
        for _ in range(2):
            total = mean.copy()
            np.add.at(total, edges[:, 0], mean[edges[:, 1]])
            mean = total / (np.bincount(edges[:, 0], minlength=len(colors))[:, None] + 1)
        dark = zone & (result.mean(axis=1) < 0.72 * mean.mean(axis=1))
        result[dark] = mean[dark]
        fixed |= dark
    return np.rint(result).astype(colors.dtype), {"fixed_vertices": int(fixed.sum())}

def _subdivide_zone(vertices, faces, colors, inside, levels):
    """Yalnız işaretli bölgedeki üçgenleri dörde böl. Sınır kenarlarındaki yeni noktalar oynatılmadığı sürece çatlak olmaz."""
    vertices, colors, inside = vertices.astype(np.float64), colors.astype(np.float64), inside.copy()
    for _ in range(levels):
        selected = inside[faces].any(axis=1)
        chosen = faces[selected]
        if not len(chosen):
            break
        edges = np.sort(np.concatenate([chosen[:, [0, 1]], chosen[:, [1, 2]], chosen[:, [2, 0]]]), axis=1)
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        middle = len(vertices) + np.arange(len(unique))
        vertices = np.vstack([vertices, 0.5 * (vertices[unique[:, 0]] + vertices[unique[:, 1]])])
        colors = np.vstack([colors, 0.5 * (colors[unique[:, 0]] + colors[unique[:, 1]])])
        inside = np.concatenate([inside, inside[unique].any(axis=1)])
        ab, bc, ca = middle[inverse.reshape(-1)].reshape(3, -1)
        a, b, c = chosen.T
        faces = np.vstack([faces[~selected], np.column_stack([a, ab, ca]), np.column_stack([ab, b, bc]),
                           np.column_stack([ca, bc, c]), np.column_stack([ab, bc, ca])])
    return vertices, faces.astype(np.int64), colors


def _sample(image, xy, *, constant=None):
    """Çok sayıda noktayı örnekle. cv2.remap tek eksende 32767 sınırını aşmasın diye noktalar kareye dizilir."""
    count = len(xy)
    width = 1024
    rows = max(1, -(-count // width))
    grid = np.zeros((rows * width, 2), np.float32)
    grid[:count] = xy
    grid = grid.reshape(rows, width, 2)
    border = (dict(borderMode=cv2.BORDER_CONSTANT, borderValue=constant) if constant is not None
              else dict(borderMode=cv2.BORDER_REPLICATE))
    out = cv2.remap(image, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, **border)
    return out.reshape(rows * width, -1)[:count]


def _match_cavities(cavities, start, step, symmetry):
    """Her deliği, öbür deliğin columella eksenine göre aynası ile karıştır. Delikler birbirine benzesin."""
    if symmetry <= 0 or len(cavities) != 2:
        return cavities
    columns = []
    for side, _, alpha, _ in cavities:
        cols = np.flatnonzero(alpha.max(axis=0) > 0.02)
        columns.append(cols.min() if side > 0 else cols.max())
    axis = 0.5 * (columns[0] + columns[1])
    height, width = cavities[0][2].shape
    x = np.broadcast_to((2.0 * axis - np.arange(width, dtype=np.float32))[None], (height, width)).astype(np.float32)
    y = np.broadcast_to(np.arange(height, dtype=np.float32)[:, None], (height, width)).astype(np.float32)
    mirrored = [cv2.remap(alpha.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                for _, _, alpha, _ in cavities]
    return [(side, center, (1.0 - symmetry) * alpha + symmetry * mirrored[1 - i], ratio)
            for i, (side, center, alpha, ratio) in enumerate(cavities)]


def rebuild_nostrils(vertices, faces, colors, front, front_face, rgb, below_face, frame, *, depth_io=0.10, levels=2,
                     guard_views=(), symmetry=0.5, nose_warp=True, guard_angle=0.30, darken=0.35,
                     edge_softness=0.12, down_limit=0.10, front_limit=0.40, depth_ramp=0.7, dark_carve=False,
                     guard_fallback=False, skin_blend=1.0, _debug=None):
    """v17: v16 yüzeyinin yalnız burun altını alttan fotoğrafa göre yeniden kur.

    Burun altı ağı sıklaştırılır. İki delik fotoğraftaki tam biçimleriyle (aradaki columella dahil) aşağı bakan
    yüzeye çizilir ve alttan kameranın ışını boyunca derin çukur olarak oyulur. Önden görülen yüzeye dokunulmaz.
    symmetry: iki deliğin biçimi birbirinin aynasına bu oranda yaklaşır (yerleri fotoğraftaki gibi kalır).
    nose_warp: False ise burun işaretlerinden gelen yerel düzeltme (döndürme/kaydırma) kullanılmaz; v17.2'de
    bu düzeltme burun hattını yaklaşık 5° döndürüp yana kaydırdığı için kapalı.
    guard_views: bu kameralardan (ön, 45°) görülen yüzey v16'daki gibi kalır.
    Döner: köşeler, üçgenler, renkler, rapor.
    """
    dtype, color_type = vertices.dtype, colors.dtype
    original = (vertices, faces, colors)
    options = dict(depth_io=depth_io, levels=levels, symmetry=symmetry, nose_warp=nose_warp, guard_angle=guard_angle,
                   darken=darken, edge_softness=edge_softness, down_limit=down_limit, front_limit=front_limit,
                   depth_ramp=depth_ramp, dark_carve=dark_carve, skin_blend=skin_blend)
    if front_face is None or below_face is None:
        return vertices, faces, colors, {"applied": False, "reason": "Alttan fotoğrafta yüz işaretleri bulunamadı"}
    cavities, patch = _cavities(rgb, below_face.mesh_px[:, :2], wide=True)
    if len(cavities) != 2:
        return vertices, faces, colors, {"applied": False, "reason": "Fotoğrafta iki burun deliği doğrulanamadı"}
    camera = _register(front, front_face, below_face, rgb.shape, frame, texture=True, base_anchors=True)
    if camera is None:
        return vertices, faces, colors, {"applied": False, "reason": "Alttan fotoğrafın burun hizası kararsız"}
    import open3d as o3d

    k, rotation, t, location, warp, report = camera
    if not nose_warp:
        warp = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    io, tip = frame.interocular, frame.tip / frame.interocular

    def local_of(points):
        return ((points - frame.origin) / io) @ frame.rot.T

    local = local_of(vertices.astype(np.float64))
    lateral = np.abs(local[:, 0] - tip[0])
    zone = ((lateral < 0.38) & (local[:, 1] > tip[1] - 0.16) & (local[:, 1] < tip[1] + 0.26)
            & (local[:, 2] > tip[2] - 0.50))
    if zone.sum() < 30:
        return vertices, faces, colors, {"applied": False, "reason": "Burun altında yeterli yüzey yok"}
    vertices, faces, colors = _subdivide_zone(vertices, faces, colors, zone, levels)
    q = (vertices - frame.origin) / io
    local = q @ frame.rot.T
    lateral = np.abs(local[:, 0] - tip[0])
    camera_points = q @ rotation.T + t
    uv = (camera_points @ k.T)[:, :2] / (camera_points @ k.T)[:, 2:3]
    photo_uv = (uv - warp[:, 2]) @ np.linalg.inv(warp[:, :2]).T
    patch_tip, basis, start, step = patch
    face_uv = (photo_uv - patch_tip) @ np.linalg.inv(basis).T
    patch_xy = ((face_uv - start) / step).astype(np.float32)
    ids = np.flatnonzero((lateral < 0.36) & (local[:, 1] > tip[1] - 0.14) & (local[:, 1] < tip[1] + 0.24)
                         & (local[:, 2] > tip[2] - 0.48))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(q.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    directions = (q[ids] - location) / camera_points[ids, 2:3]
    rays = np.hstack([np.broadcast_to(location, directions.shape), directions]).astype(np.float32)
    hits = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    visible = 1.0 - _smoothstep((np.abs(camera_points[ids, 2] - hits) - 0.006) / 0.02)
    normals = _vertex_normals(q, faces)[ids]
    facing_down, facing_front = normals @ frame.rot[1], normals @ frame.rot[2]
    # Aşağı bakan burun tabanı. Önden görülen uç ve kanat yüzü (v16'da beğenilen kısım) korunur.
    surface = _smoothstep((facing_down - down_limit) / 0.25) * (1.0 - _smoothstep((facing_front - front_limit) / 0.25))
    u, v = face_uv[ids].T
    window = ((1.0 - _smoothstep((np.abs(u) - 0.48) / 0.08)) * _smoothstep((v + 0.20) / 0.10)
              * (1.0 - _smoothstep((v - 0.36) / 0.08)))
    window *= (1.0 - _smoothstep((lateral[ids] - 0.30) / 0.06)) * _smoothstep((local[ids, 1] - tip[1] + 0.13) / 0.06)
    window *= 1.0 - _smoothstep((local[ids, 1] - tip[1] - 0.18) / 0.06)
    weight = surface * visible * window
    # Ten boyaması sıkı sınırla: yalnız net aşağı bakan, önden bakmayan taban. Delik ise fotoğraftaki tam alanda.
    strict = _smoothstep((facing_down - 0.10) / 0.25) * (1.0 - _smoothstep((facing_front - 0.40) / 0.25))
    skin_weight = strict * visible * window
    # Önden ve 45°'den görülen yüzey v16'daki gibi kalsın: delik ne boyansın ne oyulsun.
    seen = np.zeros(len(ids))
    world_scene = o3d.t.geometry.RaycastingScene()
    world_scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    for view in guard_views:
        pose = np.asarray(view.world_to_camera, np.float64)
        center = -pose[:3, :3].T @ pose[:3, 3]
        offset = vertices[ids] - center
        distance = np.linalg.norm(offset, axis=1)
        rays = np.hstack([np.broadcast_to(center, offset.shape), offset / distance[:, None]]).astype(np.float32)
        gap = distance - world_scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        # Sıyırarak görülen (yüzeye çok yatık) taban sayılmaz; fotoğrafta da orası ince bir gölgedir.
        facing = np.einsum("ij,ij->i", normals, -offset / distance[:, None] @ frame.rot.T @ frame.rot)
        seen = np.maximum(seen, (1.0 - _smoothstep((gap / io - 0.004) / 0.012)) * _smoothstep((np.abs(facing) - guard_angle) / 0.25))
    weight *= 1.0 - seen
    skin_weight *= 1.0 - seen
    # Delik alanı: fotoğraftaki tam biçim (yumuşak kenar) ve derinlik (içe doğru artan).
    footprint = np.zeros(len(ids))
    core = np.zeros(len(ids))
    counts = {}
    for side, _, alpha, _ in _match_cavities(cavities, start, step, symmetry):
        sample = _sample(alpha, patch_xy[ids], constant=0).ravel()
        # Fotoğraftaki tam sınır: alfa kenarda sıfırdan başlar, sınırı içeri çekmemek için düşük eşik.
        edge = _smoothstep(sample / edge_softness) * weight
        counts["right" if side < 0 else "left"] = int((edge > 0.5).sum())
        footprint = np.maximum(footprint, edge)
        core = np.maximum(core, sample * weight)
    if _debug is not None:
        _debug.update(ids=ids, visible=visible, surface=surface, window=window, seen=seen, footprint=footprint,
                      raw=np.maximum.reduce([_sample(al, patch_xy[ids], constant=0).ravel() for _, _, al, _ in cavities]))
    lopsided = len(counts) == 2 and min(counts.values()) < 0.35 * max(counts.values())
    if (min(counts.values(), default=0) < 20 or lopsided) and guard_fallback and guard_views:
        # Ön kamera delikleri de görüyorsa (burun ucu kalkık / alttan çekilmiş ön foto) koruma deliği tümden siler.
        # guard_fallback bir görünüm listesiyse (ör. iki 90° profil) yedek o korumayla çalışır: yan hat bozulmaz.
        fallback = tuple(guard_fallback) if isinstance(guard_fallback, (tuple, list)) else ()
        vertices, faces, colors, retry = rebuild_nostrils(*original, front, front_face, rgb, below_face, frame,
                                                          guard_views=fallback, **options)
        return vertices, faces, colors, {**retry, "guard_dropped": True, "guarded_counts": counts}
    if min(counts.values(), default=0) < 20:
        return vertices.astype(dtype), faces, np.rint(colors).astype(color_type), {
            **report, "applied": False, "reason": "Delikler burun altına oturmadı", "vertices_by_nostril": counts}
    # Kenarlar tırtıklı olmasın: derinliği yüzey üzerinde iki halka yumuşat.
    field = np.zeros(len(q))
    field[ids] = core
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    degree = np.bincount(edges[:, 0], minlength=len(q)).astype(float) + 1
    for _ in range(2):
        total = field.copy()
        np.add.at(total, edges[:, 0], field[edges[:, 1]])
        field = total / degree
    depth = _smoothstep(field[ids] / depth_ramp) * footprint
    # Renk: aşağı bakan tabanı fotoğraftan boya (delik ve columella fotoğraftaki genişlikte), delik içi derinlikle koyulaşsın.
    xy = photo_uv[ids].astype(np.float32)
    samples = _sample(rgb, xy).reshape(-1, 3).astype(np.float64)
    rim = (skin_weight > 0.5) & (footprint < 0.05)
    if rim.sum() < 12:
        return vertices.astype(dtype), faces, np.rint(colors).astype(color_type), {
            **report, "applied": False, "reason": "Burun altı teni eşlenemedi"}
    dark_carved = 0
    if dark_carve:
        # Fotoğrafta koyu (delik içi) olup boyanan her yer oyulsun: düz yüzeyde siyah leke kalmasın.
        luma = samples @ np.array([0.299, 0.587, 0.114])
        skin_luma = float(np.median(luma[rim]))
        darkness = _smoothstep((skin_luma * 0.72 - luma) / (skin_luma * 0.30))
        dark = np.zeros(len(q))
        dark[ids] = darkness * np.maximum(skin_weight, footprint)
        dark = _ring_smooth(dark, faces, len(q), 2)[ids]
        dark_carved = int(((dark > depth + 0.05) & (dark > 0.3)).sum())
        depth = np.maximum(depth, dark)
    ray = q[ids] - location
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    moved = vertices.copy()
    moved[ids] += (depth_io * depth * io)[:, None] * ray
    gain = np.clip(np.median(colors[ids[rim]], axis=0) / np.maximum(np.median(samples[rim], axis=0), 1), 0.68, 1.52)
    replacement = np.clip(samples * gain, 0, 255) * (1.0 - darken * depth)[:, None]
    paint = np.maximum(skin_blend * skin_weight, footprint)
    result = colors.copy()
    result[ids] = colors[ids] * (1.0 - paint[:, None]) + replacement * paint[:, None]
    return moved.astype(dtype), faces, np.clip(np.rint(result), 0, 255).astype(color_type), {
        **report, "applied": True, "vertices_by_nostril": counts, "depth_io": depth_io, "nose_warp": nose_warp,
        "painted_vertices": int((paint > 0.05).sum()), "guarded_vertices": int((seen > 0.5).sum()),
        "dark_carved_vertices": dark_carved}


def _ring_smooth(values, faces, count, rings):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    degree = np.bincount(edges[:, 0], minlength=count).astype(float) + 1
    for _ in range(rings):
        total = values.copy()
        np.add.at(total, edges[:, 0], values[edges[:, 1]])
        values = total / degree[(slice(None),) + (None,) * (values.ndim - 1)]
    return values


def flatten_nose_base(vertices, faces, frame, *, iterations=200, lip_iterations=80, lip_band=(-0.02, 0.20),
                      lip_mouth_frac=None):
    """v17.3: burun altını katlanmasız, düz bir zar olarak ger ve üst dudaktaki keskin basamağı yumuşat.

    Burun altı: uç seviyesinin biraz üstünden burun-dudak birleşimine kadar, aşağı bakan yüzey. Sınırı (kanat kenarı,
    uç, dudak) sabit kalır; içi Laplace ile gerilir, böylece kıvrımlar ve çıkıntılar düzlenir.
    Dudak: burun altı ile ağız arasındaki bantta hafif Taubin; basamak söner, dudak hacmi korunur.
    """
    io = frame.interocular
    q = (vertices.astype(np.float64) - frame.origin) / io
    local = q @ frame.rot.T
    tip = frame.tip / io
    mouth = frame.mouth_down / io
    lateral = np.abs(local[:, 0] - tip[0])
    dy, dz = local[:, 1] - tip[1], local[:, 2] - tip[2]
    normals = _ring_smooth(_vertex_normals(q, faces), faces, len(q), 6)
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-9)[:, None]
    facing_down = normals @ frame.rot[1]
    base_end = 0.22
    if lip_mouth_frac is not None and np.isfinite(mouth - tip[1]) and mouth > tip[1]:
        # v20.1: zar üst dudağa inmez (uç–ağız mesafesinin %35inde biter; burun-dudak birleşimi ~%20).
        base_end = min(base_end, 0.35 * (mouth - tip[1]))
    base = (_smoothstep((dy + 0.06) / 0.05) * (1.0 - _smoothstep((dy - base_end) / 0.03))
            * (1.0 - _smoothstep((lateral - 0.24) / 0.06)) * _smoothstep((dz + 0.46) / 0.06)
            * _smoothstep((facing_down - 0.05) / 0.30))
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    degree = np.bincount(edges[:, 0], minlength=len(q)).astype(float)
    has = degree > 0
    points = vertices.astype(np.float64).copy()

    def laplace(p):
        mean = np.zeros_like(p)
        np.add.at(mean, edges[:, 0], p[edges[:, 1]])
        move = np.zeros_like(p)
        move[has] = mean[has] / degree[has, None] - p[has]
        return move

    for _ in range(iterations):
        points += (0.5 * base)[:, None] * laplace(points)
    # Burun tabanı ile üst dudağın birleştiği kıvrım: keskin kenarı yuvarlat (düz Laplace kenarı yumuşatır).
    # Bant ağız çizgisine inmez: uç–ağız mesafesi herkeste ~0,20 io; üst dudak hacmi korunur.
    lip_end = lip_band[1]
    if lip_mouth_frac is not None and np.isfinite(mouth - tip[1]) and mouth > tip[1]:
        lip_end = min(lip_end, lip_mouth_frac * (mouth - tip[1]))
    lip_zone = (_smoothstep((dy - lip_band[0]) / 0.03) * (1.0 - _smoothstep((dy - lip_end) / 0.03))
                * (1.0 - _smoothstep((lateral - 0.30) / 0.08)) * _smoothstep((dz + 0.60) / 0.08)
                * (1.0 - _smoothstep((dz + 0.14) / 0.05)))
    for _ in range(lip_iterations):
        points += (0.5 * lip_zone)[:, None] * laplace(points)
    moved = np.linalg.norm(points - vertices, axis=1) / io
    return points.astype(vertices.dtype), {"applied": True, "base_vertices": int((base > 0.1).sum()),
                                           "lip_vertices": int((lip_zone > 0.1).sum()), "lip_end_io": round(float(lip_end), 3), "base_end_io": round(float(base_end), 3),
                                           "max_move_io": round(float(moved.max()), 4)}
