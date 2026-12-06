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


def _cavities(rgb, landmarks):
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
<<<<<<< HEAD
        # Compare with the search region, not one fixed pixel count. A close
        # underside capture can show larger, still distinct nostril cavities.
        fraction = selected.sum() / max(int(zone.sum()), 1)
        if not 0.015 <= fraction <= 0.45:
=======
        if not 70 <= selected.sum() <= 1400:
>>>>>>> 5d731f08cfcaceb7d208e0fa2ed66a20a0d3f219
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


def _register(front, front_face: FaceAnalysis, below_face: FaceAnalysis, shape, frame, *, texture=False):
    """Yüz işaretlerinden alttan kamerayı, burun işaretlerinden yerel fotoğraf hizasını kur."""
    ids = [33, 133, 362, 263, 61, 291, 0, 17, 199, 168, 205, 425, 64, 294, 1]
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
        ok, r, t = cv2.solvePnP(points[:-1], uv[:-1], k, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        r, t = cv2.solvePnPRefineLM(points[:-1], uv[:-1], k, None, r, t)
        rotation = cv2.Rodrigues(r)[0]
        location = -rotation.T @ t.ravel()
        face_location = frame.rot @ location
        if face_location[1] <= 0.7 or face_location[2] <= 0.35:
            continue
        projected = cv2.projectPoints(points, r, t, k, None)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected[:-1] - uv[:-1]) ** 2, axis=1)))) / eye_px
        tip_error = float(np.linalg.norm(projected[-1] - uv[-1])) / eye_px
        score = rms + 0.20 * tip_error + 0.008 * abs(1.2 - factor)
        if best is None or score < best[0]:
            best = (score, rms, tip_error, k, rotation, t.ravel(), location, projected[-3:])
    if best is None or best[1] > 0.065 or best[2] > 0.13:
        return None
    _, rms, tip_error, k, rotation, t, location, projected = best
    if texture:
        # Kanatlar yerel ölçek ve konum verir. Uçtaki poz farkı deliklerin arasına makaslama olarak yansımasın.
        if rms > 0.045 or tip_error > 0.085:
            return None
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


def blend_under_nose_texture(vertices, faces, colors, front, front_face, rgb, below_face, frame):
    """İki deliği ve çevresindeki teni tek fotoğraf yaması olarak, yalnız görülebilen yüzeye aktar."""
    if front_face is None or below_face is None:
        return colors, {"applied": False, "reason": "Alttan fotoğrafta yüz işaretleri bulunamadı"}
    cavities, patch = _cavities(rgb, below_face.mesh_px[:, :2])
    if len(cavities) != 2:
        return colors, {"applied": False, "reason": "Fotoğrafta iki burun deliği doğrulanamadı"}
    camera = _register(front, front_face, below_face, rgb.shape, frame, texture=True)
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
    result = colors.copy()
    result[ids] = np.rint(colors[ids] * (1.0 - weight[:, None]) + replacement * weight[:, None]).astype(np.uint8)
    return result, {**report, "applied": True, "changed_vertices": int(np.any(result != colors, axis=1).sum()),
                    "max_recess_io": 0.0}
