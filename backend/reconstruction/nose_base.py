"""v16: burun tabanını (kanatlar, delikler, uç altı) alttan fotoğrafın VGGT derinliğinden kurar.

Alttan görünüm ayrı bir VGGT çalıştırmasından gelir (ana 5 görünüm değişmez). Derinlik, burun altı hariç burun
çevresine ölçekli ICP ile hizalanır. Sonra modelin burun altındaki köşeleri alttan kameranın ışını boyunca bu
derinliğe oturtulur. Alttan görünmeyen yüzey (burnun üstü, yanakların arkası) oynamaz.
"""

from __future__ import annotations

import numpy as np

from backend.reconstruction import nose_silhouette as NS
from backend.reconstruction.nose_relief import _smoothstep


def _align(points: np.ndarray, mesh: np.ndarray, frame: NS.FaceFrame):
    import open3d as o3d

    io = frame.interocular
    tip = frame.tip / io
    qp, qm = frame.to_face(points) / io, frame.to_face(mesh) / io

    def around(q):
        return (np.abs(q[:, 0] - tip[0]) < 0.9) & (q[:, 1] > tip[1] - 0.6) & (q[:, 1] < tip[1] + 0.5)

    def under(q):
        return (np.abs(q[:, 0] - tip[0]) < 0.35) & (q[:, 1] > tip[1] - 0.1) & (q[:, 1] < tip[1] + 0.22)

    ref = around(qm) & ~under(qm) & (qm[:, 2] > tip[2] - 0.9)
    src_mask = around(qp) & ~under(qp)
    if ref.sum() < 500 or src_mask.sum() < 500:
        return None, {"reason": "Burun çevresinde hizalama için yeterli nokta yok"}
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(mesh[ref]))
    target.estimate_normals()
    source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[src_mask]))
    transform = np.eye(4)
    reg = None
    for threshold in (0.25, 0.12, 0.06):
        reg = o3d.pipelines.registration.registration_icp(
            source, target, threshold * io, transform,
            o3d.pipelines.registration.TransformationEstimationPointToPlane())
        transform = reg.transformation
    for threshold in (0.10, 0.05, 0.03):
        reg = o3d.pipelines.registration.registration_icp(
            source, target, threshold * io, transform,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True))
        transform = reg.transformation
    source.transform(transform)
    distance = float(np.median(np.asarray(source.compute_point_cloud_distance(target)))) / io
    scale = float(np.cbrt(np.linalg.det(transform[:3, :3])))
    report = {"icp_median_io": round(distance, 4), "icp_fitness": round(float(reg.fitness), 3),
              "scale": round(scale, 3)}
    if distance > 0.035 or reg.fitness < 0.4 or not 0.75 <= scale <= 1.35:
        return None, {**report, "reason": "Alttan derinlik burun çevresine güvenle hizalanamadı"}
    return transform, report


def shape_from_below(vertices: np.ndarray, frame: NS.FaceFrame, view, image: np.ndarray):
    """Burun altındaki köşeleri alttan görünümün derinliğine oturt. Döner: (köşeler, rapor)."""
    if view is None or image is None:
        return vertices, {"applied": False, "reason": "Alttan fotoğraf yok"}
    io = frame.interocular
    grid = view.world_points.astype(np.float64)
    h, w = grid.shape[:2]
    valid = np.isfinite(grid).all(axis=2) & ~np.all(image >= 250, axis=2)
    points = grid[valid]
    transform, report = _align(points, vertices.astype(np.float64), frame)
    if transform is None:
        return vertices, {"applied": False, **report}
    inverse = np.linalg.inv(transform)
    w2c = view.world_to_camera.astype(np.float64)
    k = view.camera_k.astype(np.float64)
    center = transform[:3, :3] @ (-w2c[:3, :3].T @ w2c[:3, 3]) + transform[:3, 3]

    q = frame.to_face(vertices.astype(np.float64)) / io
    tip = frame.tip / io
    lateral = np.abs(q[:, 0] - tip[0])
    zone = ((lateral < 0.40) & (q[:, 1] > tip[1] - 0.16) & (q[:, 1] < tip[1] + 0.17) & (q[:, 2] > tip[2] - 0.55))
    ids = np.flatnonzero(zone)
    if len(ids) < 30:
        return vertices, {"applied": False, **report, "reason": "Burun altında yeterli yüzey yok"}
    ext = vertices[ids].astype(np.float64) @ inverse[:3, :3].T + inverse[:3, 3]
    cam = ext @ w2c[:3, :3].T + w2c[:3, 3]
    px = cam @ k.T
    px = px[:, :2] / px[:, 2:3]
    x0, y0 = np.floor(px[:, 0]).astype(int), np.floor(px[:, 1]).astype(int)
    inside = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1) & (cam[:, 2] > 0)
    x0, y0 = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
    fx, fy = px[:, 0] - x0, px[:, 1] - y0
    corners = [(y0, x0, (1 - fx) * (1 - fy)), (y0, x0 + 1, fx * (1 - fy)),
               (y0 + 1, x0, (1 - fx) * fy), (y0 + 1, x0 + 1, fx * fy)]
    total = np.zeros((len(ids), 3))
    weight_sum = np.zeros(len(ids))
    for yy, xx, ww in corners:
        ok = valid[yy, xx]
        total[ok] += ww[ok, None] * grid[yy[ok], xx[ok]]
        weight_sum[ok] += ww[ok]
    inside &= weight_sum > 0.75
    target = total / np.maximum(weight_sum, 1e-9)[:, None]
    target = target @ transform[:3, :3].T + transform[:3, 3]
    # Işın boyunca derinlik farkı: yalnız alttan görülen yüzeye yakın köşeler oturur, arkadakiler oynamaz.
    ray = vertices[ids].astype(np.float64) - center
    distance = np.linalg.norm(ray, axis=1)
    ray /= distance[:, None]
    target_distance = np.einsum("ij,ij->i", target - center, ray)
    gap = (target_distance - distance) / io
    near = 1.0 - _smoothstep((np.abs(gap) - 0.07) / 0.08)
    fade = (_smoothstep((q[ids, 1] - (tip[1] - 0.16)) / 0.08) * (1.0 - _smoothstep((q[ids, 1] - (tip[1] + 0.12)) / 0.05))
            * (1.0 - _smoothstep((lateral[ids] - 0.30) / 0.10)))
    weight = np.where(inside, near * fade, 0.0)
    moved = vertices.astype(np.float64).copy()
    moved[ids] += (weight * gap * io)[:, None] * ray
    changed = weight * np.abs(gap) > 1e-4
    return moved.astype(vertices.dtype), {
        "applied": bool(changed.any()), **report, "moved_vertices": int(changed.sum()),
        "max_move_io": round(float((weight * np.abs(gap)).max()), 4),
    }
