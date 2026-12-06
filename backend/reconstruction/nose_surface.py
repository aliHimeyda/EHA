"""Burun çevresinde çakışan derinlikleri ve kanatların yerel kabarıklığını düzeltir."""

from __future__ import annotations

import cv2
import numpy as np

from backend.reconstruction.fusion import grid_normals
from backend.reconstruction.nose_relief import _smoothstep
from backend.reconstruction.nose_silhouette import _landmark_world


def nasal_weight(q, frame):
    tip = frame.tip / frame.interocular
    lateral = 1 - _smoothstep((np.abs(q[..., 0] - tip[0]) - 0.23) / 0.25)
    above = _smoothstep((q[..., 1] - tip[1] + 0.76) / 0.25)
    below = 1 - _smoothstep((q[..., 1] - tip[1] - 0.035) / 0.145)
    forward = _smoothstep((q[..., 2] - tip[2] + 0.59) / 0.18)
    return lateral * above * below * forward


def reconcile_nose(fused, front, frame, *, preserve_base=False):
    """Aynı ön kamera pikselinde güvenilir ön derinlikle çakışan yan katmanı ayıkla."""
    io = frame.interocular
    R, t = front.world_to_camera[:3, :3], front.world_to_camera[:3, 3]
    cloud = front.world_points
    cam_depth = (cloud @ R.T + t)[..., 2]
    valid = front.face_mask & np.isfinite(cam_depth) & (cam_depth > 0)
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    q = frame.to_face(fused.points) / io
    weight = nasal_weight(q, frame)
    if preserve_base:
        weight *= 1 - _smoothstep((q[:, 1] - frame.tip[1] / io + 0.105) / 0.135)
    ids = np.flatnonzero((weight > 0.04) & (fused.view_ids != 0))
    selected = np.ones(len(q), bool)
    if len(ids):
        camera = fused.points[ids] @ R.T + t
        uv = camera @ front.camera_k.T
        xy = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)
        mask = cv2.remap(valid.astype(np.float32), xy[:, :1], xy[:, 1:], cv2.INTER_LINEAR).ravel() > 0.98
        depth = cv2.remap(cam_depth.astype(np.float32), xy[:, :1], xy[:, 1:], cv2.INTER_LINEAR).ravel()
        diff = np.abs(camera[:, 2] - depth) / io
        limit = 0.135 - 0.088 * weight[ids]
        selected[ids[mask & (diff > limit)]] = False

    # Merkezi bölgeyi bu görüntünün aynı piksel ızgarasından yeniden örnekle.
    ref_q = frame.to_face(cloud) / io
    ref_weight = nasal_weight(ref_q, frame)
    if preserve_base:
        ref_weight *= 1 - _smoothstep((ref_q[..., 1] - frame.tip[1] / io + 0.105) / 0.135)
    reference = ref_weight > 0.54
    pixel = reference & valid
    if pixel.sum() < 250:
        return fused.points, fused.colors, fused.normals, fused.view_ids, {"applied": False}
    pcd_normals = grid_normals(cloud.astype(np.float64), -R.T @ t)
    pixel &= np.isfinite(pcd_normals).all(axis=-1)
    if pixel.sum() < 250:
        return fused.points, fused.colors, fused.normals, fused.view_ids, {"applied": False}
    removed = int((~selected).sum())
    selected &= ~((fused.view_ids == 0) & (weight > 0.57))
    rgb = cv2.warpPerspective(front.original_rgb, front.original_to_model_px,
                              (cloud.shape[1], cloud.shape[0]), flags=cv2.INTER_LINEAR)
    return (np.vstack([fused.points[selected], cloud[pixel]]),
            np.vstack([fused.colors[selected], rgb[pixel]]),
            np.vstack([fused.normals[selected], pcd_normals[pixel].astype(np.float32)]),
            np.concatenate([fused.view_ids[selected], np.zeros(int(pixel.sum()), np.uint8)]),
            {"applied": True, "off_layer_points_removed": removed, "front_samples": int(pixel.sum())})


def shape_alae(vertices, front, frame):
    """Fotoğraftan bulunan iki burun kanadının mevcut kabarıklığını ayrı ayrı korur."""
    io = frame.interocular
    q = frame.to_face(vertices) / io
    tip = frame.tip / io
    ref = frame.to_face(front.world_points[front.face_mask]) / io
    shape = np.zeros(len(q))
    details = {}
    for i in (5, 6):
        point = _landmark_world(front, i) if front.landmark_valid[i] else None
        if point is None:
            continue
        wing = frame.to_face(point[None])[0] / io
        side = float(np.sign(wing[0] - tip[0]))
        extent = abs(wing[0] - tip[0])
        if not 0.11 < extent < 0.34 or abs(wing[1] - tip[1]) > 0.20:
            continue
        center_x, center_y = wing[0] - side * 0.048, wing[1] + 0.025
        strip = np.abs(ref[:, 1] - center_y) < 0.055
        inside = strip & (np.abs(ref[:, 0] - center_x) < 0.033)
        edge = strip & (np.abs(ref[:, 0] - wing[0] - side * 0.067) < 0.030)
        if min(inside.sum(), edge.sum()) < 12:
            continue
        relief = np.median(ref[inside, 2]) - np.median(ref[edge, 2])
        if not 0.018 < relief < 0.25:
            continue
        amount = float(np.clip(0.20 * relief, 0.0, 0.022))
        rad = ((q[:, 0] - center_x) / 0.103) ** 2 + ((q[:, 1] - center_y) / 0.111) ** 2
        support = _smoothstep((q[:, 2] - wing[2] + 0.14) / 0.14)
        shift = amount * (1 - _smoothstep(rad)) * support
        shape = np.maximum(shape, shift)
        details["right" if side < 0 else "left"] = {"reference_relief_io": round(float(relief), 4),
                                                   "max_shift_io": round(float(shift.max()), 4)}
    return (vertices + (io * shape)[:, None] * frame.rot[2]).astype(vertices.dtype), details
