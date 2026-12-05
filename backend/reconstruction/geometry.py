"""Derinlikten ortak VGGT uzayına nokta, izdüşüm ve kamera yardımcıları (NumPy)."""

from __future__ import annotations

import numpy as np


def unproject_depth(depth: np.ndarray, camera_k: np.ndarray, world_to_camera: np.ndarray) -> np.ndarray:
    """``depth[S,H,W]`` → ``world_points[S,H,W,3]``.

    Kamera noktası: ((x-cx)/fx*d, (y-cy)/fy*d, d). Dünya noktası: R^T (P_cam - t).
    VGGT-Ω demo'sundaki ``unproject_depth_map_to_point_map`` ile aynı formül.
    """
    depth = np.asarray(depth, dtype=np.float64)
    num_views, height, width = depth.shape
    ys, xs = np.mgrid[0:height, 0:width]
    fx = camera_k[:, 0, 0][:, None, None]
    fy = camera_k[:, 1, 1][:, None, None]
    cx = camera_k[:, 0, 2][:, None, None]
    cy = camera_k[:, 1, 2][:, None, None]
    camera_points = np.stack([(xs - cx) / fx * depth, (ys - cy) / fy * depth, depth], axis=-1)
    rotation = world_to_camera[:, :3, :3].astype(np.float64)
    translation = world_to_camera[:, :3, 3].astype(np.float64)
    world = np.einsum("sji,shwj->shwi", rotation, camera_points - translation[:, None, None, :])
    return world.astype(np.float32)


def project_points(points_world: np.ndarray, camera_k: np.ndarray, world_to_camera: np.ndarray):
    """Sözleşmedeki ilk entegrasyon kontrolü: P_cam = R P + t, piksel = K P_cam / z.

    Dönüş: (pixels[N,2], z[N]). z <= 0 olan noktaların pikseli NaN.
    """
    points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    rotation = world_to_camera[:3, :3].astype(np.float64)
    translation = world_to_camera[:3, 3].astype(np.float64)
    camera_points = points @ rotation.T + translation
    z = camera_points[:, 2]
    homogeneous = camera_points @ camera_k.astype(np.float64).T
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = homogeneous[:, :2] / homogeneous[:, 2:3]
    pixels[z <= 0] = np.nan
    return pixels, z


def camera_center(world_to_camera: np.ndarray) -> np.ndarray:
    rotation = world_to_camera[:3, :3].astype(np.float64)
    translation = world_to_camera[:3, 3].astype(np.float64)
    return -rotation.T @ translation


def relative_rotation_deg(world_to_camera_a: np.ndarray, world_to_camera_b: np.ndarray) -> float:
    rotation = world_to_camera_b[:3, :3].astype(np.float64) @ world_to_camera_a[:3, :3].astype(np.float64).T
    cos_angle = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))
