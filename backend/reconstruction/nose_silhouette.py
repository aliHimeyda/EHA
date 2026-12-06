"""Ön görünümden burun orta hattını ve yüz koordinatlarını çıkarır."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.contracts import ViewObservation

TIP, EYE_R, EYE_L, MOUTH_R, MOUTH_L = 0, 1, 2, 3, 4


@dataclass(frozen=True)
class NoseSilhouetteConfig:
    midline_halfwidth_frac: float = 0.05
    step_frac: float = 0.01


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    k = max(int(round(sigma * 3)), 1)
    g = np.exp(-0.5 * (np.arange(-k, k + 1) / max(sigma, 1e-6)) ** 2)
    g /= g.sum()
    return np.convolve(np.pad(x, k, mode="edge"), g, "valid")


def _landmark_world(view: ViewObservation, i: int, half: int = 2) -> np.ndarray | None:
    if not view.landmark_valid[i] or not np.isfinite(view.landmarks_px[i]).all():
        return None
    x, y = (int(round(v)) for v in view.landmarks_px[i])
    h, w = view.world_points.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return None
    patch = view.world_points[max(y - half, 0):y + half + 1, max(x - half, 0):x + half + 1].reshape(-1, 3)
    patch = patch[np.isfinite(patch).all(1)]
    return np.median(patch, axis=0).astype(np.float64) if len(patch) else None


@dataclass
class FaceFrame:
    origin: np.ndarray   # göz köşeleri ortası (dünya)
    rot: np.ndarray      # satırlar: yan, aşağı, ileri (dünya → yüz)
    interocular: float
    tip: np.ndarray      # burun ucu, yüz çerçevesinde
    mouth_down: float    # ağız köşeleri ortasının "aşağı" koordinatı

    def to_face(self, points: np.ndarray) -> np.ndarray:
        return (points - self.origin) @ self.rot.T

    def to_world(self, q: np.ndarray) -> np.ndarray:
        return q @ self.rot + self.origin


def face_frame(front: ViewObservation) -> FaceFrame | None:
    if not front.landmark_valid[[TIP, EYE_R, EYE_L, MOUTH_R, MOUTH_L]].all():
        return None
    pts = [_landmark_world(front, i) for i in (TIP, EYE_R, EYE_L, MOUTH_R, MOUTH_L)]
    if any(p is None for p in pts):
        return None
    tip, eye_r, eye_l, mouth_r, mouth_l = pts
    lateral = eye_l - eye_r
    interocular = float(np.linalg.norm(lateral))
    if not np.isfinite(interocular) or interocular <= 1e-9:
        return None
    lateral /= interocular
    origin = (eye_r + eye_l) / 2
    down = (mouth_r + mouth_l) / 2 - origin
    down = down - lateral * (down @ lateral)
    if np.linalg.norm(down) <= 1e-9:
        return None
    down /= np.linalg.norm(down)
    forward = np.cross(lateral, down)
    # FLAME and VGGT have different forward axes. Orient toward the actual
    # front camera rather than assuming a particular world z direction.
    rotation = front.world_to_camera[:, :3].astype(np.float64)
    camera_center = -rotation.T @ front.world_to_camera[:, 3]
    if forward @ (camera_center - origin) < 0:
        forward = -forward
    rot = np.stack([lateral, down, forward])
    mouth_down = float(((mouth_r + mouth_l) / 2 - origin) @ down)
    return FaceFrame(origin, rot, interocular, (tip - origin) @ rot.T, mouth_down)


def midline(q: np.ndarray, frame: FaceFrame, cfg: NoseSilhouetteConfig):
    """Yüz çerçevesindeki noktalardan orta hat kesiti (ileri, aşağı) ve (burun kökü, uç, burun altı) indeksleri."""
    io = frame.interocular
    band = np.abs(q[:, 0] - frame.tip[0]) < cfg.midline_halfwidth_frac * io
    step = cfg.step_frac * io
    edges = np.arange(-0.6 * io, frame.mouth_down + 0.9 * io, step)
    idx = np.digitize(q[band, 1], edges) - 1
    forward = q[band, 2]
    prot = np.full(len(edges) - 1, np.nan)
    for i in range(len(prot)):
        m = idx == i
        if m.sum() >= 3:
            prot[i] = np.percentile(forward[m], 95)  # tek uçuk noktaya karşı
    ok = np.isfinite(prot)
    if ok.sum() < 30:
        return None
    first, last = np.nonzero(ok)[0][[0, -1]]
    prot = smooth(np.interp(np.arange(len(prot)), np.nonzero(ok)[0], prot[ok]), 2.0)[first:last + 1]
    rows = 0.5 * (edges[:-1] + edges[1:])[first:last + 1]
    near = lambda y: int(np.argmin(np.abs(rows - y)))  # noqa: E731
    i_tip, w = near(frame.tip[1]), max(int(0.15 * io / step), 2)
    i_tip = max(i_tip - w, 0) + int(np.argmax(prot[max(i_tip - w, 0):i_tip + w]))
    i_eye, i_mouth = near(0.0), near(frame.mouth_down)
    if not i_eye < i_tip < i_mouth:
        return None
    nasion = i_eye + int(np.argmin(prot[i_eye:i_tip]))
    sub = i_tip + int(np.argmin(prot[i_tip:i_mouth]))
    return np.stack([prot, rows], 1), (nasion, i_tip, sub)
