"""Display-only finishing of the V20.2 surface (no FLAME in what the user sees).

1. Light Taubin smoothing (volume preserving) outside the nose: removes the vertical
   depth-layer grooves on forehead/cheeks. The nose, nostrils and upper lip are
   protected by a soft ellipsoid around the tip, so the measured nose is unchanged.
2. Light-only skin evening: photos are taken under different light angles, which
   leaves large brighter/darker skin patches. Only the large-scale lightness (LAB L)
   of skin is pulled part-way to the skin mean. Colour (a, b), hair, brows, eyes and
   nostrils are untouched; pores, redness and other small detail stay.
Chosen by the user from a side-by-side test as variant "F" (k=0.35).
"""
from __future__ import annotations

import contextlib
import contextvars
import os

import numpy as np

TAUBIN_ITERATIONS = 50
SKIN_EVEN_STRENGTH = 0.35
SKIN_EVEN_DIFFUSION = 300
SKIN_EVEN_MAX_L = 18.0


DISPLAY_MODES = ('direct', 'flame', 'remesh', 'ict')
_display_override = contextvars.ContextVar('eha_display_override', default=None)


@contextlib.contextmanager
def display_mode_override(mode):
    """Per-request display mode (X-EHA-Display header); falls back to EHA_DISPLAY when None/unknown."""
    mode = (mode or '').strip().lower()
    token = _display_override.set(mode if mode in DISPLAY_MODES else None)
    try:
        yield
    finally:
        _display_override.reset(token)


def display_mode() -> str:
    # direct: V20.2 surface only (default). Textured clean carriers (V20.2 shape, photo texture in the
    # carrier's UVs): flame (FLAME), remesh (template-free), ict (ICT-FaceKit Light).
    # anything else (e.g. backing): old FLAME backing around the surface.
    return _display_override.get() or (os.environ.get('EHA_DISPLAY') or 'direct').strip().lower()


def _nose_protection(vertices, frame):
    io = frame.interocular
    face = frame.to_face(vertices) / io
    tip = frame.tip / io
    d = np.sqrt(((face[:, 0] - tip[0]) / 0.55) ** 2 + ((face[:, 1] - tip[1]) / 0.65) ** 2
                + ((face[:, 2] - tip[2]) / 0.6) ** 2)
    return np.clip(1.5 - d, 0.0, 1.0)          # 1 inside the nose, fades to 0 at 1.5x the ellipsoid


def smooth_outside_nose(vertices, faces, frame, iterations=TAUBIN_ITERATIONS):
    import open3d as o3d
    v = np.asarray(vertices, np.float64)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(np.asarray(faces, np.int32)))
    smooth = np.asarray(mesh.filter_smooth_taubin(number_of_iterations=iterations).vertices)
    keep = _nose_protection(v, frame)
    out = v + (smooth - v) * (1.0 - keep)[:, None]
    return out, {'taubin_iterations': iterations,
                 'mean_move_io': round(float(np.linalg.norm(out - v, axis=1).mean() / frame.interocular), 4)}


def even_skin_lightness(colors, faces, strength=SKIN_EVEN_STRENGTH, diffusion=SKIN_EVEN_DIFFUSION):
    import cv2
    from scipy.sparse import coo_matrix, diags
    rgb = np.clip(np.asarray(colors)[:, :3], 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb[None], cv2.COLOR_RGB2LAB)[0].astype(np.float64)
    lum, red = lab[:, 0], lab[:, 1]
    n = len(lab)
    f = np.asarray(faces, np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); e = np.r_[e, e[:, ::-1]]
    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); adj.data[:] = 1.0
    step = diags(1.0 / np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)) @ adj
    # Skin: reddish and not dark (excludes hair, brows, eyes, nostrils).
    skin = np.clip((red - 132) / 6, 0, 1) * np.clip((lum - 70) / 25, 0, 1)
    if skin.sum() < 100:
        return rgb, {'skin_even': 'skipped_no_skin'}
    num, den = skin * lum, skin.copy()
    for _ in range(diffusion):
        num, den = step @ num, step @ den
    low = num / np.maximum(den, 1e-6)          # large-scale skin lightness = lighting
    target = np.average(lum, weights=skin)
    corr = np.clip(strength * (target - low), -SKIN_EVEN_MAX_L, SKIN_EVEN_MAX_L) * np.clip(skin * 1.5, 0, 1)
    lab[:, 0] = np.clip(lum + corr, 0, 255)
    out = cv2.cvtColor(lab.astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]
    return out, {'skin_even_strength': strength,
                 'mean_abs_dL_skin': round(float(np.abs(corr)[skin > .5].mean()), 2) if (skin > .5).any() else 0.0}


def finish_display_surface(vertices, faces, colors, frame):
    v, geo = smooth_outside_nose(vertices, faces, frame)
    c, col = even_skin_lightness(colors, faces)
    return v, c, {**geo, **col}
