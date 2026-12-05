"""Profil kamerasının hizası ve fotoğraftan yüz dış hattının ölçümü."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.contracts import ViewObservation
from backend.reconstruction import nose_silhouette as NS

PROFILE_SLOTS = ("right_90", "left_90")
HEAD_CATEGORIES = (1, 2, 3)
SKIN_CATEGORIES = (2, 3)


@dataclass(frozen=True)
class SilhouetteConfig:
    work_height: int = 900
    refine_max_rot_deg: float = 20.0
    refine_max_shift_io: float = 0.6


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
    rows = np.round(uv[:, 1]).astype(int)
    ok = (rows >= lo) & (rows < hi) & np.isfinite(uv[:, 0])
    ext = np.full(hi - lo, -np.inf)
    np.maximum.at(ext, rows[ok] - lo, side * uv[ok, 0])
    return ext


def _photo_extreme(photo: _Photo, side: float, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Her satırda fotoğraf baş maskesinin burun tarafındaki en dış pikseli ve o pikselin deri olup olmadığı."""
    w = photo.head.shape[1]
    cols = np.arange(w)[None, :] * side
    band = photo.head[lo:hi]
    ext = np.where(band, cols, -np.inf).max(1)
    idx = np.where(np.isfinite(ext), (ext * side).astype(int), 0)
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

    def loss(p):
        T = transform(p)
        uv, _ = cam.project(pts @ T[:3, :3].T + T[:3, 3])
        m = _model_extreme(uv, side, lo, hi)
        ok = skin & np.isfinite(m)
        if ok.sum() < 0.3 * (hi - lo):
            return 1e9
        r = np.abs(p_ext[ok] - m[ok])
        r = np.sort(r)[: max(int(0.8 * len(r)), 1)]  # en kötü %20 satır (kulak, sakal kenarı) sayılmaz
        return float(r.mean()) / io_px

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
              "shift_io": [round(float(x), 3) for x in p[3:]]}
    if not best < before:
        return np.eye(4), {**report, "status": "no_gain"}
    return T, {**report, "status": "applied"}
