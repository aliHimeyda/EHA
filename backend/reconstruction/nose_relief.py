"""V9: v3 yüzeyine profil fotoğraflarından yumuşak bir burun derinliği düzeltmesi uygular."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from backend.contracts import VggtBundle, ViewObservation
from backend.reconstruction import nose_silhouette as NS, silhouette_fit as SF
from backend.reconstruction.fusion import FusedHead

MAX_SHIFT_IO = 0.085
PROFILE_CONFIG = SF.SilhouetteConfig(refine_max_rot_deg=12.0, refine_max_shift_io=0.16)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _photo_edge(view, scale, side, lo, target, skin, io_px):
    """Segmentasyon kenarını yakın çevrede orijinal fotoğrafın renk geçişiyle ölç."""
    rgb = view.original_rgb
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    rows = np.flatnonzero(skin)
    if not len(rows):
        return target
    radius = min(14, max(3, int(0.075 * io_px)))
    offsets = np.arange(-radius, radius + 1)
    x = np.clip(np.rint(side * target[rows]).astype(int)[:, None] + offsets, 2, lab.shape[1] - 3)
    iy = (rows + lo)[:, None]
    inside = lab[iy, x - 2 * int(side)]
    outside = lab[iy, x + 2 * int(side)]
    color_gap = np.linalg.norm((inside - outside) * [0.65, 1.4, 1.4], axis=2)
    score = color_gap - 0.28 * np.abs(offsets)
    pick = np.argmax(score, axis=1)
    good = score[np.arange(len(rows)), pick] >= 5
    edge = target.copy()
    edge[rows[good]] = side * x[np.arange(len(rows)), pick][good]
    return edge


def _side_weight(x: np.ndarray) -> np.ndarray:
    return _smoothstep((x + 0.12) / 0.24)


def _bridge_shift(samples: np.ndarray, y: np.ndarray, tip_y: float) -> np.ndarray:
    first, second = np.nan_to_num(samples)
    common = np.where(first * second > 0, np.sign(first) * np.minimum(np.abs(first), np.abs(second)), 0)
    delta = NS.smooth(np.clip(common * 0.75, -0.022, 0.022), 2.0)
    return delta * _smoothstep((y - y[0]) / 0.14) * _smoothstep((tip_y - 0.10 - y) / 0.15)


def _profile_samples(
    view: ViewObservation, categories: np.ndarray, vertices: np.ndarray, frame: NS.FaceFrame,
    ridge: np.ndarray, support: tuple[float, float], *, detail: bool = False,
) -> tuple[np.ndarray, tuple, dict] | None:
    # Kamerayı burun dışındaki yüz hattıyla kalibre et. Kameranın burun hatasını emmesini engeller.
    transform, report = SF.refine_profile_camera(
        view, categories, vertices, frame, PROFILE_CONFIG, exclude_nose=True,
    )
    scale = SF._work_scale(view, PROFILE_CONFIG)
    cam = SF.Camera(view, scale, view.world_to_camera @ transform)
    photo = SF._photo(view, categories, scale)
    side = SF._side(cam, frame)
    lo, hi, io_px = SF._rows(cam, frame, photo.head.shape)
    if hi - lo < 2 or not np.isfinite(io_px) or io_px <= 1:
        return None
    target, skin = SF._photo_extreme(photo, side, lo, hi)
    if detail:
        target = _photo_edge(view, scale, side, lo, target, skin, io_px)
    model_uv = cam.project(vertices)[0]
    model = SF._model_extreme(model_uv, side, lo, hi)
    valid = skin & np.isfinite(model) & np.isfinite(target)
    gap = np.zeros(hi - lo)
    gap[valid] = target[valid] - model[valid]

    uv = cam.project(frame.to_world(ridge))[0]
    shifted = ridge.copy()
    shifted[:, 2] += 0.01 * frame.interocular
    duv = (cam.project(frame.to_world(shifted))[0] - uv) / 0.01
    rows = np.round(uv[:, 1]).astype(int) - lo
    safe_rows = np.clip(rows, 0, hi - lo - 1)
    # İleri yöndeki bir 3B kayma görüntüde hem x'i hem y'yi değiştirebilir.
    smooth_model = SF._smooth1d(np.where(np.isfinite(model), model, 0), np.isfinite(model), 2.0)
    response = side * duv[:, 0] - np.gradient(smooth_model)[safe_rows] * duv[:, 1]
    ok = (rows == safe_rows) & valid[safe_rows] & (response > 0.5 * io_px)
    ok &= np.abs(gap[safe_rows]) < 0.18 * io_px
    if ok.sum() < 12:
        return None
    samples = np.full(len(ridge), np.nan)
    samples[ok] = gap[safe_rows[ok]] / response[ok]
    y = ridge[:, 1] / frame.interocular
    band = (y >= support[0]) & (y <= support[1])
    rim = ok & ((y < support[0] + 0.07) | (y > support[1] - 0.07))
    if rim.any():
        samples -= np.median(samples[rim])
    weights = np.full(len(ridge), 0.5)
    if detail:
        model_rows = np.rint(model_uv[:, 1]).astype(int) - lo
        index = np.flatnonzero((model_rows >= 0) & (model_rows < hi - lo))
        index = index[side * model_uv[index, 0] == model[model_rows[index]]]
        lateral = (frame.to_face(vertices[index])[:, 0] - frame.tip[0]) / frame.interocular
        winner_weight = np.full(hi - lo, 0.5)
        winner_weight[model_rows[index]] = _side_weight(lateral)
        weights = winner_weight[safe_rows]
    return samples, weights, (cam, side, lo, hi, io_px, target, model, valid, safe_rows[band]), report


def _deform(
    points: np.ndarray, frame: NS.FaceFrame, y: np.ndarray, shifts: np.ndarray, ridge_depth: np.ndarray,
) -> tuple[np.ndarray, int]:
    q = frame.to_face(points.astype(np.float64)) / frame.interocular
    lateral = np.abs(q[:, 0] - frame.tip[0] / frame.interocular)
    inside = (q[:, 1] > y[0]) & (q[:, 1] < y[-1]) & (lateral < 0.44)
    rows, depth = q[inside, 1], q[inside, 2]
    lateral_weight = 1.0 - _smoothstep((lateral[inside] - 0.10) / 0.34)
    depth_weight = 1.0 - _smoothstep((np.interp(rows, y, ridge_depth) - depth - 0.08) / 0.22)
    shift = np.zeros(len(points))
    if shifts.ndim == 2:
        blend = _side_weight(q[inside, 0] - frame.tip[0] / frame.interocular)
        shift[inside] = ((1 - blend) * np.interp(rows, y, shifts[0]) + blend * np.interp(rows, y, shifts[1]))
    else:
        shift[inside] = np.interp(rows, y, shifts)
    shift[inside] = np.clip(shift[inside], -MAX_SHIFT_IO, MAX_SHIFT_IO)
    shift[inside] *= lateral_weight * depth_weight
    # x ve y sabit. İleri eksendeki türev en az 1 − 1.5 * MAX_SHIFT_IO / 0.22.
    # Dolayısıyla katmanlar yer değiştiremez ve ağın bağlantıları korunur.
    moved = points + (shift * frame.interocular)[:, None] * frame.rot[2]
    return moved.astype(points.dtype), int(np.count_nonzero(shift))


def refine_nose(
    fused: FusedHead, bundle: VggtBundle, segment_categories: Callable[[np.ndarray], np.ndarray],
    *, detail: bool = False, bridge_only: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    frame = NS.face_frame(bundle.views[0])
    vertices = fused.mesh_vertices
    if (frame is None or vertices is None or not len(vertices) or not np.isfinite(frame.rot).all()
            or not np.isfinite(frame.interocular) or frame.interocular <= 0):
        return fused.points, vertices, {"applied": False, "reason": "Burun için yüz referansı bulunamadı"}
    section = NS.midline(frame.to_face(vertices), frame, NS.NoseSilhouetteConfig(midline_halfwidth_frac=0.09))
    if section is None:
        return fused.points, vertices, {"applied": False, "reason": "v3 yüzeyinde burun orta hattı bulunamadı"}

    io = frame.interocular
    lo = -0.12
    hi = (frame.tip[1] + 0.48 * (frame.mouth_down - frame.tip[1])) / io
    if not np.isfinite(hi) or hi <= lo:
        return fused.points, vertices, {"applied": False, "reason": "Burun orta hattının yönü geçersiz"}
    curve, _ = section
    y = np.linspace(lo, hi, 65)
    depth = np.interp(y * io, curve[:, 1], curve[:, 0]) / io
    ridge = np.column_stack((np.full(len(y), frame.tip[0]), y * io, depth * io))
    observations = []
    side_weights = []
    profiles = {}
    for view in bundle.views:
        if view.slot not in SF.PROFILE_SLOTS:
            continue
        sample = _profile_samples(view, segment_categories(view.original_rgb), vertices, frame, ridge, (lo, hi),
                                  detail=detail or bridge_only)
        if sample is not None:
            observations.append(sample[0])
            side_weights.append(sample[1])
            profiles[view.slot] = (sample[2], sample[3])
    if not observations:
        return fused.points, vertices, {"applied": False, "reason": "Kullanılabilir sağ/sol profil bulunamadı"}

    samples = np.stack(observations)
    counts = np.isfinite(samples).sum(axis=0)
    delta = np.nansum(samples, axis=0) / np.maximum(counts, 1)
    # Tek profil veya iki profilin uyuşmadığı satırlar daha az etkili olsun.
    if bridge_only:
        # Ucu olduğu yerde bırak. Kemer yalnız iki yan fotoğraf aynı yönde değişiklik gösteriyorsa oynar.
        if len(observations) != 2:
            return fused.points, vertices, {"applied": False, "reason": "Kemer için iki kullanılabilir profil gerekli"}
        delta = _bridge_shift(samples, y, frame.tip[1] / io)
    elif detail and len(observations) == 2:
        # Her fotoğrafın dış hattını oluşturan yüzey noktaları aynı yanal konumda değil.
        # Ortak öne/arkaya kaymaya küçük bir sağ-sol farkı ekle. Örtüşen hatlarda fark kendiliğinden söner.
        weights = np.stack(side_weights)
        separation = weights[0] - weights[1]
        side_delta = np.nan_to_num(samples[0] - samples[1]) * separation / (separation ** 2 + 0.10)
        mean = weights.mean(axis=0)
        delta = np.stack([delta - mean * side_delta, delta + (1.0 - mean) * side_delta])
    elif len(observations) == 2:
        delta *= np.where(counts == 2, 0.90, 0.60)
        disagreement = np.nan_to_num(np.abs(samples[0] - samples[1]))
        delta *= 1.0 / (1.0 + (disagreement / 0.07) ** 2)
    else:
        delta *= 0.72 if detail else 0.60
    delta = np.clip(delta, -MAX_SHIFT_IO, MAX_SHIFT_IO)
    if delta.ndim == 2:
        delta = np.stack([NS.smooth(side_delta, 1.6) for side_delta in delta])
        delta *= np.where(counts == 2, 1.0, 0.66)
    elif not bridge_only:
        delta = NS.smooth(delta, 1.6 if detail else 2.5)
    delta *= _smoothstep((y - lo) / 0.13) * _smoothstep((hi - y) / 0.15)

    points, moved_points = _deform(fused.points, frame, y, delta, depth)
    mesh, moved_vertices = _deform(vertices, frame, y, delta, depth)
    measurements = {}
    for slot, (projection, camera_report) in profiles.items():
        cam, side, row0, row1, io_px, target, before, valid, nose_rows = projection
        after = SF._model_extreme(cam.project(mesh)[0], side, row0, row1)
        rows = np.unique(nose_rows)
        rows = rows[valid[rows] & np.isfinite(after[rows])]
        measurements[slot] = {"camera": camera_report, "rows": len(rows)}
        if len(rows):
            for key, model in (("before", before), ("after", after)):
                error = 100 * np.abs(target[rows] - model[rows]) / io_px
                measurements[slot][key] = {"mean_pct": round(float(error.mean()), 3),
                                           "p95_pct": round(float(np.percentile(error, 95)), 3)}
    return points, mesh, {"applied": moved_vertices > 0, "moved_points": moved_points,
                          "moved_vertices": moved_vertices, "min_shift_io": round(float(delta.min()), 4),
                          "max_shift_io": round(float(delta.max()), 4), "profiles": measurements}
