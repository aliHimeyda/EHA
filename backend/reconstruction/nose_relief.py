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


def _dorsum_shift(samples: np.ndarray, y: np.ndarray, tip_y: float) -> np.ndarray:
    root, lower = 0.025, tip_y - 0.045
    if lower - root < 0.28:
        return np.zeros_like(y)
    residuals = []
    for curve in samples:
        root_zone = curve[np.isfinite(curve) & (np.abs(y - root) < 0.075)]
        lower_zone = curve[np.isfinite(curve) & (np.abs(y - lower) < 0.065)]
        if len(root_zone) < 3 or len(lower_zone) < 3:
            return _bridge_shift(samples, y, tip_y)
        anchor = np.interp(y, [root, lower], [np.median(root_zone), np.median(lower_zone)])
        residuals.append(np.nan_to_num(curve - anchor))
    a, b = residuals
    common = np.sign(a) * np.sqrt(np.abs(a * b)) * (a * b > 0)
    delta = NS.smooth(np.clip(common * 0.95, -0.040, 0.040), 1.7)
    return delta * _smoothstep((y - root) / 0.15) * _smoothstep((tip_y - 0.085 - y) / 0.115)


PROFILE_FIT_MAX_IO = 0.11
PROFILE_FIT_TOP_IO = -0.42   # kaşların arası: burun kökünün (göz arası) üstünden başla
PROFILE_FIT_ROOT_IO = 0.10   # bunun üstü burun kökü (göz arası): taşma oyularak düzeltilir


def _profile_fit_shift(samples: np.ndarray, y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """v16: iki profilin ortak öne/arkaya farkı; kökten burun altına kadar her iki yönde."""
    first, second = samples
    both = np.isfinite(first) & np.isfinite(second)
    # İki profil de geri çek diyorsa azını uygula: burun ucundan fazla hacim almak, az almaktan daha kötü görünür.
    pair = np.where(both & (first < 0) & (second < 0), np.maximum(np.nan_to_num(first), np.nan_to_num(second)),
                    (np.nan_to_num(first) + np.nan_to_num(second)) / 2)
    mean = np.where(both, pair,
                    0.6 * np.nan_to_num(np.where(np.isfinite(first), first, second)))
    # Ters yön gösteren satırlarda iki fotoğraf çelişiyor; o satırlar oynamasın.
    agree = np.where(both & (first * second < 0), 0.0, 1.0)
    disagreement = np.where(both, np.abs(np.nan_to_num(first - second)), 0.0)
    delta = mean * agree / (1.0 + (disagreement / 0.08) ** 2)
    delta = NS.smooth(np.clip(delta, -PROFILE_FIT_MAX_IO, PROFILE_FIT_MAX_IO), 1.3)
    return delta * _smoothstep((y - lo) / 0.07) * _smoothstep((hi - y) / 0.10)


def _profile_samples(
    view: ViewObservation, categories: np.ndarray, vertices: np.ndarray, frame: NS.FaceFrame,
    ridge: np.ndarray, support: tuple[float, float], *, detail: bool = False, cached=None,
) -> tuple[np.ndarray, tuple, dict] | None:
    # Kamerayı burun dışındaki yüz hattıyla kalibre et. Kameranın burun hatasını emmesini engeller.
    if cached is None:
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
    else:
        projection, report = cached
        cam, side, lo, hi, io_px, target, _, valid, _ = projection
    model_uv = cam.project(vertices)[0]
    model = SF._model_extreme(model_uv, side, lo, hi)
    if cached is None:valid = skin & np.isfinite(model) & np.isfinite(target)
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
    *, max_shift: float = MAX_SHIFT_IO, lateral_band: tuple[float, float] = (0.10, 0.34),
    tip_core: tuple[float, float] | None = None,
) -> tuple[np.ndarray, int]:
    q = frame.to_face(points.astype(np.float64)) / frame.interocular
    lateral = np.abs(q[:, 0] - frame.tip[0] / frame.interocular)
    reach = sum(lateral_band) + (max(tip_core[1] - lateral_band[0], 0.0) if tip_core is not None else 0.0)
    inside = (q[:, 1] > y[0]) & (q[:, 1] < y[-1]) & (lateral < reach)
    rows, depth = q[inside, 1], q[inside, 2]
    core = np.full(int(inside.sum()), lateral_band[0])
    if tip_core is not None:
        # Uç bölgesinde dar bir orta şerit yerine bütün uç kayar; yoksa uçta sırt oluşur ve burun sivrileşir.
        tip_y, tip_width = tip_core
        core = core + (tip_width - lateral_band[0]) * _smoothstep((rows - (tip_y - 0.32)) / 0.16)
    lateral_weight = 1.0 - _smoothstep((lateral[inside] - core) / lateral_band[1])
    depth_weight = 1.0 - _smoothstep((np.interp(rows, y, ridge_depth) - depth - 0.08) / 0.22)
    shift = np.zeros(len(points))
    if shifts.ndim == 2:
        blend = _side_weight(q[inside, 0] - frame.tip[0] / frame.interocular)
        shift[inside] = ((1 - blend) * np.interp(rows, y, shifts[0]) + blend * np.interp(rows, y, shifts[1]))
    else:
        shift[inside] = np.interp(rows, y, shifts)
    shift[inside] = np.clip(shift[inside], -max_shift, max_shift)
    shift[inside] *= lateral_weight * depth_weight
    # x ve y sabit. İleri eksendeki türev en az 1 − 1.5 * MAX_SHIFT_IO / 0.22.
    # Dolayısıyla katmanlar yer değiştiremez ve ağın bağlantıları korunur.
    moved = points + (shift * frame.interocular)[:, None] * frame.rot[2]
    return moved.astype(points.dtype), int(np.count_nonzero(shift))


def _mesh_edges(faces: np.ndarray) -> np.ndarray:
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.concatenate([edges, edges[:, ::-1]])


def _carve_overshoot(mesh: np.ndarray, faces: np.ndarray, frame: NS.FaceFrame, profiles: dict,
                     y_range: tuple[float, float], root_until: float, lateral_max: float = 0.45,
                     limit: float = 0.13) -> tuple[np.ndarray, dict]:
    """Profil fotoğrafının dış hattından taşan burun bölgesi köşelerini ileri eksen boyunca geri iter.

    Yalnız taşan köşeler ve çevresindeki yumuşak geçiş oynar; hattın içinde kalan yüzey olduğu yerde kalır.
    """
    io = frame.interocular
    q = frame.to_face(mesh.astype(np.float64)) / io
    lateral = np.abs(q[:, 0] - frame.tip[0] / io)
    zone = (q[:, 1] > y_range[0]) & (q[:, 1] < y_range[1]) & (lateral < lateral_max)
    idx = np.flatnonzero(zone)
    need = np.zeros(len(mesh))
    if not len(idx):
        return mesh, {"carved_vertices": 0, "max_carve_io": 0.0}
    ahead = mesh[idx].astype(np.float64) + 0.01 * io * frame.rot[2]
    # İki profil de taşma görüyorsa azı kadar oy. Tek kameranın hizalama kayması kökü fazla derinleştirmesin.
    agreed = np.full(len(idx), np.inf)
    for projection, _ in profiles.values():
        cam, side, row0, row1, io_px, target, _, valid, _ = projection
        uv = cam.project(mesh[idx].astype(np.float64))[0]
        du = side * (cam.project(ahead)[0][:, 0] - uv[:, 0]) / 0.01
        rows = np.round(uv[:, 1]).astype(int) - row0
        ok = (rows >= 0) & (rows < row1 - row0) & (du > 0.3 * io_px)
        ok[ok] &= valid[rows[ok]]
        over = np.zeros(len(idx))
        over[ok] = side * uv[ok, 0] - target[rows[ok]]
        agreed = np.minimum(agreed, np.where(ok, np.clip(over / np.maximum(du, 1e-6), 0, limit), 0.0))
    need[idx] = np.where(np.isfinite(agreed), agreed, 0.0)
    # Geri itmeyi komşulara yay: önce genişlet, sonra yumuşat. Böylece yüzeyde basamak oluşmaz.
    edges = _mesh_edges(faces)
    field = need.copy()
    # Kökte (göz arası) taşmayı yan noktalar yapar; orada geniş yay. Uçta yalnız taşan köşeler oynasın,
    # yoksa burun ucu bütünüyle geri çekilir ve kısalır.
    root = q[:, 1] < root_until
    for _ in range(3):
        grown = field.copy()
        np.maximum.at(grown, edges[:, 0], field[edges[:, 1]])
        field = np.where(root, grown, field)
    degree = np.bincount(edges[:, 0], minlength=len(mesh)).astype(float) + 1
    for _ in range(6):
        total = field.copy()
        np.add.at(total, edges[:, 0], field[edges[:, 1]])
        field = total / degree
    field = np.maximum(field, need)
    fade = _smoothstep((q[:, 1] - y_range[0]) / 0.06) * _smoothstep((y_range[1] - q[:, 1]) / 0.06)
    fade *= 1.0 - _smoothstep((lateral - lateral_max + 0.12) / 0.12)
    field = np.clip(field * fade, 0, limit)
    moved = mesh - (field * io)[:, None] * frame.rot[2]
    return moved.astype(mesh.dtype), {"carved_vertices": int((field > 1e-4).sum()),
                                      "max_carve_io": round(float(field.max()), 4)}


def smooth_nose(mesh: np.ndarray, faces: np.ndarray, frame: NS.FaceFrame, iterations: int = 12) -> np.ndarray:
    """Burun bölgesindeki katlanma ve buruşuklukları Taubin yumuşatmasıyla düzelt (hacmi küçültmez).

    Bölge dışı köşeler hiç oynamaz; sınırda etki yumuşakça söner.
    """
    io = frame.interocular
    q = frame.to_face(mesh.astype(np.float64)) / io
    tip = frame.tip / io
    lateral = np.abs(q[:, 0] - tip[0])
    weight = (_smoothstep((q[:, 1] - (tip[1] - 0.55)) / 0.10) * (1.0 - _smoothstep((q[:, 1] - (tip[1] + 0.20)) / 0.08))
              * (1.0 - _smoothstep((lateral - 0.30) / 0.10)) * _smoothstep((q[:, 2] - (tip[2] - 0.55)) / 0.10))
    active = weight > 1e-4
    if not active.any():
        return mesh
    edges = _mesh_edges(faces)
    edges = edges[active[edges[:, 0]]]
    degree = np.bincount(edges[:, 0], minlength=len(mesh)).astype(float)
    has = degree > 0
    points = mesh.astype(np.float64).copy()
    for step in [0.50, -0.53] * iterations:
        mean = np.zeros_like(points)
        np.add.at(mean, edges[:, 0], points[edges[:, 1]])
        move = np.zeros_like(points)
        move[has] = mean[has] / degree[has, None] - points[has]
        points += (step * weight)[:, None] * move
    return points.astype(mesh.dtype)


def flatten_underside(mesh: np.ndarray, faces: np.ndarray, frame: NS.FaceFrame, iterations: int = 60) -> np.ndarray:
    """Burun ucunun altındaki katlanmış yüzeyi düzleştir (Laplace). Delikler sonra ayrıca oyulur.

    Yalnız uç seviyesinin 0.20 göz arası mesafe üstünden üst dudağa kadar, orta hattın 0.38 yakınındaki köşeler oynar.
    """
    io = frame.interocular
    q = frame.to_face(mesh.astype(np.float64)) / io
    tip = frame.tip / io
    lateral = np.abs(q[:, 0] - tip[0])
    weight = (_smoothstep((q[:, 1] - (tip[1] - 0.20)) / 0.08) * (1.0 - _smoothstep((q[:, 1] - (tip[1] + 0.20)) / 0.06))
              * (1.0 - _smoothstep((lateral - 0.30) / 0.08)) * _smoothstep((q[:, 2] - (tip[2] - 0.50)) / 0.08))
    edges = _mesh_edges(faces)
    edges = edges[weight[edges[:, 0]] > 1e-4]
    degree = np.bincount(edges[:, 0], minlength=len(mesh)).astype(float)
    has = degree > 0
    points = mesh.astype(np.float64).copy()
    for _ in range(iterations):
        mean = np.zeros_like(points)
        np.add.at(mean, edges[:, 0], points[edges[:, 1]])
        move = np.zeros_like(points)
        move[has] = mean[has] / degree[has, None] - points[has]
        points += (0.6 * weight)[:, None] * move
    return points.astype(mesh.dtype)


def _underside_edge(mask: np.ndarray, start_row: int, cols: np.ndarray, stop_row: int) -> np.ndarray:
    """Her sütunda burun ucunun satırından aşağı inip burnun alt kenarını (ilk boş piksel) bul.

    Burun ucu satırında dolu olmayan ya da pencere boyunca dolu kalan (yüze bitişik) sütunlar tanımsızdır.
    """
    edge = np.full(len(cols), np.nan)
    for i, col in enumerate(cols):
        line = mask[start_row:stop_row, col]
        if not line.any() or not line[0]:
            continue
        empty = np.flatnonzero(~line)
        if not len(empty):
            continue
        edge[i] = start_row + empty[0]
    return edge


def _fit_underside(mesh: np.ndarray, faces: np.ndarray, frame: NS.FaceFrame, profiles: dict,
                   heads: dict, limit: float = 0.07, down_all: bool = False,
                   down_front: float | None = None) -> tuple[np.ndarray, dict]:
    """Profil fotoğraflarında burun ucu ile üst dudak arasındaki alt kenarı ölç; burun altını yukarı/aşağı oturt.

    Yalnız burun altına yakın köşeler (kenara 0.16 göz arası mesafeden yakın) oynar; dudak ve sırt yerinde kalır.
    """
    io = frame.interocular
    q = frame.to_face(mesh.astype(np.float64)) / io
    tip = frame.tip / io
    lateral = np.abs(q[:, 0] - tip[0])
    zone = ((q[:, 1] > tip[1] - 0.25) & (q[:, 1] < tip[1] + 0.30) & (lateral < 0.36)
            & (q[:, 2] > tip[2] - 0.55))
    idx = np.flatnonzero(zone)
    if not len(idx):
        return mesh, {"applied": False}
    shifts, weights, report = np.zeros(len(idx)), np.zeros(len(idx)), {}
    down = 0.01 * io * frame.rot[1]
    for slot, (projection, _) in profiles.items():
        cam, side, row0, row1, io_px, target, _, valid, _ = projection
        head = heads[slot]
        h, w = head.shape
        tip_uv = cam.project(frame.to_world(frame.tip[None]))[0][0]
        base_uv = cam.project(frame.to_world((frame.tip + np.array([0, 0.0, -0.45 * io]))[None]))[0][0]
        lip_row = int(cam.project(frame.to_world(np.array([[frame.tip[0], frame.mouth_down, frame.tip[2]]])))[0][0, 1])
        start, stop = int(round(tip_uv[1])), min(h, max(lip_row, int(round(tip_uv[1])) + 2))
        lo_col, hi_col = sorted((int(round(base_uv[0])), int(round(tip_uv[0]))))
        cols = np.arange(max(lo_col, 0), min(hi_col, w - 1))
        if len(cols) < 6 or stop - start < 4:
            continue
        # Model maskesi: burun çevresindeki üçgenleri fotoğraf kamerasından boya.
        uv_all, z_all = cam.project(mesh.astype(np.float64))
        tri = uv_all[faces]
        near = np.all(z_all[faces] > 0, axis=1)
        near &= (tri[:, :, 0].max(1) >= cols[0] - 2) & (tri[:, :, 0].min(1) <= cols[-1] + 2)
        near &= (tri[:, :, 1].max(1) >= start - 2) & (tri[:, :, 1].min(1) <= stop + 2)
        model = np.zeros((h, w), np.uint8)
        polys = np.round(tri[near]).astype(np.int32)
        if len(polys):
            cv2.fillPoly(model, list(polys), 1)
        photo_edge = _underside_edge(head, start, cols, stop)
        model_edge = _underside_edge(model.astype(bool), start, cols, stop)
        ok = np.isfinite(photo_edge) & np.isfinite(model_edge)
        if ok.sum() < 6:
            report[slot] = {"columns": int(ok.sum())}
            continue
        gap_px = np.where(ok, photo_edge - model_edge, np.nan)
        report[slot] = {"columns": int(ok.sum()), "mean_gap_pct": round(float(np.nanmean(np.abs(gap_px)) / io_px * 100), 3)}
        uv = uv_all[idx]
        dv = (cam.project(mesh[idx].astype(np.float64) + down)[0][:, 1] - uv[:, 1]) / 0.01
        col = np.round(uv[:, 0]).astype(int) - cols[0]
        inside = (col >= 0) & (col < len(cols))
        col = np.clip(col, 0, len(cols) - 1)
        smooth_gap = SF._smooth1d(np.nan_to_num(gap_px), ok, 2.0)
        has = inside & ok[col] & (dv > 0.3 * io_px)
        edge_row = np.where(ok, model_edge, np.nan)[col]
        # Kenara yakınlık: alt kenarın 0.16 io üstüne kadar tam, üstünde sönümlenir; kenarın altı (dudak) oynamaz.
        above = (edge_row - uv[:, 1]) / io_px
        closeness = (1.0 - _smoothstep((above - 0.10) / 0.10)) * _smoothstep((above + 0.03) / 0.03)
        value = np.clip(smooth_gap[col] / np.maximum(dv, 1e-6), -limit, limit)
        weight = np.where(has, closeness, 0.0)
        shifts += weight * value
        weights += weight
    moved_ids = weights > 1e-6
    if not moved_ids.any():
        return mesh, {"applied": False, "profiles": report}
    shift = np.zeros(len(mesh))
    amount = np.zeros(len(idx))
    amount[moved_ids] = shifts[moved_ids] / weights[moved_ids] * np.minimum(weights[moved_ids], 1.0)
    shift[idx] = amount
    # Komşularla yumuşat; köşe başına sıçrama olmasın.
    edges = _mesh_edges(faces)
    degree = np.bincount(edges[:, 0], minlength=len(mesh)).astype(float) + 1
    for _ in range(4):
        total = shift.copy()
        np.add.at(total, edges[:, 0], shift[edges[:, 1]])
        shift = total / degree
    # Aşağı indirme yalnız orta hatta (columella): yandan bakınca kanat kenarının altında görünür kalsın.
    # Yukarı kaldırma bütün burun altına uygulanır.
    # v17.3 (down_all): taban önce düzlendiği için aşağı indirme de bütün burun altına; ucun alt kavisi fotoğraftaki
    # gibi aşağı dönsün.
    middle = 1.0 - _smoothstep((lateral - 0.045) / 0.07)
    whole = 1.0 - _smoothstep((lateral - 0.26) / 0.10)
    down_weight = whole if down_all else middle
    if down_front is not None:
        # v17.4: aşağı indirme yalnız ucun alt kavisinde; kanat arkasındaki taban sarkmasın.
        down_weight = np.maximum(middle, whole * _smoothstep((q[:, 2] - tip[2] + down_front) / 0.06))
    shift *= np.where(shift > 0, down_weight, whole)
    moved = mesh + (shift * io)[:, None] * frame.rot[1]
    return moved.astype(mesh.dtype), {"applied": True, "moved_vertices": int((np.abs(shift) > 1e-4).sum()),
                                      "min_io": round(float(shift.min()), 4), "max_io": round(float(shift.max()), 4),
                                      "profiles": report}


def _fit_tip_round(mesh: np.ndarray, faces: np.ndarray, frame: NS.FaceFrame, profiles: dict, heads: dict,
                   *, radius: float = 0.16, limit: float = 0.05) -> tuple[np.ndarray, dict]:
    """v17.4: burun ucunun önden alta dönen kavisini iki profil fotoğrafına ışınsal olarak oturt.

    Satır (ileri) ve sütun (alt kenar) ölçümleri ucun alt-ön köşesini görmez. Ucun arkasındaki bir merkezden
    ileriden aşağıya açılar boyunca fotoğraf ve model sınırı ölçülür. İki profil aynı yönü gösteriyorsa küçük olan
    kadar, ışın yönünde, yalnız uç yüzeyi oynar. Uç sivriltilmez: fark açılar boyunca yumuşatılır.
    """
    io = frame.interocular
    q = frame.to_face(mesh.astype(np.float64)) / io
    tip = frame.tip / io
    forward, down = frame.rot[2], frame.rot[1]
    # frame.tip landmark'tan gelir ve mesh yüzeyinin dışında kalabilir; merkez mesh'in gerçek ucunun arkasında.
    window = (np.abs(q[:, 0] - tip[0]) < 0.10) & (np.abs(q[:, 1] - tip[1]) < 0.35)
    if not window.any():
        return mesh, {"applied": False, "reason": "Uç bölgesinde mesh yok"}
    tip_face = q[np.flatnonzero(window)[np.argmax(q[window, 2])]]
    center = frame.to_world(((tip_face + np.array([0.0, 0.02, -radius])) * io)[None])[0]
    angles = np.deg2rad(np.arange(-20, 111, 5))
    directions = np.cos(angles)[:, None] * forward + np.sin(angles)[:, None] * down
    gaps, skipped = [], {}
    for slot, (projection, _) in profiles.items():
        cam, side, row0, row1, io_px, target, _, valid, _ = projection
        head = heads[slot]
        h, w = head.shape
        c2 = cam.project(center[None])[0][0]
        ends = cam.project(center[None] + 0.01 * io * directions)[0]
        step = (ends - c2) / 0.01
        unit = step / np.maximum(np.linalg.norm(step, axis=1), 1e-9)[:, None]
        px_per_io = np.linalg.norm(step, axis=1)
        uv_all, z_all = cam.project(mesh.astype(np.float64))
        reach = int(0.6 * io_px)
        box = (c2[0] - reach, c2[0] + reach, c2[1] - reach, c2[1] + reach)
        tri = uv_all[faces]
        near = np.all(z_all[faces] > 0, axis=1)
        near &= (tri[:, :, 0].max(1) >= box[0]) & (tri[:, :, 0].min(1) <= box[1])
        near &= (tri[:, :, 1].max(1) >= box[2]) & (tri[:, :, 1].min(1) <= box[3])
        model = np.zeros((h, w), np.uint8)
        # Tek fillPoly çağrısı üst üste binen üçgenleri tek-çift kuralıyla siler; her üçgen ayrı doldurulur.
        for polygon in np.round(tri[near]).astype(np.int32):
            cv2.fillConvexPoly(model, polygon, 1)
        distances = np.arange(0, reach, 0.5)
        gap = np.full(len(angles), np.nan)
        for i in range(len(angles)):
            points = np.round(c2 + distances[:, None] * unit[i]).astype(int)
            inside = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
            if not inside[0]:
                skipped[slot + ":out"] = skipped.get(slot + ":out", 0) + 1
                continue
            points = points[inside]
            photo_line = head[points[:, 1], points[:, 0]].astype(bool)
            model_line = model[points[:, 1], points[:, 0]].astype(bool)
            if not (photo_line[0] and model_line[0]):
                key = f"{slot}:start{int(photo_line[0])}{int(model_line[0])}"
                skipped[key] = skipped.get(key, 0) + 1
                continue
            photo_out, model_out = np.flatnonzero(~photo_line), np.flatnonzero(~model_line)
            if not len(photo_out) or not len(model_out):
                continue
            gap[i] = (distances[photo_out[0]] - distances[model_out[0]]) / px_per_io[i]
        gaps.append(gap)
    if len(gaps) != 2:
        return mesh, {"applied": False, "reason": "İki profil gerekli"}
    a, b = gaps
    agree = np.isfinite(a) & np.isfinite(b) & (np.sign(a) == np.sign(b))
    combined = np.where(agree, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)
    combined = SF._smooth1d(np.clip(combined, -limit, limit), np.ones(len(angles), bool), 1.5)
    # Uç yüzeyindeki köşeler: merkezden ışın açısı ve yarıçapı.
    rel = (mesh.astype(np.float64) - center) / io
    f, d = rel @ forward, rel @ down
    lateral = np.abs(q[:, 0] - tip[0])
    theta = np.arctan2(d, f)
    r = np.hypot(f, d)
    shift = np.interp(theta, angles, combined, left=0.0, right=0.0)
    weight = (1.0 - _smoothstep((lateral - 0.16) / 0.14)) * _smoothstep((r - 0.5 * radius) / (0.3 * radius))
    weight *= 1.0 - _smoothstep((r - 1.9 * radius) / (0.4 * radius))
    weight *= _smoothstep((theta - angles[0]) / 0.15) * _smoothstep((angles[-1] - theta) / 0.15)
    shift = shift * weight
    edges = _mesh_edges(faces)
    degree = np.bincount(edges[:, 0], minlength=len(mesh)).astype(float) + 1
    for _ in range(3):
        total = shift.copy()
        np.add.at(total, edges[:, 0], shift[edges[:, 1]])
        shift = total / degree
    radial = np.cos(theta)[:, None] * forward + np.sin(theta)[:, None] * down
    moved = mesh + (shift * io)[:, None] * radial
    return moved.astype(mesh.dtype), {
        "applied": True, "moved_vertices": int((np.abs(shift) > 1e-4).sum()), "skipped": skipped,
        "gap_by_angle_pct": {int(np.rad2deg(t)): round(float(g) * 100, 2) for t, g in zip(angles[::3], combined[::3])},
        "right_pct": [None if not np.isfinite(x) else round(float(x) * 100, 1) for x in a[::3]],
        "left_pct": [None if not np.isfinite(x) else round(float(x) * 100, 1) for x in b[::3]]}


def _measure(profiles: dict, mesh: np.ndarray) -> dict:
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
    return measurements


def _profile_acceptance(profiles, before, after):
    """Compare identical rows in fixed cameras; a missing contour is a failure."""
    measurements = {}
    accepted = bool(profiles) and np.isfinite(after).all()
    for slot, (projection, _) in (profiles or {}).items():
        cam, side, row0, row1, io_px, target, _, valid, nose_rows = projection
        original = SF._model_extreme(cam.project(before)[0], side, row0, row1)
        candidate = SF._model_extreme(cam.project(after)[0], side, row0, row1)
        rows = np.unique(nose_rows)
        rows = rows[valid[rows] & np.isfinite(target[rows]) & np.isfinite(original[rows])]
        usable = len(rows) >= 12 and np.isfinite(candidate[rows]).all() and io_px > 0
        entry = {'rows': int(len(rows)), 'accepted': False}
        if usable:
            baseline = np.abs(target[rows] - original[rows]) / io_px
            trial = np.abs(target[rows] - candidate[rows]) / io_px
            entry.update(before_mean_io=float(baseline.mean()), after_mean_io=float(trial.mean()),
                         before_p95_io=float(np.percentile(baseline, 95)),
                         after_p95_io=float(np.percentile(trial, 95)))
            entry['accepted'] = bool(entry['after_mean_io'] <= entry['before_mean_io'] + 1e-8
                                     and entry['after_p95_io'] <= entry['before_p95_io'] + 1e-8)
        accepted = accepted and entry['accepted']
        measurements[slot] = entry
    return bool(accepted and len(measurements) == 2), measurements


def _refine_profile_fit(
    fused: FusedHead, bundle: VggtBundle, segment_categories: Callable[[np.ndarray], np.ndarray], passes: int = 3,
    base_shaped: bool = False, flatten: bool = True, tip_round: bool = False,
    preserve_observed: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """v16: burun kökünden burun altına kadar iki profil hattına oturt (geri ve ileri). Yalnız orta hat çevresi oynar."""
    frame = NS.face_frame(bundle.views[0])
    vertices = fused.mesh_vertices
    if (frame is None or vertices is None or not len(vertices) or not np.isfinite(frame.rot).all()
            or not np.isfinite(frame.interocular) or frame.interocular <= 0):
        return fused.points, vertices, {"applied": False, "reason": "Burun için yüz referansı bulunamadı"}
    io = frame.interocular
    lo = PROFILE_FIT_TOP_IO
    hi = (frame.tip[1] + 0.48 * (frame.mouth_down - frame.tip[1])) / io
    if not np.isfinite(hi) or hi <= lo:
        return fused.points, vertices, {"applied": False, "reason": "Burun orta hattının yönü geçersiz"}
    y = np.linspace(lo, hi, 80)
    cats = {view.slot: segment_categories(view.original_rgb) for view in bundle.views if view.slot in SF.PROFILE_SLOTS}
    points = fused.points
    # Taban alttan derinlikle kurulduysa (nose_base) olduğu gibi kullan; yoksa katlanmış burun altını düzleştir.
    if base_shaped or preserve_observed:
        mesh = vertices
    else:
        # v17.3: flatten=False; burun altı sonra ayrı ve yumuşak sınırla düzlenir (dudakta basamak bırakmasın).
        mesh = smooth_nose(vertices, fused.mesh_faces, frame)
        if flatten:
            mesh = flatten_underside(mesh, fused.mesh_faces, frame)
    first_profiles, total = None, np.zeros(len(y))
    profile_cache = {}
    for _ in range(passes):
        section = NS.midline(frame.to_face(mesh), frame, NS.NoseSilhouetteConfig(midline_halfwidth_frac=0.09))
        if section is None:
            break
        curve, _ = section
        depth = np.interp(y * io, curve[:, 1], curve[:, 0]) / io
        ridge = np.column_stack((np.full(len(y), frame.tip[0]), y * io, depth * io))
        observations, profiles = [], {}
        for view in bundle.views:
            if view.slot not in SF.PROFILE_SLOTS:
                continue
            sample = _profile_samples(view, cats[view.slot], vertices, frame, ridge, (lo, hi), detail=True,
                                      cached=profile_cache.get(view.slot))
            if sample is None:
                continue
            profile_cache[view.slot] = (sample[2],sample[3])
            # Kamera ilk yüzeye göre kuruldu; sonraki geçişlerde hat güncel yüzeyle yeniden ölçülür.
            cam, side, row0, row1, io_px, target, _, valid, nose_rows = sample[2]
            model = SF._model_extreme(cam.project(mesh)[0], side, row0, row1)
            uv = cam.project(frame.to_world(ridge))[0]
            rows = np.round(uv[:, 1]).astype(int) - row0
            safe = np.clip(rows, 0, row1 - row0 - 1)
            ok = (rows == safe) & valid[safe] & np.isfinite(model[safe])
            shifted = ridge.copy()
            shifted[:, 2] += 0.01 * io
            duv = (cam.project(frame.to_world(shifted))[0] - uv) / 0.01
            smooth_model = SF._smooth1d(np.where(np.isfinite(model), model, 0), np.isfinite(model), 2.0)
            response = side * duv[:, 0] - np.gradient(smooth_model)[safe] * duv[:, 1]
            ok &= response > 0.5 * io_px
            gap = target[safe] - model[safe]
            ok &= np.abs(gap) < 0.25 * io_px
            values = np.full(len(y), np.nan)
            values[ok] = gap[ok] / response[ok]
            observations.append(values)
            profiles[view.slot] = (sample[2], sample[3])
        if len(observations) != 2:
            if first_profiles is None:
                return fused.points, vertices, {"applied": False, "reason": "Burun hattı için iki kullanılabilir profil gerekli"}
            break
        if first_profiles is None:
            first_profiles = profiles
        delta = _profile_fit_shift(np.stack(observations), y, lo, hi)
        # Öne çekme burada; hattın dışına taşan kısım aşağıda geri oyulur (kök çukuru dahil).
        # Kökte hattı yan noktalar oluşturur; orada yalnız öne çekme, geri itme aşağıdaki oymayla.
        # Sırt ve uçta hattı orta çizgi oluşturur; iki yönde oturt.
        floor = np.where(y < PROFILE_FIT_ROOT_IO, 0.0, -PROFILE_FIT_MAX_IO)
        delta = np.clip(total + delta, floor, PROFILE_FIT_MAX_IO) - total
        if np.abs(delta).max() < 0.002:
            break
        total += delta
        round_tip = (frame.tip[1] / io, 0.20)
        points, _ = _deform(points, frame, y, delta, depth, max_shift=PROFILE_FIT_MAX_IO, lateral_band=(0.08, 0.30),
                            tip_core=round_tip)
        mesh, _ = _deform(mesh, frame, y, delta, depth, max_shift=PROFILE_FIT_MAX_IO, lateral_band=(0.08, 0.30),
                          tip_core=round_tip)
    mesh, carve = _carve_overshoot(mesh, fused.mesh_faces, frame, first_profiles,
                                   (lo - 0.04, PROFILE_FIT_ROOT_IO + 0.06), root_until=PROFILE_FIT_ROOT_IO)
    heads = {view.slot: SF._photo(view, cats[view.slot], SF._work_scale(view, PROFILE_CONFIG)).head
             for view in bundle.views if view.slot in first_profiles}
    base_report = None
    # flatten=False must not secretly flatten the base through a second helper.
    underside = {'applied': False, 'reason': 'observed anatomy preserved'}
    if not preserve_observed:
        mesh, underside = _fit_underside(mesh, fused.mesh_faces, frame, first_profiles, heads, down_all=not flatten,
                                         down_front=0.22 if tip_round else None)
    tip_report = None
    if tip_round and not preserve_observed:
        mesh, tip_report = _fit_tip_round(mesh, fused.mesh_faces, frame, first_profiles, heads)
    if not preserve_observed:
        mesh = smooth_nose(mesh, fused.mesh_faces, frame, iterations=2)
    accepted, acceptance = _profile_acceptance(first_profiles, vertices, mesh)
    if preserve_observed and not accepted:
        return fused.points, vertices, {'applied': False, 'mode': 'profile_fit',
            'reason': 'fixed-camera profile regression or insufficient evidence',
            'acceptance': acceptance, 'source_nose_preserved': True}
    moved = int(np.count_nonzero(np.any(mesh != vertices, axis=1)))
    return points, mesh, {"applied": moved > 0, "mode": "profile_fit", "moved_vertices": moved, **carve,
                          "underside": underside, "nose_base": base_report, "tip_round": tip_report,
                          "min_shift_io": round(float(total.min()), 4), "max_shift_io": round(float(total.max()), 4),
                          "profiles": _measure(first_profiles, mesh), 'acceptance': acceptance,
                          'observed_anatomy_policy': preserve_observed,
                          "texture_cameras": {slot: value[0][0].w2c[:3].tolist() for slot,value in first_profiles.items()}}


def refine_nose(
    fused: FusedHead, bundle: VggtBundle, segment_categories: Callable[[np.ndarray], np.ndarray],
    *, detail: bool = False, bridge_only: bool = False, dorsal_shape: bool = False, profile_fit: bool = False,
    base_shaped: bool = False, flatten: bool = True, tip_round: bool = False,
    preserve_observed: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    if profile_fit:
        return _refine_profile_fit(fused, bundle, segment_categories, base_shaped=base_shaped, flatten=flatten,
                                   tip_round=tip_round, preserve_observed=preserve_observed)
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
                                  detail=detail or bridge_only or dorsal_shape)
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
    if bridge_only or dorsal_shape:
        # Ucu olduğu yerde bırak. Kemer yalnız iki yan fotoğraf aynı yönde değişiklik gösteriyorsa oynar.
        if len(observations) != 2:
            return fused.points, vertices, {"applied": False, "reason": "Kemer için iki kullanılabilir profil gerekli"}
        delta = (_dorsum_shift if dorsal_shape else _bridge_shift)(samples, y, frame.tip[1] / io)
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
    elif not (bridge_only or dorsal_shape):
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
