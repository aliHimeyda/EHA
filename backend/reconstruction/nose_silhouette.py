"""v5: profil fotoğrafının silüetiyle burun ölçümü ve düzeltmesi.

Sorun: VGGT-Ω burnu ortalama bir yüze doğru yumuşatıyor; kemer kayboluyor, uç kısalıyor (kisi3: uç çıkıklığı
foto 0.33, 3B 0.24). Profil fotoğrafı (1500x2000) aynı çizgiyi keskin bir silüet olarak gösteriyor.

Yöntem (kamera pozuna bağlı değil):
1. Yüz çerçevesi (3B): ön görünümdeki göz ve ağız köşelerinden yan / aşağı / ileri eksenleri. Baş kameraya göre
   eğik olsa da orta hat kesiti ve işaretler (burun kökü, uç, burun altı) bu çerçevede doğru bulunur.
   v4'te kesit kamera ekseninde alınıyordu; burun kökü yanlış yere düşüyor, ölçü yanıltıyordu.
2. Foto silüeti: segmentasyon + GrabCut ile yüzün ön kenarı (orijinal çözünürlük) → profil eğrisi ve aynı işaretler.
3. İkisi de "burun kökü → burun altı" tabanına göre ifade edilir: t = taban boyunca konum, d = tabana dik çıkıklık,
   ikisi de taban uzunluğuna oranlı. Ölçek ve baş eğimi farkı böylece düşer.
4. Düzeltme: tabanın önündeki noktaların çıkıklığı d_foto(t) / d_3B(t) oranıyla ölçeklenir; orta hatta tam, yanlara
   doğru Gauss ağırlıkla azalır. Taban üzerindeki noktalar (yanak, dudak üstü) yerinde kalır.
5. Doğrulama: iki profil de geçerliyse biriyle düzeltilip diğeriyle ölçülür (çapraz kontrol).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from backend.contracts import VggtBundle, ViewObservation

FACE_SKIN = 3
HEAD_CATEGORIES = (1, 3, 5)
TIP, EYE_R, EYE_L, MOUTH_R, MOUTH_L = 0, 1, 2, 3, 4


@dataclass(frozen=True)
class NoseSilhouetteConfig:
    bins: int = 61                          # t ekseni örnek sayısı
    midline_halfwidth_frac: float = 0.05    # 3B orta hat şeridi, gözler arası mesafeye oran
    step_frac: float = 0.01                 # 3B kesit adımı, gözler arası mesafeye oran
    lateral_sigma_frac: float = 0.22        # düzeltmenin yana azalması (Gauss σ), gözler arası mesafeye oran
    valid_tip_d: tuple[float, float] = (0.15, 0.55)  # fotoda uç çıkıklığı bu aralık dışındaysa silüet hatalı sayılır
    agree_rms: float = 0.06                 # iki profil eğrisi bu kadar uyuşuyorsa ortalanır, yoksa çıkığı alınır
    profile_slots: tuple[str, ...] = ("right_90", "left_90")


# ---------------------------------------------------------------------------------------------- eğri araçları
def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    k = max(int(round(sigma * 3)), 1)
    g = np.exp(-0.5 * (np.arange(-k, k + 1) / max(sigma, 1e-6)) ** 2)
    g /= g.sum()
    return np.convolve(np.pad(x, k, mode="edge"), g, "valid")


def base_frame(curve: np.ndarray, marks: tuple[int, int, int]):
    """(ileri, aşağı) düzleminde taban ekseni, tabana dik çıkıklık yönü, taban uzunluğu."""
    a, _, s = marks
    axis = curve[s] - curve[a]
    length = float(np.linalg.norm(axis))
    axis = axis / max(length, 1e-12)
    normal = np.array([1.0, 0.0]) - axis * axis[0]
    return axis, normal / max(np.linalg.norm(normal), 1e-12), length


def to_base(points2d: np.ndarray, origin: np.ndarray, axis, normal, length):
    rel = points2d - origin
    return rel @ axis / length, rel @ normal / length


def binned_max(t: np.ndarray, d: np.ndarray, bins: int) -> np.ndarray:
    idx = np.clip(np.floor(t * bins).astype(int), -1, bins)
    out = np.full(bins, np.nan)
    for i in range(bins):
        m = idx == i
        if m.any():
            out[i] = d[m].max()
    ok = np.isfinite(out)
    if ok.sum() < 2:
        return np.zeros(bins)
    return np.interp(np.arange(bins), np.nonzero(ok)[0], out[ok])


def nose_curve(curve: np.ndarray, marks, bins: int):
    """Burun kökü–burun altı arasındaki d(t) eğrisi ve taban çerçevesi."""
    axis, normal, length = base_frame(curve, marks)
    a, _, s = marks
    t, d = to_base(curve[a:s + 1], curve[a], axis, normal, length)
    return binned_max(t, d, bins), (curve[a], axis, normal, length)


# ---------------------------------------------------------------------------------------------- foto silüeti
def photo_profile(rgb: np.ndarray, categories: np.ndarray) -> dict | None:
    """Profil fotoğrafından yüzün ön kenarı (çıkıklık, satır) ve burun işaretleri. Bulunamazsa None."""
    h, w = rgb.shape[:2]
    if categories.shape != (h, w):
        categories = cv2.resize(categories, (w, h), interpolation=cv2.INTER_NEAREST)
    face = (categories == FACE_SKIN).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(face)
    if count < 2:
        return None
    face = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    head = np.isin(categories, HEAD_CATEGORIES)
    fy, fx = np.nonzero(face)
    if len(fy) < 500:
        return None
    side = -1 if fx.mean() < np.nonzero(head)[1].mean() else 1  # burnun baktığı görüntü yönü
    y0, y1 = int(fy.min()), int(fy.max())
    fw = int(fx.max() - fx.min())
    x0, x1 = (max(int(fx.min()) - fw // 3, 0), int(fx.max())) if side < 0 else \
        (int(fx.min()), min(int(fx.max()) + fw // 3, w))
    if y1 - y0 < 50 or x1 - x0 < 50:
        return None
    # GrabCut: 256 px segmentasyonun kaba kenarını orijinal çözünürlükte keskinleştirir
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, ::-1])
    hc = head[y0:y1, x0:x1].astype(np.uint8)
    mask = np.full(hc.shape, cv2.GC_PR_BGD, np.uint8)
    mask[hc > 0] = cv2.GC_PR_FGD
    mask[cv2.erode(hc, np.ones((25, 25), np.uint8)) > 0] = cv2.GC_FGD
    mask[cv2.dilate(hc, np.ones((41, 41), np.uint8)) == 0] = cv2.GC_BGD
    try:
        cv2.grabCut(crop, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    except cv2.error:
        fg = hc > 0
    # kirpik ve tek saç telleri silüete çıkıntı yapar: ince yapıları sil (burun yüzlerce piksel genişlikte, etkilenmez)
    k = max(int(round((y1 - y0) / 60)) | 1, 5)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    prot = np.full(y1 - y0, np.nan)
    for i in range(y1 - y0):
        xs = np.nonzero(fg[i])[0]
        if len(xs):
            prot[i] = (x0 + xs.max()) if side > 0 else -(x0 + xs.min())
    ok = np.isfinite(prot)
    if ok.sum() < 50:
        return None
    prot = smooth(np.interp(np.arange(len(prot)), np.nonzero(ok)[0], prot[ok]), len(prot) / 300)
    n = len(prot)
    lo, hi = int(0.25 * n), int(0.7 * n)
    tip = lo + int(np.argmax(prot[lo:hi]))
    a = max(tip - int(1.3 * (tip - lo)), 0)
    nasion = a + int(np.argmin(prot[a:tip])) if tip > a else a
    b = min(tip + max(int(0.55 * (tip - nasion)), 3) + 1, n)  # burun altı: uçtan sonra kısa pencerede (dudağa inmesin)
    sub = tip + int(np.argmin(prot[tip:b]))
    curve = np.stack([prot, np.arange(n, dtype=np.float64)], 1)
    return {"curve": curve, "marks": (nasion, tip, sub), "side": side, "row0": y0}


# ---------------------------------------------------------------------------------------------- 3B yüz çerçevesi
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


# ---------------------------------------------------------------------------------------------- ölçüm + düzeltme
def _profiles(bundle: VggtBundle, segment_categories, cfg) -> dict:
    out = {}
    for view in bundle.views:
        if view.slot not in cfg.profile_slots:
            continue
        prof = photo_profile(view.original_rgb, segment_categories(view.original_rgb))
        if prof is None:
            out[view.slot] = {"status": "no_silhouette"}
            continue
        d, _ = nose_curve(prof["curve"], prof["marks"], cfg.bins)
        poly, _ = nose_polyline(prof["curve"], prof["marks"], cfg.bins * 4)
        tip_d = float(d.max())
        valid = cfg.valid_tip_d[0] <= tip_d <= cfg.valid_tip_d[1]
        out[view.slot] = {"status": "used" if valid else "rejected_silhouette", "tip_d": round(tip_d, 3),
                          "curve": d, "poly": poly, "profile": prof}
    return out


def compare(d3: np.ndarray, d_photo: np.ndarray) -> dict:
    """Burun eğrisi farkı (taban uzunluğuna oran). + : foto daha çıkık (3B basık)."""
    core = slice(int(0.05 * len(d3)), int(0.95 * len(d3)) + 1)
    diff = d_photo[core] - d3[core]
    return {"rms": round(float(np.sqrt(np.mean(diff ** 2))), 4), "max_abs": round(float(np.abs(diff).max()), 4),
            "tip_d_3d": round(float(d3.max()), 3), "tip_d_photo": round(float(d_photo.max()), 3)}


def nose_polyline(curve: np.ndarray, marks, samples: int):
    """Burun kökü→burun altı eğrisini taban koordinatlarında (t, d) yay uzunluğuna göre eşit örnekler."""
    axis, normal, length = base_frame(curve, marks)
    a, _, s = marks
    t, d = to_base(curve[a:s + 1], curve[a], axis, normal, length)
    pts = np.stack([t, d], 1)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    u = np.linspace(0, arc[-1], samples)
    return np.stack([np.interp(u, arc, pts[:, 0]), np.interp(u, arc, pts[:, 1])], 1), (curve[a], axis, normal, length)


def _deform(q: np.ndarray, frame: FaceFrame, curve3d, marks3d, target_poly: np.ndarray, cfg):
    """3B orta hat eğrisini foto eğrisine yay uzunluğu eşlemesiyle taşır; yandaki noktalar çıkıklıkları oranında ve
    yana doğru azalan ağırlıkla aynı yer değiştirmeyi alır. Taban (yanak, dudak üstü) yerinde kalır."""
    src, (origin, axis, normal, length) = nose_polyline(curve3d, marks3d, len(target_poly))
    shift = target_poly - src                                   # (dt, dd), taban uzunluğuna oranlı
    plane = q[:, [2, 1]]                                        # (ileri, aşağı)
    t, d = to_base(plane, origin, axis, normal, length)
    inside = (t > 0) & (t < 1) & (d > 0)
    # her noktaya, aynı t'deki orta hat örneği (uç ile burun altı arasında d en büyük olan dal)
    order = np.argsort(src[:, 0])
    j = order[np.clip(np.searchsorted(src[order, 0], np.clip(t, 0, 1)), 0, len(src) - 1)]
    mid_d = np.maximum(src[j, 1], 1e-6)
    weight = np.clip(d / mid_d, 0, 1)                           # orta hatta 1, tabana doğru 0
    weight *= np.exp(-0.5 * ((q[:, 0] - frame.tip[0]) / (cfg.lateral_sigma_frac * frame.interocular)) ** 2)
    weight = np.where(inside, weight, 0.0)
    move = (shift[j, 0, None] * axis[None, :] + shift[j, 1, None] * normal[None, :]) * (weight * length)[:, None]
    out = q.copy()
    out[:, 2] += move[:, 0]
    out[:, 1] += move[:, 1]
    return out, {"moved_points": int((weight > 0.01).sum()),
                 "max_shift_io": round(float(np.linalg.norm(move, axis=1).max() / frame.interocular), 4)}


def _measure(q, frame, cfg, target) -> dict | None:
    mid = midline(q, frame, cfg)
    if mid is None:
        return None
    d3, _ = nose_curve(mid[0], mid[1], cfg.bins)
    return compare(d3, target)


def correct_nose(points: np.ndarray, bundle: VggtBundle, segment_categories: Callable[[np.ndarray], np.ndarray],
                 cfg: NoseSilhouetteConfig | None = None, apply: bool = True) -> tuple[np.ndarray, dict]:
    """Füzyon noktalarında burun profilini profil fotoğraflarına uydurur. (noktalar, istatistik) döner.
    ``apply=False``: yalnız ölçer."""
    cfg = cfg or NoseSilhouetteConfig()
    stats: dict = {"applied": False}
    frame = face_frame(bundle.views[0])
    if frame is None:
        stats["reason"] = "ön görünümde göz/ağız/burun noktası yok"
        return points, stats
    q = frame.to_face(points.astype(np.float64))
    mid = midline(q, frame, cfg)
    if mid is None:
        stats["reason"] = "3B orta hat bulunamadı"
        return points, stats
    profiles = _profiles(bundle, segment_categories, cfg)
    stats["profiles"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("curve", "poly", "profile")}
                         for k, v in profiles.items()}
    used = {k: v["curve"] for k, v in profiles.items() if v["status"] == "used"}
    if not used:
        stats["reason"] = "geçerli profil silüeti yok"
        return points, stats
    d3, _ = nose_curve(mid[0], mid[1], cfg.bins)
    for k, curve in used.items():
        stats["profiles"][k]["before"] = compare(d3, curve)

    polys = {k: profiles[k]["poly"] for k in used}
    names = list(used)
    if len(names) == 2 and compare(used[names[0]], used[names[1]])["rms"] <= cfg.agree_rms:
        target, stats["target"] = (polys[names[0]] + polys[names[1]]) / 2, "iki profil ortalaması"
    else:
        # uyuşmuyorsa: 90°'den az dönmüş profil çıkıklığı kısaltır → çıkık olanı al
        name = max(used, key=lambda k: float(used[k].max()))
        target, stats["target"] = polys[name], name
    if len(names) == 2:
        # çapraz kontrol: biriyle düzelt, diğeriyle ölç
        for src, dst in ((names[0], names[1]), (names[1], names[0])):
            qq, _ = _deform(q, frame, mid[0], mid[1], polys[src], cfg)
            stats["profiles"][dst][f"after_fit_on_{src}"] = _measure(qq, frame, cfg, used[dst])
    if not apply:
        return points, stats
    q_new, info = _deform(q, frame, mid[0], mid[1], target, cfg)
    stats.update(info, applied=True)
    for k, curve in used.items():
        stats["profiles"][k]["after"] = _measure(q_new, frame, cfg, curve)
    return frame.to_world(q_new).astype(points.dtype), stats


def silhouette_match(points: np.ndarray, bundle: VggtBundle, nose_ref, segment_categories,
                     cfg: NoseSilhouetteConfig | None = None) -> dict:
    """Yalnız ölçüm (v4 uyumluluğu): noktaları değiştirmez."""
    return correct_nose(points, bundle, segment_categories, cfg, apply=False)[1]
