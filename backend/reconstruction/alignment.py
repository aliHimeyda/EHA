"""Görünümler arası hizalama düzeltmeleri (deneysel). Sözleşme alanlarını tutarlı biçimde günceller.

Her iki düzeltme de ``world_points`` ile ``camera_k`` / ``world_to_camera`` arasındaki izdüşüm ilişkisini korur:
P_cam = R P + t, piksel = K P_cam / z.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from backend.contracts import VggtBundle, ViewObservation
from backend.reconstruction import geometry


def _camera_points(view: ViewObservation) -> np.ndarray:
    R = view.world_to_camera[:3, :3].astype(np.float64)
    t = view.world_to_camera[:3, 3].astype(np.float64)
    return view.world_points.astype(np.float64) @ R.T + t


def original_focal_px(view: ViewObservation) -> float:
    """Model pikselindeki fx'i kırpma ölçeğinden arındırıp orijinal fotoğraf pikseline çevirir."""
    return float(view.camera_k[0, 0] / view.original_to_model_px[0, 0])


def shared_focal(bundle: VggtBundle, reference: str = "front") -> VggtBundle:
    """Aynı kameradan çekilmiş görünümlere ortak odak uygula.

    Yüz kameradan uzaktayken odak ve uzaklık birbirinin yerine geçebilir (zayıf perspektif).
    Odağı s katına çıkarırken başı aynı görüntü boyutunda tutmak için baş s kat uzağa itilir:
    d' = d + (s-1) * d_baş, t_z' = t_z + (s-1) * d_baş. Baş dünya uzayında yerinde kalır.
    """
    focals = np.array([original_focal_px(v) for v in bundle.views])
    f_ref = focals[0] if reference == "front" else float(np.median(focals))
    views = []
    for view, f_orig in zip(bundle.views, focals):
        s = f_ref / f_orig
        cam = _camera_points(view)
        d_head = float(np.median(cam[view.face_mask, 2])) if view.face_mask.any() else float(np.median(cam[..., 2]))
        K = view.camera_k.astype(np.float64).copy()
        K[0, 0] *= s
        K[1, 1] *= s
        depth = cam[..., 2] + (s - 1.0) * d_head
        w2c = view.world_to_camera.astype(np.float64).copy()
        w2c[2, 3] += (s - 1.0) * d_head
        world = geometry.unproject_depth(depth[None], K[None], w2c[None])[0]
        views.append(replace(view, camera_k=K.astype(np.float32), world_to_camera=w2c.astype(np.float32),
                             world_points=np.ascontiguousarray(world, dtype=np.float32)))
    return VggtBundle(bundle.reconstruction_id, tuple(views))


def projected_pairs(reference: ViewObservation, view: ViewObservation):
    """Referans yüz noktalarını görünüme izdüşür; aynı pikseldeki görünüm noktasıyla eşle."""
    points = reference.world_points[reference.face_mask].astype(np.float64)
    pixels, _ = geometry.project_points(points, view.camera_k, view.world_to_camera)
    height, width = view.face_mask.shape
    ok = np.isfinite(pixels).all(1)
    x = np.zeros(len(points), int)
    y = np.zeros(len(points), int)
    x[ok] = np.round(pixels[ok, 0]).astype(int)
    y[ok] = np.round(pixels[ok, 1]).astype(int)
    ok &= (x >= 0) & (x < width) & (y >= 0) & (y < height)
    ok[ok] &= view.face_mask[y[ok], x[ok]]
    return points[ok], view.world_points[y[ok], x[ok]].astype(np.float64)


def umeyama(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """target ≈ s R source + t (en küçük kareler benzerlik dönüşümü)."""
    mu_s, mu_t = source.mean(0), target.mean(0)
    xs, xt = source - mu_s, target - mu_t
    cov = xt.T @ xs / len(source)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(source)
    s = float(np.trace(np.diag(D) @ S) / var_s)
    return s, R, mu_t - s * R @ mu_s


def apply_similarity(view: ViewObservation, s: float, R_a: np.ndarray, t_a: np.ndarray) -> ViewObservation:
    """P' = s R_a P + t_a. Kamera: [R R_a^T | s t - R R_a^T t_a]; izdüşüm değişmez."""
    R = view.world_to_camera[:3, :3].astype(np.float64)
    t = view.world_to_camera[:3, 3].astype(np.float64)
    R_new = R @ R_a.T
    t_new = s * t - R_new @ t_a
    world = view.world_points.astype(np.float64) @ (s * R_a).T + t_a
    w2c = np.concatenate([R_new, t_new[:, None]], axis=1)
    return replace(view, world_to_camera=w2c.astype(np.float32),
                   world_points=np.ascontiguousarray(world, dtype=np.float32))


MIN_PAIRS = 200


def face_diameter(view: ViewObservation) -> float:
    """Yüz nokta bulutunun p5–p95 köşegeni (ölçek bağımsız oranlar için)."""
    points = view.world_points[view.face_mask]
    return float(np.linalg.norm(np.percentile(points, 95, 0) - np.percentile(points, 5, 0)))


def consistency_gap(reference: ViewObservation, view: ViewObservation) -> tuple[float, int]:
    """Aynı yüz noktasının iki görünümdeki 3B konum farkı (medyan) ve eşleşme sayısı."""
    target, source = projected_pairs(reference, view)
    if len(source) == 0:
        return float("nan"), 0
    return float(np.median(np.linalg.norm(source - target, axis=1))), len(source)


def _fit_similarity(front: ViewObservation, view: ViewObservation, iterations: int, trim: float):
    """Yinelemeli Sim(3). Toplam dönüşümü (s, R, t) ve son görünümü döndürür; eşleşme azsa None."""
    current = view
    s_total, R_total, t_total = 1.0, np.eye(3), np.zeros(3)
    fitted = False
    for _ in range(iterations):
        target, source = projected_pairs(front, current)
        if len(source) < MIN_PAIRS:
            break
        s, R_a, t_a = umeyama(source, target)
        residual = np.linalg.norm((source @ (s * R_a).T + t_a) - target, axis=1)
        keep = residual <= np.quantile(residual, trim)
        s, R_a, t_a = umeyama(source[keep], target[keep])
        current = apply_similarity(current, s, R_a, t_a)
        # Bileşke: P'' = s R_a (s_T R_T P + t_T) + t_a
        s_total, R_total, t_total = s * s_total, R_a @ R_total, s * R_a @ t_total + t_a
        fitted = True
    return (s_total, R_total, t_total, current) if fitted else None


# Tam profil ön yüzle az örtüşür; komşu 45° görünüme (önce o hizalanır) oturtulur.
NEIGHBOR_REFERENCE = {"right_90": "right_45", "left_90": "left_45"}


def register_to_front(bundle: VggtBundle, iterations: int = 4, trim: float = 0.8,
                      max_scale_change: float | None = None, max_rotation_deg: float | None = None,
                      report: dict | None = None, use_neighbors: bool = True) -> VggtBundle:
    """Her görünümü ön görünüme Sim(3) ile oturt (izdüşüm eşleşmeleri, kırpılmış en küçük kareler).

    ``use_neighbors``: profil görünümleri, varsa hizalanmış komşu 45° görünüme oturtulur.
    Korumalar verilirse: ölçek |s-1| veya dönüş sınırı aşan, referansa ya da ön görünüme farkı büyüten düzeltme
    reddedilir, görünüm olduğu gibi kalır. ``report`` verilirse görünüm başına sonuç yazılır
    (fark yüzdeleri hep ön görünüme göre, ön yüz çapına oranla).
    """
    front = bundle.views[0]
    done = {front.slot: front}
    diameter = face_diameter(front) if front.face_mask.any() else float("nan")
    for view in bundle.views[1:]:
        ref_slot = NEIGHBOR_REFERENCE.get(view.slot) if use_neighbors else None
        reference = done.get(ref_slot, front)
        before_ref, _ = consistency_gap(reference, view)
        before, pairs = consistency_gap(front, view)
        fit = _fit_similarity(reference, view, iterations, trim)
        info: dict = {"reference": reference.slot, "pairs": pairs, "gap_before_pct": round(before / diameter * 100, 2)}
        if fit is None:
            info["status"] = "skipped_few_pairs"
            done[view.slot] = view
        else:
            s, R_a, _, aligned = fit
            angle = float(np.degrees(np.arccos(np.clip((np.trace(R_a) - 1) / 2, -1, 1))))
            after_ref, _ = consistency_gap(reference, aligned)
            after, _ = consistency_gap(front, aligned)
            info.update(scale=round(s, 4), rotation_deg=round(angle, 2), gap_after_pct=round(after / diameter * 100, 2))
            if max_scale_change is not None and abs(s - 1) > max_scale_change:
                info["status"] = "rejected_scale"
            elif max_rotation_deg is not None and angle > max_rotation_deg:
                info["status"] = "rejected_rotation"
            elif max_scale_change is not None and not (after_ref < before_ref and after <= before):
                info["status"] = "rejected_no_gain"
            else:
                info["status"] = "applied"
            done[view.slot] = aligned if info["status"] == "applied" else view
        if report is not None:
            report[view.slot] = info
    return VggtBundle(bundle.reconstruction_id, tuple(done[v.slot] for v in bundle.views))
