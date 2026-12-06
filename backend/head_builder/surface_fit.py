"""Fit the FLAME shape (beta) and similarity to the dense V20 surface.

The V20 surface is the person's visible geometry. Before this module, the FLAME
editing proxy was the unfitted template, aligned only by seven landmarks. The
dense detail was then bound to the nearest template triangle. Wherever the
person's nose or face differed from the template, those bindings were long and
attached to the wrong region (for example nose vertices bound to cheek or lip
triangles), so nose edits pulled unrelated detail.

The fit is a regularised linear least-squares ICP:
    vertices(beta) = template + shapedirs @ beta
    minimise  sum_i w_i * (n_i . (v_i(beta) - q_i))^2      (point-to-plane)
            + 0.1 * sum_i w_i * ||v_i(beta) - q_i||^2      (point-to-point, keeps sliding bounded)
            + lambda * ||beta||^2                          (shape prior, N(0, 1))
q_i is the closest point on the V20 surface. Correspondences are gated by
distance and normal agreement, so the unobserved back of the head and the
interior of the mouth and eyes do not pull the shape. The nose region is weighted up.
The V20 surface itself is never changed.
"""
from __future__ import annotations

import numpy as np

NOSE_TIP_VERTEX = 3564


def _normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(n, faces[:, k], face_n)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def nose_weights(template: np.ndarray) -> np.ndarray:
    """Smooth 0..1 weight around the FLAME nose (same ellipsoid as NoseRefiner)."""
    tip = template[NOSE_TIP_VERTEX]
    d = np.sqrt(((template[:, 0] - tip[0]) / 0.032) ** 2 + ((template[:, 1] - tip[1]) / 0.050) ** 2
                + ((template[:, 2] - tip[2]) / 0.045) ** 2)
    return np.clip(1.0 - d ** 2, 0.0, 1.0) ** 2


def face_region(template: np.ndarray) -> np.ndarray:
    """Front of the head that the photos observe: above the neck, ahead of the ears."""
    tip = template[NOSE_TIP_VERTEX]
    return (template[:, 1] > -0.10) & (template[:, 2] > tip[2] - 0.115)


def fit_shape_to_surface(template, shapedirs, faces, transform, surface_vertices, surface_faces, *,
                         shape_bound=2.5, nose_weight=3.0, sigma_m=0.0015, iterations=8,
                         gate_start_m=0.015, gate_end_m=0.006, refine_similarity=True, exclude=None,
                         prior_strength=0.02):
    """Return (vertices, beta, transform, report). All geometry in FLAME head metres.

    transform: SimilarityTransform head -> world (from the checked landmark alignment).
    surface_vertices: V20 surface in world coordinates.
    """
    import open3d as o3d
    from .alignment import estimate_similarity

    template = np.asarray(template, np.float64)
    basis = np.asarray(shapedirs, np.float64)                     # (V, 3, K)
    faces = np.asarray(faces, np.int64)
    surface_vertices = np.asarray(surface_vertices, np.float64)
    surface_faces = np.asarray(surface_faces, np.int64)
    k = basis.shape[2]

    surface_normals_world = _normals(surface_vertices, surface_faces)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(surface_vertices.astype(np.float32)),
                        o3d.core.Tensor(surface_faces.astype(np.uint32)))

    region = face_region(template)
    if exclude is not None:
        region &= ~exclude
    nose = nose_weights(template)
    base_weight = np.where(region, 1.0 + (nose_weight - 1.0) * nose, 0.0)

    def correspond(vertices, tf, gate):
        world = tf.apply(vertices)
        hit = scene.compute_closest_points(o3d.core.Tensor(world.astype(np.float32)))
        q_world = hit['points'].numpy().astype(np.float64)
        tri = hit['primitive_ids'].numpy()
        b = hit['primitive_uvs'].numpy()
        bary = np.c_[1 - b.sum(axis=1), b]
        n_world = np.einsum('ni,nij->nj', bary, surface_normals_world[surface_faces[tri]])
        n_world /= np.maximum(np.linalg.norm(n_world, axis=1, keepdims=True), 1e-12)
        q = tf.inverse(q_world)
        n = n_world @ tf.rotation                                  # world -> head direction
        dist = np.linalg.norm(q - vertices, axis=1)
        agree = (_normals(vertices, faces) * n).sum(axis=1)
        ok = (base_weight > 0) & (dist < gate) & (agree > 0.5)
        return q, q_world, n, dist, ok

    def rms(vertices, tf, mask_weight):
        q, _, n, dist, ok = correspond(vertices, tf, gate_start_m)
        sel = ok & (mask_weight > 0)
        if not sel.any():
            return float('nan'), 0
        return float(np.sqrt(np.mean(dist[sel] ** 2)) * 1000.0), int(sel.sum())

    beta = np.zeros(k)
    tf = transform
    vertices = template.copy()
    before_all = rms(vertices, tf, base_weight)
    before_nose = rms(vertices, tf, nose)
    lam = sigma_m ** 2
    history = []
    for it in range(iterations):
        gate = gate_start_m + (gate_end_m - gate_start_m) * it / max(iterations - 1, 1)
        q, q_world, n, dist, ok = correspond(vertices, tf, gate)
        if ok.sum() < 200:
            history.append({'iteration': it, 'skipped': 'too few correspondences', 'pairs': int(ok.sum())})
            break
        w = base_weight[ok]
        # Point-to-plane rows: n . (T + S beta - q) = 0  ->  (n . S) beta = n . (q - T)
        s = basis[ok]                                              # (M, 3, K)
        nn = n[ok]
        a_plane = np.einsum('mc,mck->mk', nn, s)
        b_plane = np.einsum('mc,mc->m', nn, q[ok] - template[ok])
        a_point = s.reshape(-1, k)
        b_point = (q[ok] - template[ok]).reshape(-1)
        w_point = np.repeat(w, 3) * 0.1
        # Shape prior. Neighbouring residuals are strongly correlated, so the data
        # term is not N independent samples: prior_strength scales the prior to the
        # used weight (1 unit of beta costs prior_strength * sigma^2 per weighted vertex).
        lhs = (a_plane.T * w) @ a_plane + (a_point.T * w_point) @ a_point + lam * prior_strength * w.sum() * np.eye(k)
        rhs = (a_plane.T * w) @ b_plane + (a_point.T * w_point) @ b_point
        beta = np.clip(np.linalg.solve(lhs, rhs), -shape_bound, shape_bound)
        vertices = template + np.einsum('vck,k->vc', basis, beta)
        if refine_similarity and it >= 1:
            q2, q2_world, _, _, ok2 = correspond(vertices, tf, gate)
            if ok2.sum() >= 200:
                candidate = estimate_similarity(vertices[ok2], q2_world[ok2], weights=base_weight[ok2])
                # Accept only a bounded refinement of the landmark alignment.
                if abs(np.log(candidate.scale / transform.scale)) < 0.08 and \
                        rms(vertices, candidate, base_weight)[0] < rms(vertices, tf, base_weight)[0]:
                    tf = candidate
        history.append({'iteration': it, 'gate_mm': round(gate * 1000, 2), 'pairs': int(ok.sum()),
                        'beta_norm': round(float(np.linalg.norm(beta)), 3)})

    after_all = rms(vertices, tf, base_weight)
    after_nose = rms(vertices, tf, nose)
    improved = np.isfinite(after_all[0]) and after_all[0] < before_all[0]
    if not improved:
        # Never return a worse proxy than the plain template alignment.
        return template.copy(), np.zeros(k), transform, {
            'applied': False, 'reason': 'surface fit did not reduce the residual',
            'rms_mm_before': before_all[0], 'rms_mm_after': after_all[0], 'history': history}
    return vertices, beta, tf, {
        'applied': True, 'method': 'v20_surface_point_to_plane_icp',
        'rms_mm_before': round(before_all[0], 3), 'rms_mm_after': round(after_all[0], 3),
        'nose_rms_mm_before': round(before_nose[0], 3), 'nose_rms_mm_after': round(after_nose[0], 3),
        'pairs': after_all[1], 'beta_norm': round(float(np.linalg.norm(beta)), 3),
        'beta_at_bound': int((np.abs(beta) >= shape_bound - 1e-6).sum()),
        'scale_change': round(float(tf.scale / transform.scale), 4), 'history': history,
    }
