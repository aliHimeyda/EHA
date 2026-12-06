"""Bounded removal of local mesh noise; never impose symmetry or a generic face."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, diags


def bounded_cleanup(vertices, faces, weights, scale, *, iterations=4, max_fraction=.006):
    """Smooth only high residuals in a supplied region, fixing open mesh rims.

    Limits are relative to the subject's interocular distance, not world units.
    Callers must independently check photographic projections before accepting.
    """
    original = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64).copy()
    if (original.ndim != 2 or original.shape[1] != 3 or len(weights) != len(original)
            or not np.isfinite(original).all() or not np.isfinite(weights).all()
            or not np.isfinite(scale) or scale <= 0):
        raise ValueError("Finite geometry, region weights and a positive subject scale are required")
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    # Protect both open rims and nonmanifold junctions, including nostril rims.
    locked = np.zeros(len(original), bool)
    locked[np.unique(edges[counts != 2])] = True
    for _ in range(2):
        locked[np.unique(edges[locked[edges].any(axis=1)])] = True
    weights[locked] = 0
    weights = np.clip(weights, 0, 1)
    ij = np.concatenate([edges, edges[:, ::-1]])
    adjacency = coo_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(len(original),)*2).tocsr()
    mean = diags(1 / np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1)) @ adjacency
    residual = np.linalg.norm(mean @ original - original, axis=1) / scale
    region = weights > 0
    if not region.any():
        return original.copy(), {"moved_vertices": 0, "reason": "no eligible interior vertices"}
    median = np.median(residual[region])
    mad = np.median(np.abs(residual[region] - median))
    threshold = max(float(median + 2 * mad), .0005)
    activity = weights * np.clip((residual - threshold) / max(threshold, 1e-9), 0, 1)
    candidate = original.copy()
    # Keep displacement small relative to the actual local tessellation too.
    edge_length = np.linalg.norm(original[edges[:,0]]-original[edges[:,1]], axis=1)
    local_limit = np.full(len(original), np.inf)
    np.minimum.at(local_limit, edges[:,0], .15*edge_length)
    np.minimum.at(local_limit, edges[:,1], .15*edge_length)
    limit = np.minimum(max_fraction * scale, local_limit)
    # An isolated noisy vertex must move toward its neighbours. A negative
    # Taubin step with spatially varying weights can amplify that very spike.
    for step in [.35] * iterations:
        candidate += (step * activity)[:, None] * (mean @ candidate - candidate)
        delta = candidate - original
        length = np.linalg.norm(delta, axis=1)
        candidate = original + delta * np.minimum(1, limit / np.maximum(length, 1e-15))[:, None]
    # Reject flips/collapses rather than silently changing nose cavity topology.
    old = np.cross(original[faces[:, 1]] - original[faces[:, 0]], original[faces[:, 2]] - original[faces[:, 0]])
    for _ in range(20):
        new = np.cross(candidate[faces[:, 1]] - candidate[faces[:, 0]], candidate[faces[:, 2]] - candidate[faces[:, 0]])
        old_length, new_length = np.linalg.norm(old, axis=1), np.linalg.norm(new, axis=1)
        changed = np.any(np.linalg.norm(candidate - original, axis=1)[faces] > 1e-14, axis=1)
        invalid = changed & ((np.einsum('ij,ij->i', old, new) <= 0) | (new_length < .25 * old_length))
        if not invalid.any():
            break
        candidate[np.unique(faces[invalid])] = original[np.unique(faces[invalid])]
    else:
        return original.copy(), {"moved_vertices": 0, "reason": "triangle safety check rejected smoothing"}
    movement = np.linalg.norm(candidate - original, axis=1) / scale
    return candidate, {"moved_vertices": int((movement > 1e-10).sum()),
                       "max_displacement_io": float(movement.max()),
                       "noise_threshold_io": threshold, "locked_rim_vertices": int(locked.sum()),
                       "symmetry_imposed": False}
