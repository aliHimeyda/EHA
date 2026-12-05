from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .alignment import (
    SimilarityTransform,
    estimate_similarity
)


@dataclass(frozen=True)
class RobustAlignment:

    transform: SimilarityTransform
    inliers: np.ndarray
    residuals_m: np.ndarray
    rmse_m: float


def robust_similarity(
    source,
    target,
    valid=None,
    weights=None,
    threshold_m=0.008,
    min_inliers=4
):

    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if (
        source.ndim != 2
        or source.shape[1] != 3
        or source.shape != target.shape
    ):
        raise ValueError("Invalid landmark shapes")

    n = len(source)

    if threshold_m <= 0 or min_inliers < 3:
        raise ValueError("Invalid robust parameters")

    if valid is None:
        valid = np.ones(n, dtype=bool)

    if weights is None:
        weights = np.ones(n, dtype=np.float64)

    valid = np.asarray(valid, dtype=bool)
    weights = np.asarray(weights, dtype=np.float64)

    if valid.shape != (n,) or weights.shape != (n,):
        raise ValueError("Invalid mask or weights")

    usable = (
        valid
        & np.isfinite(source).all(axis=1)
        & np.isfinite(target).all(axis=1)
        & np.isfinite(weights)
        & (weights > 0)
    )

    ids = np.flatnonzero(usable)

    if len(ids) < min_inliers:
        raise ValueError("Insufficient valid landmarks")

    best = None
    best_score = None

    for subset in combinations(ids, 3):

        subset = np.asarray(subset)

        try:
            transform = estimate_similarity(
                source[subset],
                target[subset],
                weights[subset]
            )

        except ValueError:
            continue

        residuals = np.linalg.norm(
            transform.inverse(target[ids])
            - source[ids],
            axis=1
        )

        keep = residuals <= threshold_m

        if keep.sum() < min_inliers:
            continue

        selected = ids[keep]

        score = (
            int(keep.sum()),
            -float(np.average(
                residuals[keep] ** 2,
                weights=weights[selected]
            ))
        )

        if best_score is None or score > best_score:

            best_score = score
            best = selected

    if best is None:
        raise ValueError(
            "No reliable similarity alignment"
        )

    for _ in range(3):

        transform = estimate_similarity(
            source[best],
            target[best],
            weights[best]
        )

        errors = np.linalg.norm(
            transform.inverse(target[ids])
            - source[ids],
            axis=1
        )

        updated = ids[errors <= threshold_m]

        if len(updated) < min_inliers:
            raise ValueError(
                "Insufficient alignment consensus"
            )

        if np.array_equal(updated, best):
            break

        best = updated

    transform = estimate_similarity(
        source[best],
        target[best],
        weights[best]
    )

    residuals = np.full(n, np.inf)

    residuals[ids] = np.linalg.norm(
        transform.inverse(target[ids])
        - source[ids],
        axis=1
    )

    inliers = usable & (residuals <= threshold_m)

    if inliers.sum() < min_inliers:
        raise ValueError(
            "Final alignment rejected"
        )

    rmse = np.sqrt(np.average(
        residuals[inliers] ** 2,
        weights=weights[inliers]
    ))

    return RobustAlignment(
        transform=transform,
        inliers=inliers,
        residuals_m=residuals,
        rmse_m=float(rmse)
    )
