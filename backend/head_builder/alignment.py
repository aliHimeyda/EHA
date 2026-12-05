from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimilarityTransform:

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def apply(self, points):

        points = np.asarray(
            points, dtype=np.float64
        )

        return (
            self.scale * (points @ self.rotation.T)
            + self.translation
        )

    def inverse(self, points):

        points = np.asarray(
            points, dtype=np.float64
        )

        return (
            (points - self.translation)
            @ self.rotation
        ) / self.scale

    def head_to_camera(self, world_to_camera):

        camera = np.asarray(
            world_to_camera,
            dtype=np.float64
        )

        if camera.shape != (3, 4):
            raise ValueError("Invalid camera shape")

        rw = camera[:, :3]
        tw = camera[:, 3]

        rotation = rw @ self.rotation

        translation = (
            rw @ self.translation + tw
        ) / self.scale

        return np.ascontiguousarray(
            np.column_stack(
                (rotation, translation)
            ),
            dtype=np.float32
        )


def estimate_similarity(
    source,
    target,
    weights=None
):

    source = np.asarray(
        source, dtype=np.float64
    )

    target = np.asarray(
        target, dtype=np.float64
    )

    if (
        source.ndim != 2
        or source.shape[1] != 3
        or source.shape != target.shape
        or len(source) < 3
    ):
        raise ValueError(
            "At least three matching 3D points required"
        )

    if not (
        np.isfinite(source).all()
        and np.isfinite(target).all()
    ):
        raise ValueError("Non-finite alignment points")

    n = len(source)

    if weights is None:
        weights = np.ones(n, dtype=np.float64)

    weights = np.asarray(
        weights, dtype=np.float64
    )

    if (
        weights.shape != (n,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or np.count_nonzero(weights) < 3
    ):
        raise ValueError("Invalid alignment weights")

    weights = weights / weights.sum()

    source_mean = np.sum(
        source * weights[:, None],
        axis=0
    )

    target_mean = np.sum(
        target * weights[:, None],
        axis=0
    )

    x = source - source_mean
    y = target - target_mean

    if np.linalg.matrix_rank(
        x * np.sqrt(weights[:, None])
    ) < 2:
        raise ValueError("Degenerate source landmarks")

    if np.linalg.matrix_rank(
        y * np.sqrt(weights[:, None])
    ) < 2:
        raise ValueError("Degenerate target landmarks")

    covariance = (
        y * weights[:, None]
    ).T @ x

    u, singular_values, vt = np.linalg.svd(
        covariance
    )

    correction = np.ones(3)

    if np.linalg.det(u @ vt) < 0:
        correction[-1] = -1

    rotation = (
        u @ np.diag(correction) @ vt
    )

    variance = np.sum(
        weights * np.sum(x * x, axis=1)
    )

    if variance <= 1e-15:
        raise ValueError("Degenerate alignment variance")

    scale = float(
        np.sum(singular_values * correction)
        / variance
    )

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid alignment scale")

    translation = (
        target_mean
        - scale * (rotation @ source_mean)
    )

    return SimilarityTransform(
        scale=scale,
        rotation=rotation,
        translation=translation
    )
