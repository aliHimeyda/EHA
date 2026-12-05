from dataclasses import dataclass

import numpy as np

from backend.contracts import ViewObservation
from .config import HeadBuilderConfig


@dataclass(frozen=True)
class DenseObservation:

    slot: str
    points_world: np.ndarray
    pixels_model: np.ndarray
    confidence: np.ndarray
    report: dict


def project_world(points, camera_k, world_to_camera):

    points = np.asarray(points, dtype=np.float64)
    camera = np.asarray(world_to_camera, dtype=np.float64)
    k = np.asarray(camera_k, dtype=np.float64)

    camera_points = (
        points @ camera[:, :3].T
        + camera[:, 3]
    )

    depth = camera_points[:, 2]

    homogeneous = camera_points @ k.T

    pixels = np.full(
        (len(points), 2),
        np.nan,
        dtype=np.float64
    )

    valid = (
        np.isfinite(camera_points).all(axis=1)
        & (depth > 1e-8)
    )

    pixels[valid] = (
        homogeneous[valid, :2]
        / homogeneous[valid, 2:3]
    )

    return pixels, depth


def extract_dense_observation(
    view: ViewObservation,
    config: HeadBuilderConfig,
    max_reprojection_px=5.0
):

    if not 0 <= config.confidence_quantile < 1:
        raise ValueError("Invalid confidence quantile")

    if config.dense_max_points_per_view < 1:
        raise ValueError("Invalid point limit")

    mask = (
        view.face_mask
        & np.isfinite(view.world_points).all(axis=2)
        & np.isfinite(view.point_confidence)
    )

    y, x = np.nonzero(mask)

    initial_count = len(x)

    points = view.world_points[y, x]

    confidence = view.point_confidence[y, x]

    pixels = np.column_stack(
        (x, y)
    ).astype(np.float64)

    projected, depth = project_world(
        points,
        view.camera_k,
        view.world_to_camera
    )

    errors = np.linalg.norm(
        projected - pixels,
        axis=1
    )

    positive = depth > 1e-8

    consistent = (
        positive
        & np.isfinite(errors)
        & (errors <= max_reprojection_px)
    )

    positive_count = int(positive.sum())

    consistent_count = int(consistent.sum())

    finite_errors = errors[
        positive & np.isfinite(errors)
    ]

    median_error = (
        float(np.median(finite_errors))
        if len(finite_errors)
        else None
    )

    points = points[consistent]
    pixels = pixels[consistent]
    confidence = confidence[consistent]

    threshold = None

    if len(points):

        threshold = float(
            np.quantile(
                confidence,
                config.confidence_quantile
            )
        )

        keep = confidence >= threshold

        points = points[keep]
        pixels = pixels[keep]
        confidence = confidence[keep]

    confident_count = len(points)

    limit = config.dense_max_points_per_view

    if len(points) > limit:

        rng = np.random.default_rng(42)

        indices = rng.choice(
            len(points),
            size=limit,
            replace=False
        )

        points = points[indices]
        pixels = pixels[indices]
        confidence = confidence[indices]

    report = {
        "slot": view.slot,
        "face_pixels": int(view.face_mask.sum()),
        "finite_points": initial_count,
        "positive_depth_points": positive_count,
        "reprojection_consistent_points": consistent_count,
        "median_reprojection_error_px": median_error,
        "confidence_threshold": threshold,
        "confident_points": confident_count,
        "selected_points": len(points)
    }

    return DenseObservation(
        slot=view.slot,
        points_world=np.ascontiguousarray(
            points, dtype=np.float32
        ),
        pixels_model=np.ascontiguousarray(
            pixels, dtype=np.float32
        ),
        confidence=np.ascontiguousarray(
            confidence, dtype=np.float32
        ),
        report=report
    )


@dataclass(frozen=True)
class LandmarkObservation:

    points_world: np.ndarray
    valid: np.ndarray
    support: np.ndarray


def extract_landmark_observation(
    view: ViewObservation,
    radius=2,
    max_reprojection_px=5.0
):

    h, w = view.face_mask.shape

    result = np.zeros((7, 3), dtype=np.float64)

    valid = np.zeros(7, dtype=np.bool_)

    support = np.zeros(7, dtype=np.int32)

    for i in range(7):

        if not view.landmark_valid[i]:
            continue

        x, y = view.landmarks_px[i]

        cx, cy = int(round(x)), int(round(y))

        x0 = max(0, cx - radius)
        x1 = min(w, cx + radius + 1)

        y0 = max(0, cy - radius)
        y1 = min(h, cy + radius + 1)

        if x0 >= x1 or y0 >= y1:
            continue

        patch = view.world_points[y0:y1, x0:x1]

        conf = view.point_confidence[y0:y1, x0:x1]

        mask = (
            view.face_mask[y0:y1, x0:x1]
            & np.isfinite(patch).all(axis=2)
            & np.isfinite(conf)
        )

        py, px = np.nonzero(mask)

        if len(px) < 3:
            continue

        points = patch[py, px].astype(np.float64)

        scores = conf[py, px].astype(np.float64)

        coords = np.column_stack(
            (px + x0, py + y0)
        ).astype(np.float64)

        projected, depth = project_world(
            points,
            view.camera_k,
            view.world_to_camera
        )

        error = np.linalg.norm(
            projected - coords,
            axis=1
        )

        keep = (
            (depth > 1e-8)
            & np.isfinite(error)
            & (error <= max_reprojection_px)
        )

        points = points[keep]
        scores = scores[keep]
        coords = coords[keep]

        if len(points) < 3:
            continue

        center = np.median(points, axis=0)

        distances = np.linalg.norm(
            points - center,
            axis=1
        )

        median = np.median(distances)

        mad = np.median(
            np.abs(distances - median)
        )

        cutoff = median + max(
            3.0 * 1.4826 * mad,
            0.5 * median,
            1e-12
        )

        keep = distances <= cutoff

        points = points[keep]
        scores = scores[keep]
        coords = coords[keep]

        if len(points) < 3:
            continue

        pixel_distance = np.linalg.norm(
            coords - np.array([x, y]),
            axis=1
        )

        score_range = np.ptp(scores)

        if score_range > 1e-12:

            confidence_weights = (
                0.1 + 0.9
                * (scores - scores.min())
                / score_range
            )

        else:

            confidence_weights = np.ones(
                len(scores)
            )

        weights = (
            confidence_weights
            * np.exp(
                -0.5 * pixel_distance ** 2
            )
        )

        if weights.sum() <= 1e-12:
            continue

        result[i] = np.average(
            points,
            axis=0,
            weights=weights
        )

        valid[i] = True

        support[i] = len(points)

    return LandmarkObservation(
        points_world=result,
        valid=valid,
        support=support
    )
