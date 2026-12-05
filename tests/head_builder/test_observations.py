from pathlib import Path
from dataclasses import replace
import time

import numpy as np

from backend.contracts import ViewObservation

from backend.head_builder.config import (
    HeadBuilderConfig
)

from backend.head_builder.observations import (
    project_world,
    extract_dense_observation,
    extract_landmark_observation
)


config = HeadBuilderConfig(
    model_path=Path("unused"),
    embedding_path=Path("unused"),
    uv_atlas_path=Path("unused"),
    dense_max_points_per_view=1000
)

start = time.perf_counter()

h, w = 80, 100

yy, xx = np.indices((h, w))

fx = fy = 120.0

cx, cy = 50.0, 40.0

z = np.ones((h, w), dtype=np.float32)

points = np.stack([
    (xx - cx) * z / fx,
    (yy - cy) * z / fy,
    z
], axis=-1).astype(np.float32)

mask = np.zeros((h, w), dtype=np.bool_)

mask[10:70, 10:90] = True

confidence = np.linspace(
    0.1, 2.0, h * w,
    dtype=np.float32
).reshape(h, w)

landmarks = np.array([
    [50, 40],
    [30, 30],
    [70, 30],
    [35, 55],
    [65, 55],
    [43, 45],
    [57, 45]
], dtype=np.float32)

view = ViewObservation(
    slot="front",
    frame_time_ms=None,
    original_rgb=np.zeros(
        (h, w, 3), dtype=np.uint8
    ),
    original_to_model_px=np.eye(
        3, dtype=np.float32
    ),
    face_mask=mask,
    landmarks_px=landmarks,
    landmark_valid=np.ones(
        7, dtype=np.bool_
    ),
    camera_k=np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float32),
    world_to_camera=np.eye(
        3, 4, dtype=np.float32
    ),
    world_points=points,
    point_confidence=confidence
)

dense = extract_dense_observation(
    view, config
)

anatomical = extract_landmark_observation(
    view
)

projected, depth = project_world(
    dense.points_world,
    view.camera_k,
    view.world_to_camera
)

reprojection_error = np.max(
    np.linalg.norm(
        projected - dense.pixels_model,
        axis=1
    )
)

landmark_projected, _ = project_world(
    anatomical.points_world,
    view.camera_k,
    view.world_to_camera
)

landmark_error = np.max(
    np.linalg.norm(
        landmark_projected - landmarks,
        axis=1
    )
)

corrupted = points.copy()

corrupted[15, 15] = np.nan
corrupted[15, 16, 2] = -1
corrupted[15, 17, 0] += 10

bad_view = replace(
    view,
    world_points=corrupted
)

filtered = extract_dense_observation(
    bad_view, config
)

missing_valid = view.landmark_valid.copy()

missing_valid[0] = False

missing = extract_landmark_observation(
    replace(
        view,
        landmark_valid=missing_valid
    )
)

checks = {
    "dense_points_generated":
        len(dense.points_world) > 0,

    "sampling_limit":
        len(dense.points_world) == 1000,

    "finite_dense_points":
        np.isfinite(dense.points_world).all(),

    "positive_depth":
        np.all(depth > 0),

    "reprojection_consistency":
        reprojection_error < 1e-4,

    "confidence_filter":
        dense.report["confident_points"]
        < dense.report["finite_points"],

    "seven_landmarks_recovered":
        anatomical.valid.sum() == 7,

    "landmark_support":
        np.all(anatomical.support >= 3),

    "landmark_projection_accuracy":
        landmark_error < 1.0,

    "nan_point_filtered":
        filtered.report["finite_points"]
        == dense.report["finite_points"] - 1,

    "negative_depth_filtered":
        filtered.report["positive_depth_points"]
        == dense.report["positive_depth_points"] - 2,

    "inconsistent_point_filtered":
        filtered.report["reprojection_consistent_points"]
        == dense.report["reprojection_consistent_points"] - 3,

    "missing_landmark_respected":
        not missing.valid[0]
        and missing.valid.sum() == 6
}

print("=" * 70)
print("DENSE AND LANDMARK OBSERVATION TEST")
print("=" * 70)

print("\n=== DENSE OBSERVATION ===")

for name, value in dense.report.items():
    print(name, ":", value)

print("\n=== LANDMARK OBSERVATION ===")

print("VALID:", anatomical.valid.tolist())
print("SUPPORT:", anatomical.support.tolist())
print("DENSE REPROJECTION ERROR:", reprojection_error)
print("LANDMARK PROJECTION ERROR:", landmark_error)

print("\n=== CORRUPTED OBSERVATION ===")

for name, value in filtered.report.items():
    print(name, ":", value)

print("\n=== VALIDATION ===")

for name, passed in checks.items():
    print(name, ":", "PASS" if passed else "FAIL")

print("\nCHECKS:", sum(checks.values()), "/", len(checks))

print(
    "TOTAL SECONDS:",
    round(time.perf_counter() - start, 4)
)

print(
    "RESULT:",
    "PASS" if all(checks.values()) else "FAIL"
)

print("=" * 70)

if not all(checks.values()):
    raise SystemExit(1)
