from dataclasses import replace
from uuid import uuid4

import numpy as np

from backend.contracts import (
    ViewObservation,
    VggtBundle,
    PipelineError
)

from backend.head_builder.validation import (
    validate_bundle
)


def make_view(slot):

    h, w = 64, 64

    points = np.zeros(
        (h, w, 3), dtype=np.float32
    )

    points[:, :, 2] = 1.0

    return ViewObservation(
        slot=slot,
        frame_time_ms=None,
        original_rgb=np.zeros(
            (h, w, 3), dtype=np.uint8
        ),
        original_to_model_px=np.eye(
            3, dtype=np.float32
        ),
        face_mask=np.ones(
            (h, w), dtype=np.bool_
        ),
        landmarks_px=np.array([
            [32, 32],
            [20, 24],
            [44, 24],
            [24, 45],
            [40, 45],
            [27, 35],
            [37, 35]
        ], dtype=np.float32),
        landmark_valid=np.ones(
            7, dtype=np.bool_
        ),
        camera_k=np.array([
            [80, 0, 32],
            [0, 80, 32],
            [0, 0, 1]
        ], dtype=np.float32),
        world_to_camera=np.eye(
            3, 4, dtype=np.float32
        ),
        world_points=points,
        point_confidence=np.ones(
            (h, w), dtype=np.float32
        )
    )


bundle = VggtBundle(
    reconstruction_id=str(uuid4()),
    views=tuple(
        make_view(slot)
        for slot in (
            "front", "right_45", "left_45"
        )
    )
)

print("=" * 65)
print("VGGT BUNDLE VALIDATION TEST")
print("=" * 65)

report = validate_bundle(bundle)

for row in report:
    print(row)

checks = {
    "valid_bundle": len(report) == 3
}


def expect_failure(name, candidate):

    try:
        validate_bundle(candidate)
        checks[name] = False

    except PipelineError:
        checks[name] = True


def modify_front(**changes):

    return replace(
        bundle,
        views=(
            replace(bundle.views[0], **changes),
            *bundle.views[1:]
        )
    )


expect_failure(
    "missing_required_view",
    replace(bundle, views=bundle.views[:2])
)

expect_failure(
    "wrong_landmark_shape",
    modify_front(
        landmarks_px=np.zeros(
            (478, 2), dtype=np.float32
        )
    )
)

expect_failure(
    "wrong_camera_shape",
    modify_front(
        world_to_camera=np.eye(
            4, dtype=np.float32
        )
    )
)

expect_failure(
    "empty_face_mask",
    modify_front(
        face_mask=np.zeros(
            (64, 64), dtype=np.bool_
        )
    )
)

expect_failure(
    "singular_pixel_transform",
    modify_front(
        original_to_model_px=np.zeros(
            (3, 3), dtype=np.float32
        )
    )
)

expect_failure(
    "invalid_point_dtype",
    modify_front(
        world_points=np.zeros(
            (64, 64, 3), dtype=np.float64
        )
    )
)

expect_failure(
    "all_points_invalid",
    modify_front(
        world_points=np.full(
            (64, 64, 3),
            np.nan,
            dtype=np.float32
        )
    )
)

points = bundle.views[0].world_points.copy()
points[0, 0] = np.nan

partial = modify_front(world_points=points)

checks["partial_invalid_points_allowed"] = (
    validate_bundle(partial)[0][
        "usable_3d_points"
    ] == 4095
)

print("\n=== VALIDATION ===")

for name, passed in checks.items():

    print(
        name,
        ":",
        "PASS" if passed else "FAIL"
    )

print(
    "CHECKS:",
    sum(checks.values()),
    "/",
    len(checks)
)

print(
    "RESULT:",
    "PASS" if all(checks.values()) else "FAIL"
)

if not all(checks.values()):
    raise SystemExit(1)
