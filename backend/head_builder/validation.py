from uuid import UUID

import numpy as np

from backend.contracts import VggtBundle, PipelineError


PHOTO_ORDER = (
    "front",
    "right_45",
    "left_45",
    "right_90",
    "left_90"
)

REQUIRED_SLOTS = PHOTO_ORDER[:3]


def fail(message, field=None):

    raise PipelineError(
        "INSUFFICIENT_GEOMETRY",
        message,
        field
    )


def check_array(
    name, array, dtype, shape, slot,
    finite=True
):

    if not isinstance(array, np.ndarray):
        fail(f"{name}: NumPy array required", slot)

    if array.dtype != np.dtype(dtype):
        fail(f"{name}: invalid dtype", slot)

    if array.shape != shape:
        fail(
            f"{name}: expected {shape}, "
            f"received {array.shape}",
            slot
        )

    if not array.flags.c_contiguous:
        fail(f"{name}: C-contiguous required", slot)

    if finite and not np.isfinite(array).all():
        fail(f"{name}: non-finite values", slot)


def validate_bundle(bundle: VggtBundle):

    if not isinstance(bundle, VggtBundle):
        fail("Invalid VggtBundle")

    try:
        if str(UUID(bundle.reconstruction_id)) != (
            bundle.reconstruction_id
        ):
            fail("Invalid reconstruction UUID")
    except (ValueError, TypeError, AttributeError):
        fail("Invalid reconstruction UUID")

    if not isinstance(bundle.views, tuple):
        fail("Views must be a tuple")

    slots = tuple(v.slot for v in bundle.views)

    if slots[:3] != REQUIRED_SLOTS:
        fail("Required photo slots are missing or unordered")

    photos = tuple(s for s in slots if s != "video")

    expected = tuple(
        s for s in PHOTO_ORDER if s in photos
    )

    if photos != expected:
        fail("Invalid photo order or duplicate photo")

    if slots != photos + ("video",) * (
        len(slots) - len(photos)
    ):
        fail("Video frames must follow photos")

    previous_time = -1

    report = []

    for view in bundle.views:

        slot = view.slot

        if slot == "video":

            t = view.frame_time_ms

            if (
                not isinstance(t, int)
                or t < 0
                or t <= previous_time
            ):
                fail("Invalid video frame time", slot)

            previous_time = t

        elif view.frame_time_ms is not None:
            fail("Photo frame time must be None", slot)

        rgb = view.original_rgb

        if not isinstance(rgb, np.ndarray):
            fail("Invalid RGB image", slot)

        if rgb.ndim != 3 or rgb.shape[2] != 3:
            fail("Invalid RGB image shape", slot)

        ho, wo = rgb.shape[:2]

        if min(ho, wo) < 1:
            fail("Empty RGB image", slot)

        check_array(
            "original_rgb", rgb,
            np.uint8, (ho, wo, 3), slot
        )

        mask = view.face_mask

        if (
            not isinstance(mask, np.ndarray)
            or mask.ndim != 2
        ):
            fail("Invalid face mask", slot)

        h, w = mask.shape

        check_array(
            "face_mask", mask,
            np.bool_, (h, w), slot
        )

        if not mask.any():
            fail("Empty face mask", slot)

        check_array(
            "original_to_model_px",
            view.original_to_model_px,
            np.float32, (3, 3), slot
        )

        check_array(
            "camera_k", view.camera_k,
            np.float32, (3, 3), slot
        )

        check_array(
            "world_to_camera",
            view.world_to_camera,
            np.float32, (3, 4), slot
        )

        check_array(
            "landmarks_px",
            view.landmarks_px,
            np.float32, (7, 2), slot
        )

        check_array(
            "landmark_valid",
            view.landmark_valid,
            np.bool_, (7,), slot
        )

        check_array(
            "world_points",
            view.world_points,
            np.float32, (h, w, 3), slot,
            finite=False
        )

        check_array(
            "point_confidence",
            view.point_confidence,
            np.float32, (h, w), slot,
            finite=False
        )

        transform = view.original_to_model_px

        if np.linalg.matrix_rank(transform) != 3:
            fail("Singular pixel transform", slot)

        k = view.camera_k

        if (
            k[0, 0] <= 0
            or k[1, 1] <= 0
            or not np.allclose(
                k[2], [0, 0, 1], atol=1e-5
            )
        ):
            fail("Invalid camera intrinsics", slot)

        rotation = view.world_to_camera[:, :3]

        if not np.allclose(
            rotation.T @ rotation,
            np.eye(3),
            atol=1e-3
        ):
            fail("Invalid camera rotation", slot)

        if not np.isclose(
            np.linalg.det(rotation),
            1.0,
            atol=1e-3
        ):
            fail("Invalid rotation determinant", slot)

        valid = view.landmark_valid
        landmarks = view.landmarks_px

        if not np.all(landmarks[~valid] == 0):
            fail("Invalid landmark placeholder", slot)

        xy = landmarks[valid]

        if len(xy):

            if (
                np.any(xy[:, 0] < 0)
                or np.any(xy[:, 0] >= w)
                or np.any(xy[:, 1] < 0)
                or np.any(xy[:, 1] >= h)
            ):
                fail("Landmark outside model image", slot)

        usable = (
            mask
            & np.isfinite(
                view.world_points
            ).all(axis=2)
            & np.isfinite(
                view.point_confidence
            )
        )

        if not usable.any():
            fail("No usable 3D face points", slot)

        report.append({
            "slot": slot,
            "model_size": [h, w],
            "original_size": [ho, wo],
            "valid_landmarks": int(valid.sum()),
            "face_pixels": int(mask.sum()),
            "usable_3d_points": int(usable.sum())
        })

    return report
