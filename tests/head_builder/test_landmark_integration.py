from dataclasses import fields, replace
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from backend.contracts import ViewObservation, VggtBundle
from backend.reconstruction.config import ReconstructionConfig
from backend.reconstruction.face_analysis import (
    MediaPipeFaceAnalyzer,
    CONTRACT_LANDMARK_MESH_IDS,
    FLAME_LANDMARK_MESH_IDS,
    MIRROR_LANDMARK_ORDER,
)
from backend.reconstruction.service import (
    VggtOmegaService,
    ReconstructionDiagnostics,
)
from backend.head_builder.landmarks import MEDIAPIPE_IDS


def test_landmark_integration():

    passed = 0

    def check(name, condition):
        nonlocal passed
        assert bool(condition), name
        passed += 1
        print(f"PASS | {name}")

    # Synthetic MediaPipe mesh with distinct coordinates.

    rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    mesh = np.zeros((478, 3), dtype=np.float32)

    mesh[:, 0] = 120 + np.arange(478) % 200
    mesh[:, 1] = 100 + np.arange(478) // 2

    mesh[33] = [180, 180, 0]
    mesh[263] = [280, 180, 0]

    analyzer = MediaPipeFaceAnalyzer.__new__(
        MediaPipeFaceAnalyzer
    )

    normal = analyzer._build(
        rgb, (mesh.copy(), 1), False
    )

    mirrored = analyzer._build(
        rgb, (mesh.copy(), 1), True
    )

    original_ids = list(CONTRACT_LANDMARK_MESH_IDS)
    flame_ids = list(FLAME_LANDMARK_MESH_IDS)

    check(
        "01 | FLAME ID agreement",
        FLAME_LANDMARK_MESH_IDS == MEDIAPIPE_IDS,
    )

    check(
        "02 | Original landmark selection",
        np.array_equal(
            normal.landmarks_px,
            mesh[original_ids, :2],
        ),
    )

    check(
        "03 | FLAME landmark selection",
        np.array_equal(
            normal.flame_landmarks_px,
            mesh[flame_ids, :2],
        ),
    )

    mirrored_ids = [
        flame_ids[i] for i in MIRROR_LANDMARK_ORDER
    ]

    expected_mirror = mesh[mirrored_ids, :2].copy()
    expected_mirror[:, 0] = 639 - expected_mirror[:, 0]

    check(
        "04 | Mirrored FLAME coordinates",
        np.allclose(
            mirrored.flame_landmarks_px,
            expected_mirror,
        ),
    )

    mirrored_original_ids = [
        original_ids[i] for i in MIRROR_LANDMARK_ORDER
    ]

    expected_original = mesh[
        mirrored_original_ids, :2
    ].copy()

    expected_original[:, 0] = (
        639 - expected_original[:, 0]
    )

    check(
        "05 | Original mirror behavior preserved",
        np.allclose(
            mirrored.landmarks_px,
            expected_original,
        ),
    )

    check(
        "06 | Anatomical right-left correction",
        np.allclose(
            mirrored.flame_landmarks_px[5],
            [639 - mesh[327, 0], mesh[327, 1]],
        ),
    )

    # Test the adapter without loading VGGT.

    service = VggtOmegaService.__new__(
        VggtOmegaService
    )

    service.config = ReconstructionConfig()

    transform = np.array(
        [
            [0.5, 0.0, 10.0],
            [0.0, 0.5, 5.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    h, w = 256, 256

    camera_k = np.array(
        [
            [300, 0, 128],
            [0, 300, 128],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )

    camera_rt = np.eye(
        4, dtype=np.float32
    )[:3].copy()

    world_points = np.ones(
        (h, w, 3), dtype=np.float32
    )

    confidence = np.ones(
        (h, w), dtype=np.float32
    )

    view = ViewObservation(
        slot="front",
        frame_time_ms=None,
        original_rgb=rgb,
        original_to_model_px=transform,
        face_mask=np.ones((h, w), dtype=bool),
        landmarks_px=np.zeros((7, 2), np.float32),
        landmark_valid=np.ones(7, dtype=bool),
        camera_k=camera_k,
        world_to_camera=camera_rt,
        world_points=world_points,
        point_confidence=confidence,
    )

    bundle = VggtBundle(
        reconstruction_id=str(uuid4()),
        views=(view,),
    )

    def adapt(face, source_bundle=bundle):

        diagnostics = ReconstructionDiagnostics(
            reconstruction_id=source_bundle.reconstruction_id,
            per_view={"front": {}},
        )

        prepared = [
            SimpleNamespace(slot="front", face=face)
        ]

        result = service._adapt_flame_landmarks(
            source_bundle,
            prepared,
            diagnostics,
        )

        return result, diagnostics

    adapted, diagnostics = adapt(normal)

    result = adapted.views[0]

    expected = (
        normal.flame_landmarks_px * 0.5
        + np.array([10, 5], dtype=np.float32)
    )

    check(
        "07 | Pixel coordinate transformation",
        np.allclose(result.landmarks_px, expected),
    )

    check(
        "08 | Frontal landmarks valid",
        result.landmark_valid.all(),
    )

    check(
        "09 | Output dtype and memory layout",
        result.landmarks_px.dtype == np.float32
        and result.landmark_valid.dtype == np.bool_
        and result.landmarks_px.flags.c_contiguous
        and result.landmark_valid.flags.c_contiguous,
    )

    unchanged = all(
        getattr(result, f.name) is getattr(view, f.name)
        for f in fields(ViewObservation)
        if f.name not in (
            "landmarks_px",
            "landmark_valid",
        )
    )

    check(
        "10 | All non-landmark fields preserved",
        unchanged,
    )

    check(
        "11 | Original bundle not modified",
        np.count_nonzero(view.landmarks_px) == 0
        and view.landmark_valid.all(),
    )

    check(
        "12 | Reconstruction ID preserved",
        adapted.reconstruction_id
        == bundle.reconstruction_id,
    )

    right, _ = adapt(
        replace(normal, yaw_deg=45.0)
    )

    check(
        "13 | Right turn far alar occlusion",
        not right.views[0].landmark_valid[5]
        and right.views[0].landmark_valid[6],
    )

    left, _ = adapt(
        replace(normal, yaw_deg=-45.0)
    )

    check(
        "14 | Left turn far alar occlusion",
        left.views[0].landmark_valid[5]
        and not left.views[0].landmark_valid[6],
    )

    profile, _ = adapt(
        replace(normal, yaw_deg=90.0)
    )

    check(
        "15 | Profile far-side occlusion",
        np.array_equal(
            profile.views[0].landmark_valid,
            [True, False, True, False, True, False, True],
        ),
    )

    bad_points = normal.flame_landmarks_px.copy()
    bad_points[0] = [-1000, -1000]
    bad_points[1] = [np.nan, np.nan]

    invalid, _ = adapt(
        replace(
            normal,
            flame_landmarks_px=bad_points,
        )
    )

    check(
        "16 | Invalid and out-of-bounds points",
        not invalid.views[0].landmark_valid[:2].any()
        and np.all(
            invalid.views[0].landmarks_px[:2] == 0
        ),
    )

    fallback, _ = adapt(
        replace(
            normal,
            source="segmentation",
            flame_landmarks_px=None,
        )
    )

    check(
        "17 | Segmentation fallback preserved",
        not fallback.views[0].landmark_valid.any()
        and np.all(fallback.views[0].landmarks_px == 0),
    )

    check(
        "18 | Diagnostic landmark IDs",
        diagnostics.per_view["front"]["flame_landmark_ids"]
        == list(MEDIAPIPE_IDS),
    )

    print("\n========== FINAL RESULT ==========")
    print(f"PASSED CHECKS: {passed}/18")
    print("RESULT: LANDMARK FUNCTIONAL TEST PASS")


if __name__ == "__main__":
    test_landmark_integration()
