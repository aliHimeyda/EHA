import time
from pathlib import Path

import numpy as np

from scipy.spatial.transform import Rotation

from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.flame_model import FlameModel
from backend.head_builder.landmarks import (
    AnatomicalLandmarks,
    LANDMARK_NAMES
)
from backend.head_builder.alignment import (
    estimate_similarity
)


ROOT = Path(__import__("os").environ.get("EHA_ROOT") or Path(__file__).resolve().parents[2])

config = HeadBuilderConfig(
    model_path=ROOT / (
        "models/flame/FLAME2023Open/flame2023_Open.pkl"
    ),
    embedding_path=ROOT / (
        "models/flame/mediapipe_landmark_embedding/"
        "mediapipe_landmark_embedding.npz"
    ),
    uv_atlas_path=ROOT / (
        "results/flame/28_uv_atlas/flame_uv_atlas.npz"
    )
)

start = time.perf_counter()

model = FlameModel(config)
landmarks = AnatomicalLandmarks(model)

source = landmarks.template_points

print("=" * 70)
print("LANDMARK AND SIMILARITY ALIGNMENT TEST")
print("=" * 70)

for name, point in zip(
    LANDMARK_NAMES, source
):
    print(
        name,
        np.round(point * 1000, 3).tolist()
    )

rng = np.random.default_rng(42)

beta = rng.normal(
    0, 0.5,
    config.shape_components
)

vertices = model.vertices_from_shape(beta)

direct = landmarks.evaluate(vertices)
fast = landmarks.from_shape(beta)

landmark_error = np.max(
    np.linalg.norm(direct - fast, axis=1)
)

true_scale = 3.7

true_rotation = Rotation.from_euler(
    "xyz",
    [15, -35, 8],
    degrees=True
).as_matrix()

true_translation = np.array([
    0.35, -0.18, 1.8
])

target = (
    true_scale * (source @ true_rotation.T)
    + true_translation
)

transform = estimate_similarity(
    source,
    target
)

predicted = transform.apply(source)

alignment_rmse = np.sqrt(
    np.mean(
        np.sum(
            (predicted - target) ** 2,
            axis=1
        )
    )
)

inverse_error = np.max(
    np.abs(
        transform.inverse(target) - source
    )
)

rw = Rotation.from_euler(
    "xyz",
    [5, 20, -3],
    degrees=True
).as_matrix()

tw = np.array([0.1, 0.2, 1.5])

camera = np.column_stack((rw, tw))

head_camera = transform.head_to_camera(
    camera
)

world_camera_points = (
    target @ rw.T + tw
)

head_camera_points = (
    source @ head_camera[:, :3].T
    + head_camera[:, 3]
)

projection_a = (
    world_camera_points[:, :2]
    / world_camera_points[:, 2:3]
)

projection_b = (
    head_camera_points[:, :2]
    / head_camera_points[:, 2:3]
)

projection_error = np.max(
    np.abs(projection_a - projection_b)
)

checks = {
    "seven_landmarks":
        source.shape == (7, 3),

    "finite_landmarks":
        np.isfinite(source).all(),

    "nose_tip_position":
        np.linalg.norm(
            source[0] - model.template[3564]
        ) < 0.001,

    "anatomical_left_right":
        bool(
            source[1, 0] < source[2, 0]
            and source[3, 0] < source[4, 0]
            and source[5, 0] < source[6, 0]
        ),

    "fast_landmark_equivalence":
        landmark_error < 1e-6,

    "scale_recovery":
        abs(transform.scale - true_scale) < 1e-8,

    "rotation_recovery":
        np.allclose(
            transform.rotation,
            true_rotation,
            atol=1e-8
        ),

    "translation_recovery":
        np.allclose(
            transform.translation,
            true_translation,
            atol=1e-8
        ),

    "proper_rotation":
        np.isclose(
            np.linalg.det(transform.rotation),
            1.0
        ),

    "alignment_accuracy":
        alignment_rmse < 1e-8,

    "inverse_transform":
        inverse_error < 1e-8,

    "camera_projection_consistency":
        projection_error < 1e-6
}

try:
    estimate_similarity(
        np.zeros((3, 3)),
        np.zeros((3, 3))
    )
    checks["degenerate_points_rejected"] = False

except ValueError:
    checks["degenerate_points_rejected"] = True

print("\n=== ALIGNMENT METRICS ===")

print("TRUE SCALE:", true_scale)
print("RECOVERED SCALE:", transform.scale)
print("ROTATION DET:", np.linalg.det(transform.rotation))
print("ALIGNMENT RMSE:", alignment_rmse)
print("INVERSE ERROR:", inverse_error)
print("FAST LANDMARK ERROR:", landmark_error)
print("PROJECTION ERROR:", projection_error)

print("\n=== VALIDATION ===")

for name, passed in checks.items():
    print(
        name,
        ":",
        "PASS" if passed else "FAIL"
    )

print(
    "\nCHECKS:",
    sum(checks.values()),
    "/",
    len(checks)
)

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
