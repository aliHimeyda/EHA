import time
from pathlib import Path

import numpy as np

from scipy.spatial.transform import Rotation

from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.flame_model import FlameModel
from backend.head_builder.landmarks import AnatomicalLandmarks
from backend.head_builder.robust_alignment import robust_similarity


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

source = AnatomicalLandmarks(model).template_points

scale = 4.2

rotation = Rotation.from_euler(
    "xyz",
    [12, -42, 6],
    degrees=True
).as_matrix()

translation = np.array([
    0.25, -0.15, 1.7
])

target = (
    scale * (source @ rotation.T)
    + translation
)

clean = robust_similarity(source, target)

corrupted = target.copy()

corrupted[0] += np.array([
    0.30, -0.20, 0.35
])

robust = robust_similarity(
    source,
    corrupted
)

valid = np.ones(7, dtype=bool)
valid[2] = False

missing_target = corrupted.copy()
missing_target[2] = np.nan

missing = robust_similarity(
    source,
    missing_target,
    valid=valid
)

rng = np.random.default_rng(42)

noisy_target = target + rng.normal(
    0,
    scale * 0.001,
    target.shape
)

noisy = robust_similarity(
    source,
    noisy_target
)

print("=" * 70)
print("ROBUST FLAME ALIGNMENT TEST")
print("=" * 70)

for name, result in [
    ("CLEAN", clean),
    ("CORRUPTED", robust),
    ("MISSING AND CORRUPTED", missing),
    ("NOISY", noisy)
]:

    print("\n===", name, "===")

    print("INLIERS:", result.inliers.tolist())

    print("INLIER COUNT:", int(result.inliers.sum()))

    print("SCALE:", result.transform.scale)

    print(
        "RMSE NOMINAL MM:",
        result.rmse_m * 1000
    )

    print(
        "RESIDUALS NOMINAL MM:",
        np.round(
            result.residuals_m * 1000, 4
        ).tolist()
    )

checks = {
    "clean_all_inliers":
        clean.inliers.sum() == 7,

    "clean_scale_recovery":
        abs(clean.transform.scale - scale) < 1e-8,

    "clean_rotation_recovery":
        np.allclose(
            clean.transform.rotation,
            rotation,
            atol=1e-8
        ),

    "clean_translation_recovery":
        np.allclose(
            clean.transform.translation,
            translation,
            atol=1e-8
        ),

    "corrupted_nose_rejected":
        not robust.inliers[0],

    "remaining_six_preserved":
        robust.inliers.sum() == 6,

    "robust_scale_recovery":
        abs(robust.transform.scale - scale) < 1e-8,

    "robust_rotation_recovery":
        np.allclose(
            robust.transform.rotation,
            rotation,
            atol=1e-8
        ),

    "robust_alignment_accuracy":
        robust.rmse_m < 1e-8,

    "missing_landmark_ignored":
        not missing.inliers[2],

    "missing_case_five_inliers":
        missing.inliers.sum() == 5,

    "missing_alignment_accuracy":
        missing.rmse_m < 1e-8,

    "noisy_landmarks_supported":
        noisy.inliers.sum() == 7,

    "noisy_alignment_accuracy":
        noisy.rmse_m < 0.003
}

try:

    robust_similarity(
        source,
        target,
        valid=np.array([
            True, True, False,
            False, False, False, False
        ])
    )

    checks["insufficient_points_rejected"] = False

except ValueError:

    checks["insufficient_points_rejected"] = True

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
