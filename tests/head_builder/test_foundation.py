import time
from pathlib import Path

import numpy as np

from backend.contracts import VggtBundle
from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.flame_model import FlameModel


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

load_seconds = time.perf_counter() - start

beta_zero = np.zeros(
    config.shape_components,
    dtype=np.float32
)

neutral = model.vertices_from_shape(beta_zero)

beta_test = beta_zero.copy()
beta_test[0] = 1.0

personalized = model.vertices_from_shape(beta_test)

displacement = np.linalg.norm(
    personalized - neutral,
    axis=1
)

checks = {
    "template_count":
        neutral.shape == (5023, 3),

    "triangle_count":
        model.faces.shape == (9976, 3),

    "shape_basis":
        model.shapedirs.shape == (5023, 3, 50),

    "zero_shape_matches_template":
        np.array_equal(neutral, model.template),

    "shape_parameter_changes_geometry":
        displacement.max() > 0,

    "finite_personalized_vertices":
        np.isfinite(personalized).all(),

    "template_unchanged":
        np.array_equal(neutral, model.template),

    "embedding_exists":
        config.embedding_path.is_file(),

    "uv_atlas_exists":
        config.uv_atlas_path.is_file()
}

print("=" * 65)
print("HEAD BUILDER FOUNDATION TEST")
print("=" * 65)

print("TEMPLATE:", model.template.shape)
print("FACES:", model.faces.shape)
print("SHAPE BASIS:", model.shapedirs.shape)
print("LOAD SECONDS:", round(load_seconds, 4))

print(
    "MAX NOMINAL DISPLACEMENT MM:",
    round(float(displacement.max()) * 1000, 4)
)

print("\n=== VALIDATION ===")

for name, passed in checks.items():
    print(name, ":", "PASS" if passed else "FAIL")

print("\nCHECKS:", sum(checks.values()), "/", len(checks))
print("RESULT:", "PASS" if all(checks.values()) else "FAIL")
print("=" * 65)

if not all(checks.values()):
    raise SystemExit(1)
