import time

from pathlib import Path

from backend.head_builder.config import (
    HeadBuilderConfig
)

from backend.head_builder.builder import (
    HeadBuilder
)


ROOT = Path(__import__("os").environ.get("EHA_ROOT") or Path(__file__).resolve().parents[2])

config = HeadBuilderConfig(

    model_path=ROOT / (
        "models/flame/FLAME2023Open/"
        "flame2023_Open.pkl"
    ),

    embedding_path=ROOT / (
        "models/flame/"
        "mediapipe_landmark_embedding/"
        "mediapipe_landmark_embedding.npz"
    ),

    uv_atlas_path=ROOT / (
        "results/flame/28_uv_atlas/"
        "flame_uv_atlas.npz"
    )
)

start = time.perf_counter()

builder = HeadBuilder(config)

checks = {

    "flame_model":
        builder.model.template.shape
        == (5023, 3),

    "fitter_initialized":
        builder.fitter is not None,

    "quality_gate_initialized":
        builder.quality is not None,

    "nose_refiner_initialized":
        builder.refiner is not None,

    "uv_rasterizer_initialized":
        builder.rasterizer is not None,

    "texture_baker_initialized":
        builder.baker is not None,

    "glb_exporter_initialized":
        builder.exporter is not None,

    "shared_flame_model":
        all(
            module.model is builder.model
            for module in [
                builder.fitter,
                builder.quality,
                builder.refiner,
                builder.rasterizer,
                builder.baker,
                builder.exporter
            ]
        ),

    "public_build_method":
        callable(builder.build_glb),

    "diagnostic_build_method":
        callable(builder.build_with_report)
}

print("=" * 70)
print("HEAD BUILDER INITIALIZATION TEST")
print("=" * 70)

for name, passed in checks.items():

    print(
        name, ":",
        "PASS" if passed else "FAIL"
    )

print(
    "\nINITIALIZATION SECONDS:",
    round(
        builder.initialization_seconds,
        4
    )
)

print(
    "TOTAL SECONDS:",
    round(
        time.perf_counter() - start,
        4
    )
)

print(
    "CHECKS:",
    sum(checks.values()),
    "/",
    len(checks)
)

print(
    "RESULT:",
    "PASS" if all(checks.values())
    else "FAIL"
)

print("=" * 70)

if not all(checks.values()):
    raise SystemExit(1)
