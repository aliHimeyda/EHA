import json
import time

from pathlib import Path

import numpy as np

from PIL import Image

from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.flame_model import FlameModel
from backend.head_builder.uv_rasterizer import UVRasterizer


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

raster_start = time.perf_counter()

rasterizer = UVRasterizer(model)

raster_seconds = (
    time.perf_counter() - raster_start
)

surface = rasterizer.surface

evaluate_start = time.perf_counter()

points = rasterizer.evaluate(
    model.template
)

evaluate_seconds = (
    time.perf_counter() - evaluate_start
)

size = config.texture_resolution

coverage = len(points) / (size * size)

bary_error = np.max(
    np.abs(
        surface.barycentric.sum(axis=1)
        - 1.0
    )
)

texture = np.zeros(
    (size, size, 3),
    dtype=np.uint8
)

minimum = model.template.min(axis=0)

maximum = model.template.max(axis=0)

colors = np.clip(
    (points - minimum)
    / (maximum - minimum),
    0,
    1
)

texture[
    surface.pixel_y,
    surface.pixel_x
] = (
    colors * 255
).astype(np.uint8)

out = ROOT / "results/flame/56_uv_rasterization"

out.mkdir(
    parents=True,
    exist_ok=True
)

Image.fromarray(texture).save(
    out / "56_surface_coordinates.png"
)

mask = np.zeros(
    (size, size),
    dtype=np.uint8
)

mask[
    surface.pixel_y,
    surface.pixel_x
] = 255

Image.fromarray(mask).save(
    out / "56_uv_coverage.png"
)

beta = np.zeros(
    config.shape_components
)

beta[0] = 1.0

changed = rasterizer.evaluate(
    model.vertices_from_shape(beta)
)

checks = {
    "texture_resolution":
        size == 2048,

    "valid_surface_points":
        len(points) > 0,

    "finite_surface_points":
        np.isfinite(points).all(),

    "valid_template_vertex_ids":
        surface.vertex_ids.min() >= 0
        and surface.vertex_ids.max() < 5023,

    "barycentric_sum":
        bary_error < 1e-6,

    "barycentric_range":
        surface.barycentric.min() >= -1e-6
        and surface.barycentric.max() <= 1.000001,

    "valid_pixel_coordinates":
        surface.pixel_x.min() >= 0
        and surface.pixel_y.min() >= 0
        and surface.pixel_x.max() < size
        and surface.pixel_y.max() < size,

    "no_interior_uv_overlap":
        rasterizer.overlap_count == 0,

    "surface_changes_with_geometry":
        np.max(
            np.abs(changed - points)
        ) > 1e-5,

    "coverage_mask_consistent":
        np.count_nonzero(mask) == len(points)
}

print("=" * 70)
print("UV SURFACE RASTERIZATION TEST")
print("=" * 70)

print("TEXTURE RESOLUTION:", size, "x", size)

print("RENDER VERTICES:", len(rasterizer.mapping))

print("RENDER FACES:", len(rasterizer.faces))

print("VALID UV PIXELS:", len(points))

print(
    "ATLAS COVERAGE PERCENT:",
    round(coverage * 100, 4)
)

print(
    "INTERIOR OVERLAP PIXELS:",
    rasterizer.overlap_count
)

print("BARYCENTRIC ERROR:", bary_error)

print(
    "RASTERIZATION SECONDS:",
    round(raster_seconds, 4)
)

print(
    "SURFACE EVALUATION SECONDS:",
    round(evaluate_seconds, 4)
)

print("\n=== VALIDATION ===")

for key, passed in checks.items():

    print(
        key, ":",
        "PASS" if passed else "FAIL"
    )

report = {
    "resolution": size,
    "valid_uv_pixels": len(points),
    "coverage_percent": float(coverage * 100),
    "overlap_pixels": rasterizer.overlap_count,
    "barycentric_error": float(bary_error),
    "rasterization_seconds": raster_seconds,
    "surface_evaluation_seconds": evaluate_seconds,
    "checks": {
        k: bool(v) for k, v in checks.items()
    }
}

(out / "56_uv_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(
    "\nCHECKS:",
    sum(bool(v) for v in checks.values()),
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

print("REPORT:", out / "56_uv_report.json")

print("=" * 70)

if not all(checks.values()):
    raise SystemExit(1)
