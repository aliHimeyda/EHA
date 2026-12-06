import json
import time

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from PIL import Image

from scipy.spatial.transform import Rotation

from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.flame_model import FlameModel
from backend.head_builder.uv_rasterizer import UVRasterizer
from backend.head_builder.texture import (
    TextureBaker,
    rasterize_depth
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

rasterizer = UVRasterizer(model)

baker = TextureBaker(
    model,
    rasterizer
)

size = 768

k = np.array([
    [950, 0, size / 2],
    [0, 950, size / 2],
    [0, 0, 1]
], dtype=np.float32)

views = []

base_rotation = np.diag([
    1.0, -1.0, -1.0
])

for slot, angle, color in [
    ("front", 0, [220, 165, 135]),
    ("right_45", -45, [190, 140, 120]),
    ("left_45", 45, [235, 185, 155])
]:

    yaw = Rotation.from_euler(
        "y",
        angle,
        degrees=True
    ).as_matrix()

    rotation = (
        base_rotation @ yaw
    ).astype(np.float32)

    translation = np.array([
        0.0, 0.0, 0.60
    ], dtype=np.float32)

    extrinsic = np.column_stack([
        rotation,
        translation
    ])

    camera_vertices = (
        model.template @ rotation.T
        + translation
    )

    depth = rasterize_depth(
        camera_vertices,
        model.faces,
        k,
        size,
        size
    )

    mask = np.isfinite(depth)

    rgb = np.zeros(
        (size, size, 3),
        dtype=np.uint8
    )

    rgb[:] = [0, 255, 0]

    rgb[mask] = color

    view = SimpleNamespace(
        slot=slot,
        camera_k=k,
        face_mask=mask,
        original_rgb=rgb,
        original_to_model_px=np.eye(
            3, dtype=np.float32
        )
    )

    views.append(
        SimpleNamespace(
            view=view,
            head_to_camera=extrinsic
        )
    )

bake_start = time.perf_counter()

result = baker.bake(
    model.template,
    tuple(views)
)

bake_seconds = (
    time.perf_counter() - bake_start
)

out = ROOT / "results/flame/58_texture_baking"

out.mkdir(
    parents=True,
    exist_ok=True
)

Image.fromarray(result.image).save(
    out / "58_fused_texture.png"
)

Image.fromarray(
    result.observed_mask.astype(np.uint8)
    * 255
).save(
    out / "58_observed_mask.png"
)

observed_colors = result.image[
    result.observed_mask
]

unique_colors = len(
    np.unique(
        observed_colors,
        axis=0
    )
)

green_contamination = int(
    np.sum(
        (
            observed_colors[:, 1]
            > observed_colors[:, 0]
        )
        | (
            observed_colors[:, 1]
            > 200
        )
    )
)

surface = rasterizer.surface

points = rasterizer.evaluate(
    model.template
)

surface_observed = result.observed_mask[
    surface.pixel_y,
    surface.pixel_x
]

tip = model.template[3564]

nose_region = (
    np.linalg.norm(
        points - tip,
        axis=1
    ) < 0.020
)

nose_coverage = float(
    surface_observed[nose_region].mean()
    * 100
)

checks = {
    "texture_shape":
        result.image.shape == (
            2048, 2048, 3
        ),

    "texture_dtype":
        result.image.dtype == np.uint8,

    "observed_pixels":
        result.observed_mask.any(),

    "three_views":
        len(result.report["views"]) == 3,

    "all_views_contribute":
        all(
            v["visible_texels"] > 0
            for v in result.report["views"]
        ),

    "background_excluded":
        green_contamination == 0,

    "multi_view_color_variation":
        unique_colors > 3,

    "reasonable_surface_coverage":
        result.report[
            "observed_coverage_percent"
        ] > 25,

    "nose_coverage":
        nose_coverage > 70,

    "inferred_regions_reported":
        result.report["inferred_texels"] > 0,

    "padding_generated":
        result.report["padding_pixels"] > 0,

    "coverage_accounting":
        (
            result.report["observed_texels"]
            + result.report["inferred_texels"]
        ) == result.report["atlas_texels"]
}

print("=" * 70)
print("MULTI-VIEW TEXTURE BAKING TEST")
print("=" * 70)

print("\n=== TEXTURE REPORT ===")

for key, value in result.report.items():

    if key != "views":
        print(key, ":", value)

print("\n=== PER-VIEW REPORT ===")

for view in result.report["views"]:
    print(view)

print(
    "\nNOSE COVERAGE PERCENT:",
    nose_coverage
)

print(
    "UNIQUE OBSERVED COLORS:",
    unique_colors
)

print(
    "GREEN BACKGROUND CONTAMINATION:",
    green_contamination
)

print(
    "BAKING SECONDS:",
    round(bake_seconds, 4)
)

print("\n=== VALIDATION ===")

for name, passed in checks.items():

    print(
        name, ":",
        "PASS" if passed else "FAIL"
    )

report = {
    **result.report,
    "nose_coverage_percent": nose_coverage,
    "unique_observed_colors": unique_colors,
    "background_contamination":
        green_contamination,
    "checks": {
        k: bool(v)
        for k, v in checks.items()
    }
}

(out / "58_texture_report.json").write_text(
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

print("REPORT:", out / "58_texture_report.json")

print("=" * 70)

if not all(checks.values()):
    raise SystemExit(1)
