import json
import time
import uuid
import io

from pathlib import Path
from dataclasses import replace

import numpy as np

from scipy.spatial.transform import Rotation
from pygltflib import GLTF2
from PIL import Image

from backend.contracts import (
    ViewObservation,
    VggtBundle,
    PipelineError
)

from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.builder import HeadBuilder
from backend.head_builder.texture import rasterize_depth


ROOT = Path(__import__("os").environ.get("EHA_ROOT") or Path(__file__).resolve().parents[2])

config = HeadBuilderConfig(
    model_path=ROOT / (
        "models/flame/FLAME2023Open/"
        "flame2023_Open.pkl"
    ),
    embedding_path=ROOT / (
        "models/flame/mediapipe_landmark_embedding/"
        "mediapipe_landmark_embedding.npz"
    ),
    uv_atlas_path=ROOT / (
        "results/flame/28_uv_atlas/"
        "flame_uv_atlas.npz"
    )
)

builder = HeadBuilder(config)

model = builder.model

beta = np.zeros(
    config.shape_components,
    dtype=np.float64
)

beta[:6] = [
    1.2, -0.9, 0.7,
    -0.5, 0.8, -0.4
]

target = model.vertices_from_shape(beta)

landmarks = builder.fitter.landmarks.evaluate(
    target
)

H = W = 640

K = np.array([
    [1100, 0, W / 2],
    [0, 1100, H / 2],
    [0, 0, 1]
], dtype=np.float32)


def make_view(slot, yaw):

    rotation = (
        Rotation.from_euler(
            "x", 180, degrees=True
        ).as_matrix()
        @ Rotation.from_euler(
            "y", yaw, degrees=True
        ).as_matrix()
    )

    translation = np.array([
        0.0, 0.0, 0.60
    ])

    camera = np.ascontiguousarray(
        np.column_stack([
            rotation,
            translation
        ]),
        dtype=np.float32
    )

    camera_vertices = (
        target @ rotation.T
        + translation
    )

    depth = rasterize_depth(
        camera_vertices,
        model.faces,
        K,
        H,
        W
    )

    mask = (
        np.isfinite(depth)
        & (depth > 0)
    )

    yy, xx = np.indices((H, W))

    world = np.full(
        (H, W, 3),
        np.nan,
        dtype=np.float32
    )

    z = depth[mask]

    camera_points = np.column_stack([
        (xx[mask] - K[0, 2]) * z / K[0, 0],
        (yy[mask] - K[1, 2]) * z / K[1, 1],
        z
    ])

    world[mask] = (
        (camera_points - translation)
        @ rotation
    )

    confidence = mask.astype(np.float32)

    lm_camera = (
        landmarks @ rotation.T
        + translation
    )

    projected = lm_camera @ K.T

    pixels = (
        projected[:, :2]
        / projected[:, 2:3]
    ).astype(np.float32)

    valid = np.ones(
        7, dtype=np.bool_
    )

    for i, pixel in enumerate(pixels):

        x, y = np.rint(pixel).astype(int)

        if not (
            2 <= x < W - 2
            and 2 <= y < H - 2
        ):
            valid[i] = False

        elif not mask[y, x]:
            valid[i] = False

        elif abs(
            float(depth[y, x])
            - lm_camera[i, 2]
        ) > 0.012:
            valid[i] = False

        if not valid[i]:
            pixels[i] = 0

    # Synthetic diagnostic texture.
    # Color is defined in head coordinates
    # so different views share the same pattern.

    rgb = np.full(
        (H, W, 3),
        35,
        dtype=np.uint8
    )

    p = world[mask]

    pattern = (
        0.5 + 0.5 * np.sin(
            p[:, 0] * 180
        ) * np.cos(
            p[:, 1] * 180
        )
    )

    colors = np.column_stack([
        170 + 55 * pattern,
        115 + 45 * pattern,
        90 + 35 * pattern
    ])

    rgb[mask] = np.clip(
        colors, 0, 255
    ).astype(np.uint8)

    print(
        "VIEW:", slot,
        "| FACE PIXELS:", int(mask.sum()),
        "| VALID LANDMARKS:", int(valid.sum())
    )

    return ViewObservation(
        slot=slot,
        frame_time_ms=None,
        original_rgb=np.ascontiguousarray(rgb),
        original_to_model_px=np.eye(
            3, dtype=np.float32
        ),
        face_mask=np.ascontiguousarray(mask),
        landmarks_px=np.ascontiguousarray(pixels),
        landmark_valid=np.ascontiguousarray(valid),
        camera_k=K.copy(),
        world_to_camera=camera,
        world_points=world,
        point_confidence=confidence
    )


bundle = VggtBundle(
    reconstruction_id=str(uuid.uuid4()),
    views=tuple(
        make_view(slot, angle)
        for slot, angle in [
            ("front", 0),
            ("right_45", -45),
            ("left_45", 45)
        ]
    )
)

out = ROOT / "results/flame/65_end_to_end"

out.mkdir(
    parents=True,
    exist_ok=True
)

for view in bundle.views:

    Image.fromarray(
        view.original_rgb
    ).save(
        out / f"input_{view.slot}.png"
    )

print("\nSTARTING END-TO-END BUILD")

start = time.perf_counter()

result = builder.build_with_report(
    bundle
)

elapsed = time.perf_counter() - start

path = out / "65_personalized_head.glb"

path.write_bytes(
    result.glb_bytes
)

gltf = GLTF2().load(str(path))

primitive = gltf.meshes[0].primitives[0]

metadata = gltf.nodes[0].extras[
    "nose_editor"
]

binary = gltf.binary_blob()

position_accessor = gltf.accessors[
    primitive.attributes.POSITION
]

position_view = gltf.bufferViews[
    position_accessor.bufferView
]

offset = (
    (position_view.byteOffset or 0)
    + (position_accessor.byteOffset or 0)
)

positions = np.frombuffer(
    binary,
    dtype="<f4",
    count=position_accessor.count * 3,
    offset=offset
).reshape(-1, 3)

mapping = np.asarray(
    metadata["render_to_template"],
    dtype=np.int64
)

reconstructed = np.zeros_like(target)

reconstructed[mapping] = positions

image_view = gltf.bufferViews[
    gltf.images[0].bufferView
]

image_offset = image_view.byteOffset or 0

texture_bytes = binary[
    image_offset:
    image_offset + image_view.byteLength
]

texture = Image.open(
    io.BytesIO(texture_bytes)
).convert("RGB")

texture.save(
    out / "65_final_texture.png"
)


def rmse(a, b):

    return float(
        np.sqrt(
            np.mean(
                np.sum((a - b)**2, axis=1)
            )
        ) * 1000
    )


initial_error = rmse(
    model.template,
    target
)

final_error = rmse(
    reconstructed,
    target
)

nose_ids = builder.refiner.roi_ids

nose_initial = rmse(
    model.template[nose_ids],
    target[nose_ids]
)

nose_final = rmse(
    reconstructed[nose_ids],
    target[nose_ids]
)

checks = {
    "valid_glb":
        result.glb_bytes[:4] == b"glTF",

    "head_node":
        gltf.nodes[0].name == "Head",

    "single_primitive":
        len(gltf.meshes[0].primitives) == 1,

    "all_template_vertices_mapped":
        np.array_equal(
            np.unique(mapping),
            np.arange(5023)
        ),

    "finite_geometry":
        np.isfinite(positions).all(),

    "embedded_texture":
        gltf.images[0].bufferView is not None,

    "texture_resolution":
        texture.size == (
            config.texture_resolution,
            config.texture_resolution
        ),

    "reconstruction_id":
        metadata["reconstruction_id"]
        == bundle.reconstruction_id,

    "topology_id":
        metadata["topology_id"]
        == config.topology_id,

    "personalized_geometry":
        rmse(
            reconstructed,
            model.template
        ) > 0.001,

    "final_quality":
        result.report["final_quality"]["passed"]
}

try:

    builder.build_glb(
        replace(
            bundle,
            views=bundle.views[:1]
        )
    )

    checks["invalid_bundle_rejected"] = False

except PipelineError:

    checks["invalid_bundle_rejected"] = True


print("\n" + "=" * 70)
print("HEAD BUILDER END-TO-END TEST")
print("=" * 70)

for key, value in checks.items():

    print(
        key, ":",
        "PASS" if value else "FAIL"
    )

print("\n=== GEOMETRY METRICS ===")

print(
    "INITIAL GLOBAL RMSE MM:",
    round(initial_error, 4)
)

print(
    "FINAL GLOBAL RMSE MM:",
    round(final_error, 4)
)

print(
    "INITIAL NOSE RMSE MM:",
    round(nose_initial, 4)
)

print(
    "FINAL NOSE RMSE MM:",
    round(nose_final, 4)
)

print("\n=== STAGE TIMINGS ===")

for key, value in result.report[
    "stage_seconds"
].items():

    print(key, ":", round(value, 4), "s")

print(
    "\nBUILD SECONDS:",
    round(elapsed, 4)
)

print(
    "INITIALIZATION SECONDS:",
    round(builder.initialization_seconds, 4)
)

print(
    "GLB SIZE MB:",
    round(len(result.glb_bytes) / 1024**2, 4)
)

print(
    "REFINEMENT STATUS:",
    result.report["refinement_status"]
)

print(
    "REFINEMENT FACTOR:",
    result.report["refinement_factor"]
)

print(
    "TEXTURE REPORT:",
    result.report["texture"]
)

print(
    "\nCHECKS:",
    sum(bool(v) for v in checks.values()),
    "/",
    len(checks)
)

print(
    "RESULT:",
    "PASS" if all(checks.values())
    else "FAIL"
)

report = {
    "synthetic_test": True,
    "initial_global_rmse_mm": initial_error,
    "final_global_rmse_mm": final_error,
    "initial_nose_rmse_mm": nose_initial,
    "final_nose_rmse_mm": nose_final,
    "build_seconds": elapsed,
    "checks": {
        k: bool(v)
        for k, v in checks.items()
    },
    "builder_report": result.report
}

(out / "65_end_to_end_report.json").write_text(
    json.dumps(
        report,
        indent=2,
        default=lambda x: (
            x.tolist()
            if isinstance(x, np.ndarray)
            else x.item()
            if isinstance(x, np.generic)
            else str(x)
        )
    ),
    encoding="utf-8"
)

print("GLB:", path)
print("REPORT:", out / "65_end_to_end_report.json")
print("=" * 70)

if not all(checks.values()):
    raise SystemExit(1)
