import io
import json
import time
import uuid

from pathlib import Path

import numpy as np
import trimesh

from PIL import Image
from pygltflib import GLTF2

from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.flame_model import FlameModel
from backend.head_builder.uv_rasterizer import UVRasterizer
from backend.head_builder.glb_export import GLBExporter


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

exporter = GLBExporter(
    model,
    rasterizer
)

texture = np.array(
    Image.open(
        ROOT / (
            "results/flame/58_texture_baking/"
            "58_fused_texture.png"
        )
    ).convert("RGB")
)

reconstruction_id = str(uuid.uuid4())

vertices = model.template.copy()

export_start = time.perf_counter()

glb_bytes = exporter.export(
    vertices,
    texture,
    reconstruction_id
)

export_seconds = (
    time.perf_counter() - export_start
)

out = ROOT / "results/flame/62_final_glb"

out.mkdir(
    parents=True,
    exist_ok=True
)

path = out / "62_textured_head.glb"

path.write_bytes(glb_bytes)

gltf = GLTF2().load_binary(str(path))

blob = gltf.binary_blob()

primitive = gltf.meshes[0].primitives[0]

metadata = (
    gltf.nodes[0].extras["nose_editor"]
)

mapping = np.asarray(
    metadata["render_to_template"]
)

def read_accessor(index, dtype, columns):

    accessor = gltf.accessors[index]

    view = gltf.bufferViews[
        accessor.bufferView
    ]

    offset = (
        (view.byteOffset or 0)
        + (accessor.byteOffset or 0)
    )

    array = np.frombuffer(
        blob,
        dtype=dtype,
        count=accessor.count * columns,
        offset=offset
    )

    return array.reshape(
        accessor.count,
        columns
    )

positions = read_accessor(
    primitive.attributes.POSITION,
    "<f4",
    3
)

normals = read_accessor(
    primitive.attributes.NORMAL,
    "<f4",
    3
)

uv = read_accessor(
    primitive.attributes.TEXCOORD_0,
    "<f4",
    2
)

faces = read_accessor(
    primitive.indices,
    "<u4",
    1
).reshape(-1, 3)

image_view = gltf.bufferViews[
    gltf.images[0].bufferView
]

offset = image_view.byteOffset or 0

image_bytes = blob[
    offset:
    offset + image_view.byteLength
]

decoded_texture = np.array(
    Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")
)

loaded = trimesh.load(
    path,
    force="scene",
    process=False
)

normal_error = float(
    np.max(
        np.abs(
            np.linalg.norm(
                normals, axis=1
            ) - 1.0
        )
    )
)

checks = {

    "bytes_output":
        isinstance(glb_bytes, bytes),

    "glb_magic":
        glb_bytes[:4] == b"glTF",

    "glb_version":
        gltf.asset.version == "2.0",

    "single_node":
        len(gltf.nodes) == 1,

    "head_node":
        gltf.nodes[0].name == "Head",

    "single_mesh":
        len(gltf.meshes) == 1,

    "head_mesh":
        gltf.meshes[0].name == "Head",

    "single_primitive":
        len(gltf.meshes[0].primitives) == 1,

    "triangle_primitive":
        primitive.mode == 4,

    "render_vertex_count":
        positions.shape == (6604, 3),

    "face_count":
        faces.shape == (9976, 3),

    "finite_positions":
        np.isfinite(positions).all(),

    "unit_normals":
        normal_error < 1e-5,

    "valid_uv":
        np.isfinite(uv).all()
        and uv.min() >= -1e-6
        and uv.max() <= 1.000001,

    "uv_preserved":
        np.array_equal(
            uv,
            rasterizer.gltf_uv.astype(
                np.float32
            )
        ),

    "valid_indices":
        faces.max() < len(positions),

    "mapping_count":
        len(mapping) == len(positions),

    "all_template_vertices_mapped":
        np.array_equal(
            np.unique(mapping),
            np.arange(5023)
        ),

    "positions_match_template":
        np.array_equal(
            positions,
            vertices[mapping]
        ),

    "render_faces_preserved":
        np.array_equal(
            faces,
            rasterizer.faces
        ),

    "texture_embedded":
        gltf.images[0].bufferView
        is not None,

    "texture_png":
        gltf.images[0].mimeType
        == "image/png",

    "texture_pixels_preserved":
        np.array_equal(
            decoded_texture,
            texture
        ),

    "no_external_buffer":
        gltf.buffers[0].uri is None,

    "no_external_image":
        gltf.images[0].uri is None,

    "contract_version":
        metadata["contract_version"]
        == "1.0",

    "topology_id":
        metadata["topology_id"]
        == "flame2023_open_v1",

    "rig_id":
        metadata["rig_id"]
        == "nose_v1",

    "template_vertex_count":
        metadata["template_vertex_count"]
        == 5023,

    "reconstruction_id":
        metadata["reconstruction_id"]
        == reconstruction_id,

    "scale_source":
        metadata["scale_source"]
        == "template_estimate",

    "trimesh_reload":
        len(loaded.geometry) == 1
}

print("=" * 70)
print("FINAL TEXTURED GLB EXPORT TEST")
print("=" * 70)

print("GLB PATH:", path)

print(
    "GLB SIZE MB:",
    round(len(glb_bytes) / 1024**2, 4)
)

print("TEMPLATE VERTICES:", len(vertices))

print("RENDER VERTICES:", len(positions))

print("TRIANGLES:", len(faces))

print("TEXTURE SHAPE:", decoded_texture.shape)

print("NORMAL ERROR:", normal_error)

print(
    "EXPORT SECONDS:",
    round(export_seconds, 4)
)

print("\n=== VALIDATION ===")

for key, passed in checks.items():

    print(
        key, ":",
        "PASS" if passed else "FAIL"
    )

report = {
    "file": str(path),
    "file_bytes": len(glb_bytes),
    "template_vertices": len(vertices),
    "render_vertices": len(positions),
    "triangles": len(faces),
    "texture_shape": list(
        decoded_texture.shape
    ),
    "normal_error": normal_error,
    "export_seconds": export_seconds,
    "checks": {
        k: bool(v)
        for k, v in checks.items()
    }
}

(out / "62_glb_report.json").write_text(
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

print("REPORT:", out / "62_glb_report.json")

print("=" * 70)

if not all(checks.values()):
    raise SystemExit(1)
