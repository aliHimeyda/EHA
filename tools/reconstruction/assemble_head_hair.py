"""Join an existing FLAME head and a same-person hair GLB without re-exporting the face.

The canonical output preserves the head's attribute buffers, texture and rig metadata.
An optional display variant assigns a separate material to existing eyeball geometry.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh


def read_glb(path):
    data = Path(path).read_bytes()
    magic, version, size = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or size != len(data):
        raise ValueError("Invalid GLB 2 container")
    offset, document, binary = 12, None, None
    while offset < size:
        length, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset+8:offset+8+length]
        if kind == 0x4E4F534A:
            document = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8+length
    if document is None or binary is None or len(document["buffers"]) != 1:
        raise ValueError("One embedded GLB buffer is required")
    return document, binary[:document["buffers"][0]["byteLength"]]


def write_glb(path, document, binary):
    document["buffers"] = [{"byteLength": len(binary)}]
    header = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    binary += b"\0" * (-len(binary) % 4)
    total = 12+8+len(header)+8+len(binary)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, total)
                          +struct.pack("<II", len(header), 0x4E4F534A)+header
                          +struct.pack("<II", len(binary), 0x004E4942)+binary)


def accessor_array(document, binary, index):
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    if "byteStride" in view or "sparse" in accessor:
        raise ValueError("Packed accessors are required for this assembler")
    types = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    start = view.get("byteOffset", 0)+accessor.get("byteOffset", 0)
    return np.frombuffer(binary, dtype=types[accessor["componentType"]],
                         count=accessor["count"]*width, offset=start).reshape(-1, width).copy()


def append_array(document, binary, array, kind, component_type=5126, target=34962):
    binary.extend(b"\0" * (-len(binary) % 4))
    offset = len(binary)
    binary.extend(array.tobytes())
    view_id = len(document["bufferViews"])
    document["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": array.nbytes, "target": target})
    accessor = {"bufferView": view_id, "componentType": component_type, "count": len(array), "type": kind}
    document["accessors"].append(accessor)
    return len(document["accessors"])-1


def assemble(head_path, hair_path, *, component_name="CapturedHair"):
    head, head_binary = read_glb(head_path)
    hair, hair_binary = read_glb(hair_path)
    if any(hair.get(key) for key in ("skins", "animations")) or any("uri" in image for image in hair.get("images", [])):
        raise ValueError("Expected a static component with embedded resources")
    document = deepcopy(head)
    binary = bytearray(head_binary)
    binary.extend(b"\0" * (-len(binary) % 4))
    offset, view_base, accessor_base = len(binary), len(document["bufferViews"]), len(document["accessors"])
    binary.extend(hair_binary)
    for view in deepcopy(hair["bufferViews"]):
        view["byteOffset"] = view.get("byteOffset", 0)+offset
        document["bufferViews"].append(view)
    for accessor in deepcopy(hair["accessors"]):
        accessor["bufferView"] += view_base
        document["accessors"].append(accessor)
    image_base = len(document.setdefault("images", []))
    sampler_base = len(document.setdefault("samplers", []))
    texture_base = len(document.setdefault("textures", []))
    material_base = len(document.setdefault("materials", []))
    document["samplers"].extend(deepcopy(hair.get("samplers", [])))
    for image in deepcopy(hair.get("images", [])):
        image["bufferView"] += view_base
        document["images"].append(image)
    for texture in deepcopy(hair.get("textures", [])):
        if "source" in texture:
            texture["source"] += image_base
        if "sampler" in texture:
            texture["sampler"] += sampler_base
        document["textures"].append(texture)
    def remap_textures(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.endswith("Texture") and isinstance(item, dict) and "index" in item:
                    item["index"] += texture_base
                else:
                    remap_textures(item)
        elif isinstance(value, list):
            for item in value:
                remap_textures(item)
    for material in deepcopy(hair.get("materials", [])):
        remap_textures(material)
        document["materials"].append(material)
    primitive = deepcopy(hair["meshes"][0]["primitives"][0])
    primitive["indices"] += accessor_base
    primitive["attributes"] = {name: value+accessor_base for name, value in primitive["attributes"].items()}
    vertices = accessor_array(document, binary, primitive["attributes"]["POSITION"])
    faces = accessor_array(document, binary, primitive["indices"]).reshape(-1, 3)
    if "NORMAL" not in primitive["attributes"]:
        normals = np.asarray(trimesh.Trimesh(vertices, faces, process=False).vertex_normals, dtype="<f4")
        if not np.isfinite(normals).all() or np.any(np.linalg.norm(normals, axis=1) < 0.5):
            raise ValueError("Component normals are invalid")
        primitive["attributes"]["NORMAL"] = append_array(document, binary, normals, "VEC3")
    # Retain vertex colors as the material source. Some desktop GLB viewers
    # discard COLOR_0 when an otherwise textureless PBR material is attached.
    if "material" in primitive:
        primitive["material"] += material_base
    mesh_id = len(document["meshes"])
    document["meshes"].append({"name": component_name, "primitives": [primitive]})
    node_id = len(document["nodes"])
    document["nodes"].append({"name": component_name, "mesh": mesh_id,
                              "extras": {"source": Path(hair_path).name, "strand_geometry": False}})
    document["scenes"][document.get("scene", 0)]["nodes"].append(node_id)
    return document, binary


def eye_material_variant(document, binary):
    document, binary = deepcopy(document), bytearray(binary)
    primitive = document["meshes"][0]["primitives"][0]
    mapping = np.asarray(document["nodes"][0]["extras"]["nose_editor"]["render_to_template"])
    faces = accessor_array(document, binary, primitive["indices"]).reshape(-1, 3)
    template_faces = mapping[faces]
    edges = np.concatenate([template_faces[:, [0, 1]], template_faces[:, [1, 2]], template_faces[:, [2, 0]]])
    n = int(mapping.max())+1
    adjacency = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    _, labels = connected_components(adjacency, directed=False)
    face_labels = labels[template_faces[:, 0]]
    components, counts = np.unique(face_labels, return_counts=True)
    eye_components = components[counts == 1088]
    if len(eye_components) != 2:
        raise ValueError("Expected the two FLAME eyeball components; refusing guessed eye regions")
    eye_material = deepcopy(document["materials"][primitive["material"]])
    eye_material["name"] = "EyeSurface"
    eye_material["pbrMetallicRoughness"]["roughnessFactor"] = 0.20
    material_id = len(document["materials"])
    document["materials"].append(eye_material)
    parts = []
    for mask, material in [(~np.isin(face_labels, eye_components), primitive["material"]),
                            (np.isin(face_labels, eye_components), material_id)]:
        part = deepcopy(primitive)
        part["indices"] = append_array(document, binary, faces[mask].astype("<u4").reshape(-1, 1),
                                        "SCALAR", 5125, 34963)
        part["material"] = material
        parts.append(part)
    document["meshes"][0]["primitives"] = parts
    document["nodes"][0]["extras"].pop("nose_editor")
    document["nodes"][0]["extras"]["display_variant"] = {
        "nose_editor_compatible": False, "geometry_unchanged": True,
        "eye_surface_roughness_is_estimated": True}
    return document, binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--hair", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source, source_binary = read_glb(args.head)
    document, binary = assemble(args.head, args.hair)
    canonical = args.output / "EHA_Person01_FLAME_Hair.glb"
    write_glb(canonical, document, binary)
    display, display_binary = eye_material_variant(document, binary)
    preview = args.output / "EHA_Person01_Realistic_View.glb"
    write_glb(preview, display, display_binary)
    # Independent reload, rather than trusting export success.
    loaded, loaded_binary = read_glb(canonical)
    assertions = {
        "original_head_binary_prefix_exact": loaded_binary[:len(source_binary)] == source_binary,
        "head_primitive_exact": loaded["meshes"][0] == source["meshes"][0],
        "head_node_metadata_exact": loaded["nodes"][0] == source["nodes"][0],
        "head_material_exact": loaded["materials"][0] == source["materials"][0],
    }
    hair_source, hair_source_binary = read_glb(args.hair)
    hair_original = hair_source["meshes"][0]["primitives"][0]
    hair_joined = loaded["meshes"][1]["primitives"][0]
    assertions["hair_colors_exact"] = np.array_equal(
        accessor_array(hair_source, hair_source_binary, hair_original["attributes"]["COLOR_0"]),
        accessor_array(loaded, loaded_binary, hair_joined["attributes"]["COLOR_0"]))
    if not all(assertions.values()):
        raise ValueError(f"Head preservation failed: {assertions}")
    for path in [canonical, preview]:
        scene = trimesh.load(path, force="scene", process=False)
        if sum(len(m.faces) for m in scene.geometry.values()) != 9976+len(
                accessor_array(loaded, loaded_binary, loaded["meshes"][1]["primitives"][0]["indices"]))//3:
            raise ValueError("Faces were lost during GLB assembly")
    report = {"checks": assertions, "canonical_glb": str(canonical), "display_glb": str(preview),
              "sources_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.head, args.hair]},
              "limitations": ["display variant changes materials, not anatomical accuracy",
                              "hair is a captured outer surface, not individually reconstructed strands",
                              "use canonical GLB for the nose editor; display variant splits eye primitives"]}
    (args.output / "assembly_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(preview)


if __name__ == "__main__":
    main()
