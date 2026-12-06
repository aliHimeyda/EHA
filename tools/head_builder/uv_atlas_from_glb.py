"""Hüsna'nın HeadBuilder'ının beklediği FLAME UV atlasını, aynı dışa aktarıcıyla üretilmiş bir GLB'den çıkarır.

``GLBExporter`` atlası olduğu gibi GLB'ye yazar:
  * ``render_to_template`` → ``nodes[Head].extras.nose_editor.render_to_template``
  * ``render_faces``       → primitive ``indices`` (9976 × 3)
  * ``uv``                 → ``TEXCOORD_0``; glTF'te v ekseni ters (``1 - v``), atlasta OBJ düzeni

Bu yüzden ters işlem kayıpsızdır. Çıktı ``UVRasterizer`` denetimlerinden geçer: üçgenlerin şablon
karşılığı FLAME üçgenleriyle aynı olmalı (FLAME modeli yüklenince ayrıca doğrulanır).

Kullanım (repo kökünden):
    python tools/head_builder/uv_atlas_from_glb.py backend/api/samples/95_real_person.glb models/flame/flame_uv_atlas.npz
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

_COMPONENTS = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"{path} glTF 2.0 ikili dosyası değil")
    offset, gltf, binary = 12, None, b""
    while offset < len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8 : offset + 8 + length]
        if kind == 0x4E4F534A:
            gltf = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + length
    if gltf is None:
        raise ValueError("JSON parçası yok")
    return gltf, binary


def accessor(gltf: dict, binary: bytes, index: int) -> np.ndarray:
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_COMPONENTS[acc["componentType"]])
    width = _WIDTH[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride") or dtype.itemsize * width
    if stride != dtype.itemsize * width:
        raise ValueError("Aralıklı (interleaved) tampon desteklenmiyor")
    values = np.frombuffer(binary, dtype=dtype, count=acc["count"] * width, offset=start)
    return values.reshape(acc["count"], width) if width > 1 else values


def extract(glb: Path) -> dict[str, np.ndarray]:
    gltf, binary = read_glb(glb)
    head = next(n for n in gltf["nodes"] if n.get("name") == "Head" and "mesh" in n)
    metadata = head["extras"]["nose_editor"]
    primitive = gltf["meshes"][head["mesh"]]["primitives"][0]

    mapping = np.asarray(metadata["render_to_template"], dtype=np.int64)
    faces = accessor(gltf, binary, primitive["indices"]).astype(np.int64).reshape(-1, 3)
    uv = accessor(gltf, binary, primitive["attributes"]["TEXCOORD_0"]).astype(np.float64).copy()
    uv[:, 1] = 1.0 - uv[:, 1]  # glTF → OBJ düzeni (UVRasterizer geri çevirir)

    if metadata.get("topology_id") != "flame2023_open_v1":
        raise ValueError(f"Beklenmeyen topoloji: {metadata.get('topology_id')}")
    if faces.shape != (9976, 3):
        raise ValueError(f"Üçgen sayısı 9976 olmalı, {len(faces)} bulundu")
    if uv.shape != (len(mapping), 2) or mapping.min() < 0 or mapping.max() >= 5023:
        raise ValueError("render_to_template / UV boyutu tutarsız")
    if faces.max() >= len(mapping):
        raise ValueError("Üçgen indisleri render köşe sayısını aşıyor")
    if not np.isfinite(uv).all() or uv.min() < -1e-6 or uv.max() > 1.000001:
        raise ValueError("UV aralık dışı")
    if len(np.unique(mapping)) != 5023:
        raise ValueError("Her şablon köşesi en az bir render köşesine eşlenmeli")
    return {"render_to_template": mapping, "render_faces": faces, "uv": uv}


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    source, target = Path(argv[1]), Path(argv[2])
    atlas = extract(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **atlas)
    print(
        f"{target}: {len(atlas['render_to_template'])} render köşesi, "
        f"{len(atlas['render_faces'])} üçgen (kaynak {source.name})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
