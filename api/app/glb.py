"""GLB (glTF 2.0 ikili) okuma/yazma ve sözleşme §4 denetimi.

API, Hüsna'nın ürettiği dosyayı istemciye göndermeden önce ``verify_reconstruction_glb`` ile
denetler: tarayıcı aynı kimliği başlık ve GLB içinde eşleştirdiği için tutarsız bir dosya
"üretim hatası" olarak burada yakalanır.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any

from .contracts import CONTRACT_VERSION, RIG_ID, TOPOLOGY_ID, PipelineError

_GLB_MAGIC = 0x46546C67  # "glTF"
_CHUNK_JSON = 0x4E4F534A  # "JSON"
_CHUNK_BIN = 0x004E4942  # "BIN\0"
_HEADER = struct.Struct("<III")
_CHUNK_HEADER = struct.Struct("<II")


@dataclass
class GlbDocument:
    gltf: dict[str, Any]
    binary: bytes | None


def parse_glb(data: bytes) -> GlbDocument:
    if len(data) < _HEADER.size + _CHUNK_HEADER.size:
        raise ValueError("GLB çok kısa.")
    magic, version, length = _HEADER.unpack_from(data, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError("glTF 2.0 ikili dosyası değil.")
    if length != len(data):
        raise ValueError("GLB uzunluğu başlıkla uyuşmuyor.")

    offset = _HEADER.size
    gltf: dict[str, Any] | None = None
    binary: bytes | None = None
    while offset < length:
        chunk_length, chunk_type = _CHUNK_HEADER.unpack_from(data, offset)
        start = offset + _CHUNK_HEADER.size
        chunk = data[start : start + chunk_length]
        if len(chunk) != chunk_length:
            raise ValueError("GLB parçası eksik.")
        if chunk_type == _CHUNK_JSON and gltf is None:
            gltf = json.loads(chunk.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN and binary is None:
            binary = bytes(chunk)
        offset = start + chunk_length
    if gltf is None:
        raise ValueError("GLB içinde JSON parçası yok.")
    return GlbDocument(gltf=gltf, binary=binary)


def _pad(chunk: bytes, filler: bytes) -> bytes:
    return chunk + filler * (-len(chunk) % 4)


def serialize_glb(document: GlbDocument) -> bytes:
    json_chunk = _pad(json.dumps(document.gltf, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), b" ")
    parts = [_CHUNK_HEADER.pack(len(json_chunk), _CHUNK_JSON), json_chunk]
    if document.binary is not None:
        bin_chunk = _pad(document.binary, b"\x00")
        parts += [_CHUNK_HEADER.pack(len(bin_chunk), _CHUNK_BIN), bin_chunk]
    body = b"".join(parts)
    return _HEADER.pack(_GLB_MAGIC, 2, _HEADER.size + len(body)) + body


def head_node(document: GlbDocument) -> dict[str, Any]:
    """Düzenlenebilir ``Head`` düğümü (§4)."""
    for node in document.gltf.get("nodes", []):
        if node.get("name") == "Head" and "mesh" in node:
            return node
    raise ValueError('GLB içinde mesh taşıyan "Head" düğümü yok.')


def nose_editor_metadata(document: GlbDocument) -> dict[str, Any]:
    metadata = head_node(document).get("extras", {}).get("nose_editor")
    if not isinstance(metadata, dict):
        raise ValueError("Head düğümünde extras.nose_editor yok.")
    return metadata


def with_reconstruction_id(data: bytes, reconstruction_id: str) -> bytes:
    """GLB'deki ``nose_editor.reconstruction_id`` alanını yeniden yazar; geometri ve doku aynen kalır."""
    document = parse_glb(data)
    nose_editor_metadata(document)["reconstruction_id"] = reconstruction_id
    return serialize_glb(document)


def verify_reconstruction_glb(data: bytes, reconstruction_id: str) -> None:
    """Sözleşme §4: yanıt olarak gönderilecek GLB'nin asgari denetimi."""

    def fail(detail: str) -> PipelineError:
        return PipelineError("BUILD_FAILED", f"Üretilen model dosyası geçersiz: {detail}")

    try:
        document = parse_glb(data)
        metadata = nose_editor_metadata(document)
    except ValueError as error:
        raise fail(str(error)) from error

    expected = {"contract_version": CONTRACT_VERSION, "topology_id": TOPOLOGY_ID, "rig_id": RIG_ID}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise fail(f"{key}={metadata.get(key)!r}, beklenen {value!r}.")
    if str(metadata.get("reconstruction_id", "")).lower() != reconstruction_id:
        raise fail("GLB kimliği X-Reconstruction-Id ile eşleşmiyor.")
    template_count = metadata.get("template_vertex_count")
    if not isinstance(template_count, int) or template_count <= 0:
        raise fail("template_vertex_count geçersiz.")
    if not isinstance(metadata.get("render_to_template"), list) or not metadata["render_to_template"]:
        raise fail("render_to_template boş.")
    if metadata.get("scale_source") not in ("template_estimate", "measured_reference"):
        raise fail("scale_source geçersiz.")
