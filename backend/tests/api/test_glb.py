from __future__ import annotations

import pytest

from backend.api.config import Settings
from backend.api.contracts import PipelineError
from backend.api.glb import nose_editor_metadata, parse_glb, serialize_glb, verify_reconstruction_glb, with_reconstruction_id

SAMPLE = Settings().sample_glb.read_bytes()
RID = "d8a80ae1-a19b-4e11-8c3d-c949b58793e8"


def test_roundtrip_keeps_binary_and_json() -> None:
    document = parse_glb(SAMPLE)
    again = parse_glb(serialize_glb(document))
    assert again.gltf == document.gltf
    assert again.binary == document.binary


def test_rewrites_only_reconstruction_id() -> None:
    original = parse_glb(SAMPLE)
    rewritten = parse_glb(with_reconstruction_id(SAMPLE, RID))
    assert nose_editor_metadata(rewritten)["reconstruction_id"] == RID
    assert rewritten.binary == original.binary
    before = dict(nose_editor_metadata(original))
    after = dict(nose_editor_metadata(rewritten))
    before.pop("reconstruction_id")
    after.pop("reconstruction_id")
    assert before == after


def test_output_length_is_aligned() -> None:
    data = with_reconstruction_id(SAMPLE, RID)
    assert len(data) % 4 == 0


def test_verify_rejects_mismatched_id() -> None:
    data = with_reconstruction_id(SAMPLE, RID)
    verify_reconstruction_glb(data, RID)
    with pytest.raises(PipelineError) as info:
        verify_reconstruction_glb(data, "00000000-0000-4000-8000-000000000000")
    assert info.value.code == "BUILD_FAILED"


def test_verify_rejects_non_glb() -> None:
    with pytest.raises(PipelineError):
        verify_reconstruction_glb(b"not a glb at all", RID)
