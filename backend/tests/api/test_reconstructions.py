"""Sözleşme §2 ve §8 (Ali + Emirhan satırı) için HTTP davranışı."""

from __future__ import annotations

import re
import uuid

from backend.api.config import Settings
from backend.api.contracts import CaptureSet, PipelineError, VggtBundle
from backend.api.glb import nose_editor_metadata, parse_glb
from backend.api.pipeline import ReconstructionPipeline
from backend.api.pipeline.sample import SampleVggtService

from .conftest import REQUIRED, image_bytes, make_client, photo_files

UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def assert_envelope(response, status: int, code: str, field: str | None) -> dict:
    assert response.status_code == status, response.text
    assert response.headers["content-type"].startswith("application/json")
    error = response.json()["error"]
    assert error["code"] == code
    assert error["field"] == field
    assert error["message"]
    assert UUID_RE.match(error["reconstruction_id"])
    assert response.headers["x-reconstruction-id"] == error["reconstruction_id"]
    return error


def test_success_returns_glb_with_matching_id(client) -> None:
    response = client.post("/reconstructions", files=photo_files(*REQUIRED))
    assert response.status_code == 200
    assert response.headers["content-type"] == "model/gltf-binary"
    rid = response.headers["x-reconstruction-id"]
    assert UUID_RE.match(rid)
    assert nose_editor_metadata(parse_glb(response.content))["reconstruction_id"] == rid


def test_each_request_gets_new_id(client) -> None:
    first = client.post("/reconstructions", files=photo_files(*REQUIRED)).headers["x-reconstruction-id"]
    second = client.post("/reconstructions", files=photo_files(*REQUIRED)).headers["x-reconstruction-id"]
    assert first != second


def test_png_and_optional_profiles_are_accepted(client) -> None:
    files = photo_files(*REQUIRED, "right_90")
    files["front"] = ("front.png", image_bytes("PNG"), "image/png")
    assert client.post("/reconstructions", files=files).status_code == 200


def test_optional_base_view_is_accepted_and_validated(client) -> None:
    assert client.post("/reconstructions", files=photo_files(*REQUIRED, "right_90", "left_90", "base")).status_code == 200
    files = photo_files(*REQUIRED)
    files["base"] = ("base.jpg", b"not an image", "image/jpeg")
    assert_envelope(client.post("/reconstructions", files=files), 415, "UNSUPPORTED_INPUT", "base")


def test_missing_right_45(client) -> None:
    response = client.post("/reconstructions", files=photo_files("front", "left_45"))
    assert_envelope(response, 422, "MISSING_INPUT", "right_45")


def test_empty_request_reports_first_missing_field(client) -> None:
    assert_envelope(client.post("/reconstructions"), 422, "MISSING_INPUT", "front")


def test_unsupported_format(client) -> None:
    files = photo_files(*REQUIRED)
    files["left_45"] = ("left.gif", image_bytes("GIF"), "image/gif")
    assert_envelope(client.post("/reconstructions", files=files), 415, "UNSUPPORTED_INPUT", "left_45")


def test_corrupt_jpeg_is_invalid_image(client) -> None:
    files = photo_files(*REQUIRED)
    files["right_45"] = ("broken.jpg", b"\xff\xd8\xff" + b"\x00" * 64, "image/jpeg")
    assert_envelope(client.post("/reconstructions", files=files), 422, "INVALID_IMAGE", "right_45")


def test_empty_file_is_invalid_image(client) -> None:
    files = photo_files(*REQUIRED)
    files["front"] = ("front.jpg", b"", "image/jpeg")
    # Boş adlı ve boş içerikli parça "seçilmemiş" sayılır; adı olan boş dosya geçersizdir.
    assert_envelope(client.post("/reconstructions", files=files), 422, "INVALID_IMAGE", "front")


def test_too_large_upload() -> None:
    with make_client(Settings(pipeline="sample", sample_delay_seconds=0, max_upload_mb=1)) as client:
        files = photo_files(*REQUIRED)
        files["front"] = ("front.jpg", b"\xff\xd8\xff" + b"\x00" * (1024 * 1024 + 10), "image/jpeg")
        assert_envelope(client.post("/reconstructions", files=files), 415, "UNSUPPORTED_INPUT", "front")


def test_video_rejected_when_disabled(client) -> None:
    files = photo_files(*REQUIRED)
    files["video"] = ("turn.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")
    assert_envelope(client.post("/reconstructions", files=files), 415, "UNSUPPORTED_INPUT", "video")


def test_text_instead_of_file(client) -> None:
    response = client.post("/reconstructions", data={"front": "not-a-file"}, files=photo_files("right_45", "left_45"))
    assert response.status_code == 422
    assert response.json()["error"]["field"] == "front"


# ---------------------------------------------------------------- modül hataları


class _FailingVggt:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def reconstruct(self, capture: CaptureSet) -> VggtBundle:
        raise self.error


class _BytesBuilder:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def build_glb(self, bundle: VggtBundle) -> bytes:
        return self.data


def _client_with(vggt, builder):
    return make_client(Settings(pipeline="sample", sample_delay_seconds=0), ReconstructionPipeline(vggt, builder, label="test"))


def test_module_error_is_forwarded_with_status() -> None:
    error = PipelineError("WRONG_VIEW", "Sağ çapraz fotoğraf önden çekilmiş görünüyor.", "right_45")
    with _client_with(_FailingVggt(error), _BytesBuilder(b"")) as client:
        body = assert_envelope(client.post("/reconstructions", files=photo_files(*REQUIRED)), 422, "WRONG_VIEW", "right_45")
        assert body["message"] == error.message


def test_gpu_out_of_memory_maps_to_503() -> None:
    class OutOfMemoryError(RuntimeError):
        pass

    with _client_with(_FailingVggt(OutOfMemoryError("CUDA out of memory")), _BytesBuilder(b"")) as client:
        assert_envelope(client.post("/reconstructions", files=photo_files(*REQUIRED)), 503, "GPU_UNAVAILABLE", None)


def test_unexpected_error_maps_to_build_failed() -> None:
    with _client_with(_FailingVggt(KeyError("boom")), _BytesBuilder(b"")) as client:
        assert_envelope(client.post("/reconstructions", files=photo_files(*REQUIRED)), 500, "BUILD_FAILED", None)


def test_glb_with_foreign_id_is_rejected() -> None:
    foreign = Settings().sample_glb.read_bytes()  # içindeki kimlik bu isteğe ait değil
    with _client_with(SampleVggtService(), _BytesBuilder(foreign)) as client:
        assert_envelope(client.post("/reconstructions", files=photo_files(*REQUIRED)), 500, "BUILD_FAILED", None)


def test_cors_exposes_reconstruction_id(client) -> None:
    response = client.post(
        "/reconstructions", files=photo_files(*REQUIRED), headers={"Origin": "http://localhost:5173"}
    )
    assert "x-reconstruction-id" in response.headers["access-control-expose-headers"].lower()


def test_health(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["pipeline"].startswith("sample")


def test_ids_are_lowercase_uuid4(client) -> None:
    rid = client.post("/reconstructions", files=photo_files(*REQUIRED)).headers["x-reconstruction-id"]
    assert str(uuid.UUID(rid)) == rid


def test_display_mode_header_is_applied_per_request(client, monkeypatch) -> None:
    monkeypatch.setenv("EHA_DISPLAY", "direct")
    picked = client.post("/reconstructions", files=photo_files(*REQUIRED), headers={"X-EHA-Display": "ICT"})
    assert picked.status_code == 200 and picked.headers["x-eha-display"] == "ict"
    default = client.post("/reconstructions", files=photo_files(*REQUIRED))
    assert default.headers["x-eha-display"] == "direct"           # no header: EHA_DISPLAY, override not leaked
    unknown = client.post("/reconstructions", files=photo_files(*REQUIRED), headers={"X-EHA-Display": "rm -rf"})
    assert unknown.headers["x-eha-display"] == "direct"           # unknown value: ignored
