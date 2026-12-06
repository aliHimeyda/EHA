"""Gerçek hattın (Emirhan + Hüsna) API'ye bağlantısı. Modeller yüklenmez; modüllerin yerine sahteleri geçer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from backend.api.config import Settings
from backend.api.contracts import CaptureSet, PipelineError, VggtBundle
from backend.api.pipeline import ReconstructionPipeline, build_pipeline
from backend.api.pipeline.sample import SampleHeadBuilder, SampleVggtService
from backend.api.pipeline.team import TeamHeadBuilder, TeamVggtService, missing_requirements
from backend.contracts import PipelineError as BackendPipelineError

from .conftest import REQUIRED, make_client, photo_files


def absent_settings(tmp_path: Path, **overrides) -> Settings:
    """Hiçbir model dosyası olmayan ayarlar."""
    missing = tmp_path / "yok"
    values = dict(
        pipeline="auto",
        sample_delay_seconds=0,
        vggt_checkpoint=missing / "vggt.pt",
        vggt_source_dir=missing / "vggt-omega",
        face_landmarker=missing / "face.task",
        head_segmenter=missing / "seg.tflite",
        flame_model=missing / "flame.pkl",
        flame_embedding=missing / "embedding.npz",
        flame_uv_atlas=missing / "atlas.npz",
    )
    values.update(overrides)
    return Settings(**values)


def test_contract_error_class_is_shared() -> None:
    # Modüllerin fırlattığı hata API'nin yakaladığıyla aynı sınıf olmalı; yoksa 500'e düşer.
    assert PipelineError is BackendPipelineError


def test_missing_requirements_lists_every_model_file(tmp_path: Path) -> None:
    names = [item.name for item in missing_requirements(absent_settings(tmp_path), check_gpu=False)]
    for expected in (
        "VGGT-Ω ağırlığı", "MediaPipe yüz modeli", "MediaPipe segmentasyon modeli",
        "FLAME 2023 Open modeli", "FLAME–MediaPipe nokta eşlemesi", "FLAME UV atlası",
    ):
        assert expected in names


def test_auto_falls_back_to_sample_and_reports_why(tmp_path: Path) -> None:
    settings = absent_settings(tmp_path)
    with make_client(settings) as client:
        health = client.get("/health").json()
        assert health["pipeline_kind"] == "sample"
        assert any("FLAME 2023 Open modeli" in item for item in health["missing"])
        response = client.post("/reconstructions", files=photo_files(*REQUIRED))
        assert response.status_code == 200
        assert response.headers["X-Pipeline"] == "sample"


def test_team_mode_refuses_to_start_without_models(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="FLAME UV atlası"):
        build_pipeline(absent_settings(tmp_path, pipeline="team"))


@dataclass
class RecordingService:
    seen: list[CaptureSet] = field(default_factory=list)

    def reconstruct(self, capture: CaptureSet) -> VggtBundle:
        self.seen.append(capture)
        return SampleVggtService().reconstruct(capture)


def test_base_photo_is_not_passed_to_vggt_service() -> None:
    service = RecordingService()
    pipeline = ReconstructionPipeline(
        TeamVggtService(service),
        SampleHeadBuilder(Settings().sample_glb),
        label="test",
        kind="team",
    )
    with make_client(Settings(pipeline="sample", sample_delay_seconds=0), pipeline) as client:
        response = client.post("/reconstructions", files=photo_files(*REQUIRED, "right_90", "base"))
    assert response.status_code == 200
    assert response.headers["X-Pipeline"] == "team"
    assert sorted(service.seen[0].photos) == ["front", "left_45", "right_45", "right_90"]


class RejectingService:
    def reconstruct(self, capture: CaptureSet) -> VggtBundle:
        raise BackendPipelineError("WRONG_VIEW", "Sağ çapraz fotoğrafta baş yeterince dönmemiş.", "right_45")


def test_vggt_service_errors_reach_the_client_with_field() -> None:
    pipeline = ReconstructionPipeline(
        TeamVggtService(RejectingService()), SampleHeadBuilder(Settings().sample_glb), label="test", kind="team"
    )
    with make_client(Settings(pipeline="sample"), pipeline) as client:
        response = client.post("/reconstructions", files=photo_files(*REQUIRED))
    assert response.status_code == 422
    error = response.json()["error"]
    assert (error["code"], error["field"]) == ("WRONG_VIEW", "right_45")
    assert "dönmemiş" in error["message"]


class FailingBuilder:
    def __init__(self, code: str) -> None:
        self.code = code

    def build_with_report(self, bundle: VggtBundle):
        raise BackendPipelineError(self.code, "No safe personalized geometry found", None)  # type: ignore[arg-type]


@pytest.mark.parametrize(("code", "status"), [("INSUFFICIENT_GEOMETRY", 422), ("BUILD_FAILED", 500)])
def test_head_builder_english_messages_become_turkish(code: str, status: int) -> None:
    pipeline = ReconstructionPipeline(
        SampleVggtService(), TeamHeadBuilder(FailingBuilder(code)), label="test", kind="team"
    )
    with make_client(Settings(pipeline="sample"), pipeline) as client:
        response = client.post("/reconstructions", files=photo_files(*REQUIRED))
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert "geometry" not in error["message"]


def test_head_builder_other_codes_pass_through() -> None:
    builder = TeamHeadBuilder(FailingBuilder("GPU_UNAVAILABLE"))
    with pytest.raises(PipelineError) as raised:
        builder.build_glb(VggtBundle(reconstruction_id="x", views=()))
    assert raised.value.code == "GPU_UNAVAILABLE"
