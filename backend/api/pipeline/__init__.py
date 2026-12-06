"""Üretim hattı: ``VggtService.reconstruct`` → ``HeadBuilder.build_glb`` (sözleşme §2 sunucu sırası).

Modeller sunucu açılışında bir kez kurulur (``build_pipeline``). GPU tek olduğundan aynı anda
tek üretim çalışır; sıradaki istekler kilitte bekler.

Hat türleri (``EHA_PIPELINE``):
  * ``team``: Emirhan'ın VGGT-Ω servisi + Hüsna'nın FLAME HeadBuilder'ı (``team.py``)
  * ``sample``: örnek kişinin GLB'si (``sample.py``), fotoğraflar yine denetlenir
  * ``auto`` (isteğe bağlı): gerçek hat kuruluysa ``team``, değilse eksikleri günlüğe yazıp ``sample``
  * ``custom``: ``EHA_VGGT_SERVICE`` / ``EHA_HEAD_BUILDER`` fabrikaları
"""

from __future__ import annotations

import importlib
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

from ..config import Settings
from ..contracts import CaptureSet, HeadBuilder, PipelineError, VggtService

logger = logging.getLogger("eha.pipeline")


@dataclass(frozen=True)
class PipelineTimings:
    queued_s: float
    vggt_s: float
    head_s: float


PipelineKind = Literal["team", "sample", "custom"]


class ReconstructionPipeline:
    def __init__(
        self,
        vggt_service: VggtService,
        head_builder: HeadBuilder,
        *,
        label: str,
        kind: PipelineKind = "custom",
        missing: tuple[str, ...] = (),
    ) -> None:
        self.vggt_service = vggt_service
        self.head_builder = head_builder
        self.label = label
        #: Yanıtta ``X-Pipeline`` başlığıyla bildirilir; arayüz örnek modeli gerçek sonuç sanmasın diye.
        self.kind = kind
        #: ``auto`` kipinde gerçek hattın neden açılmadığı (``/health``'te gösterilir).
        self.missing = missing
        self._lock = threading.Lock()

    def run(self, capture: CaptureSet) -> tuple[bytes, PipelineTimings]:
        waited = time.perf_counter()
        with self._lock:
            started = time.perf_counter()
            bundle = self.vggt_service.reconstruct(capture)
            if bundle.reconstruction_id != capture.reconstruction_id:
                raise PipelineError("BUILD_FAILED", "Görüntü işleme sonucu başka bir isteğe ait.")
            built = time.perf_counter()
            glb = self.head_builder.build_glb(bundle)
            finished = time.perf_counter()
        if not isinstance(glb, (bytes, bytearray)):
            raise PipelineError("BUILD_FAILED", "Kafa modeli üretilemedi.")
        return bytes(glb), PipelineTimings(started - waited, built - started, finished - built)


def load_factory(path: str) -> Callable[[], Any]:
    """``"paket.modul:fabrika"`` → çağrılabilir nesne."""
    module_name, _, attribute = path.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"Fabrika yolu 'paket.modul:ad' biçiminde olmalı (gelen: {path!r}).")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError(f"{path} çağrılabilir değil.")
    return factory


def _bullets(items: tuple[str, ...]) -> str:
    return "".join(f"\n  - {item}" for item in items)


def build_pipeline(settings: Settings) -> ReconstructionPipeline:
    if settings.pipeline == "custom":
        if not settings.vggt_service or not settings.head_builder:
            raise ValueError("EHA_PIPELINE=custom için EHA_VGGT_SERVICE ve EHA_HEAD_BUILDER verilmeli.")
        pipeline = ReconstructionPipeline(
            load_factory(settings.vggt_service)(),
            load_factory(settings.head_builder)(),
            label=f"custom ({settings.vggt_service} → {settings.head_builder})",
            kind="custom",
        )
        logger.info("pipeline ready: %s", pipeline.label)
        return pipeline

    missing: tuple[str, ...] = ()
    if settings.pipeline in ("team", "auto"):
        from .team import create_team_pipeline, missing_requirements

        missing = tuple(str(item) for item in missing_requirements(settings))
        if not missing:
            vggt_service, head_builder = create_team_pipeline(settings)
            pipeline = ReconstructionPipeline(
                vggt_service, head_builder, label=f"team ({settings.surface_version}: VGGT-Ω → FLAME + photo detail)", kind="team"
            )
            logger.info("pipeline ready: %s", pipeline.label)
            return pipeline
        if settings.pipeline == "team":
            raise RuntimeError("Gerçek üretim hattı açılamadı; eksikler:" + _bullets(missing))
        logger.warning(
            "Gerçek üretim hattı kurulu değil, örnek model kullanılacak (EHA_PIPELINE=auto). Eksikler:%s",
            _bullets(missing),
        )

    from .sample import SampleHeadBuilder, SampleVggtService

    pipeline = ReconstructionPipeline(
        SampleVggtService(),
        SampleHeadBuilder(settings.sample_glb, delay_seconds=settings.sample_delay_seconds),
        label=f"sample ({settings.sample_glb.name})",
        kind="sample",
        missing=missing,
    )
    logger.info("pipeline ready: %s", pipeline.label)
    return pipeline
