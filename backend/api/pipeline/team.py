"""Gerçek üretim hattı: Emirhan'ın ``VggtOmegaService`` → Hüsna'nın FLAME ``HeadBuilder``.

* ``missing_requirements``: hattın açılabilmesi için gereken dosya, paket ve GPU denetimi. Ağır
  paketler (torch, mediapipe, open3d) içe aktarılmadan, yalnızca varlıkları kontrol edilir.
* ``TeamVggtService`` / ``TeamHeadBuilder``: iki modülü sözleşme arayüzünde sarar. Modüller kendi
  ``PipelineError``'larını fırlatır (aynı sınıf: ``backend.contracts``); API bunları doğrudan
  hata zarfına çevirir. Hüsna'nın modülünün İngilizce iç mesajları günlüğe yazılır, kullanıcıya
  Türkçe açıklama gider.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import time
from dataclasses import dataclass, replace
from typing import Any

from ..config import Settings
from ..contracts import PIPELINE_PHOTO_SLOTS, CaptureSet, PipelineError, VggtBundle

logger = logging.getLogger("eha.pipeline")

#: Gerçek hattın içe aktardığı paketler (pip adı, modül adı).
_REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch (CUDA)", "torch"),
    ("mediapipe", "mediapipe"),
    ("opencv-python-headless", "cv2"),
    ("scipy", "scipy"),
    ("open3d", "open3d"),
    ("trimesh", "trimesh"),
    ("einops", "einops"),
    ("safetensors", "safetensors"),
)

#: Hüsna'nın modülünden gelen İngilizce iç mesajların yerine kullanıcıya gösterilen açıklama.
_USER_MESSAGES = {
    "INSUFFICIENT_GEOMETRY": (
        "Fotoğraflardan güvenilir bir yüz geometrisi çıkarılamadı. Yüzün tamamen göründüğü, "
        "aydınlık ve net fotoğraflarla yeniden deneyin."
    ),
    "BUILD_FAILED": "Kafa modeli oluşturulamadı. Fotoğrafları yeniden çekip tekrar deneyin.",
}


@dataclass(frozen=True)
class Requirement:
    name: str
    detail: str

    def __str__(self) -> str:
        return f"{self.name}: {self.detail}"


def missing_requirements(settings: Settings, *, check_gpu: bool = True) -> list[Requirement]:
    """Gerçek hattın açılması için eksik olanlar. Boş liste: hat kurulabilir."""
    missing: list[Requirement] = []
    files = (
        ("VGGT-Ω ağırlığı", settings.vggt_checkpoint),
        ("MediaPipe yüz modeli", settings.face_landmarker),
        ("MediaPipe segmentasyon modeli", settings.head_segmenter),
        ("FLAME 2023 Open modeli", settings.flame_model),
        ("FLAME–MediaPipe nokta eşlemesi", settings.flame_embedding),
        ("FLAME UV atlası", settings.flame_uv_atlas),
    )
    for name, path in files:
        if not path.is_file():
            missing.append(Requirement(name, str(path)))
    if importlib.util.find_spec("vggt_omega") is None and not (settings.vggt_source_dir / "vggt_omega").is_dir():
        missing.append(Requirement("VGGT-Ω kaynak kodu", str(settings.vggt_source_dir)))
    for name, module in _REQUIRED_PACKAGES:
        if importlib.util.find_spec(module) is None:
            missing.append(Requirement("Python paketi", name))
    if check_gpu and settings.device.startswith("cuda") and importlib.util.find_spec("torch") is not None:
        import torch

        if not torch.cuda.is_available():
            missing.append(Requirement("GPU", "torch CUDA göremiyor (CUDA'lı torch kurulu mu?)"))
    return missing


class TeamVggtService:
    """API VGGT + V20 adaptörü; base fotoğrafı burun altı işlemine ayrılır."""

    def __init__(self, service: Any, *, surface_version: str = 'legacy', proxy_builder=None, proxy_fitter=None) -> None:
        self._service = service
        self.surface_version = surface_version
        self.proxy_builder = proxy_builder
        self.proxy_fitter = proxy_fitter

    def reconstruct(self, capture: CaptureSet) -> VggtBundle:
        photos = {slot: media for slot, media in capture.photos.items() if slot in PIPELINE_PHOTO_SLOTS}
        if self.surface_version == 'v20':
            from types import SimpleNamespace
            from backend.reconstruction.v20 import V20Bundle, build_v20_surface
            from backend.reconstruction.image_io import decode_photo
            from backend.reconstruction.face_analysis import profile_from_segmentation
            raw = self._service.reconstruct(replace(capture, photos=photos))
            masks = {}
            def segment(rgb):
                key = id(rgb)
                if key not in masks:masks[key] = self._service._segmenter.segment_categories(rgb)
                return masks[key]
            prepared = []
            for view in raw.views:
                face = self._service._faces.analyze(view.original_rgb)
                if face is None:face = profile_from_segmentation(view.original_rgb, segment(view.original_rgb))
                if face is None:raise PipelineError('FACE_NOT_FOUND', 'Yüz noktaları bulunamadı.', view.slot)
                prepared.append(SimpleNamespace(slot=view.slot, face=face))
            adapted = self._service._adapt_flame_landmarks(raw, prepared, self._service.last_diagnostics)
            # Cheap landmark-alignment check first: a bad front alignment fails before the expensive surface.
            proxy_result = self.proxy_builder(adapted) if self.proxy_builder is not None else None
            base = decode_photo(capture.photos['base'], 'base') if 'base' in capture.photos else None
            surface = build_v20_surface(raw, self._service.last_model_images, segment,
                                         self._service._faces.analyze, base_rgb=base)
            if self.proxy_fitter is not None:
                # FLAME shape + similarity fitted to the finished V20.2 surface (edit proxy hugs the person).
                proxy_result = self.proxy_fitter(adapted, surface)
            return V20Bundle(raw.reconstruction_id, raw.views, adapted, surface, segment, proxy_result)
        if len(photos) != len(capture.photos):
            logger.info("reconstruction %s: alt açı fotoğrafı şimdilik modele katılmıyor", capture.reconstruction_id)
        return self._service.reconstruct(replace(capture, photos=photos))


class TeamHeadBuilder:
    """Hüsna'nın ``HeadBuilder``'ı; aşama süreleri ve kalite raporu günlüğe yazılır."""

    def __init__(self, builder: Any) -> None:
        self._builder = builder

    def build_glb(self, bundle: VggtBundle) -> bytes:
        try:
            from backend.reconstruction.v20 import V20Bundle
            if isinstance(bundle,V20Bundle):
                result = bundle.proxy_result or self._builder.build_edit_proxy_with_report(bundle.flame_bundle, bundle.surface)
            else:result = self._builder.build_with_report(bundle)
            if isinstance(bundle, V20Bundle):
                from backend.reconstruction.detail_export import export_v20_detail
                final, detail_report = export_v20_detail(bundle, result, self._builder)
                logger.info('reconstruction %s V20 detail: %s', bundle.reconstruction_id, detail_report)
                return final
        except PipelineError as error:
            user_message = _USER_MESSAGES.get(error.code)
            logger.warning("reconstruction %s head builder: %s %s", bundle.reconstruction_id, error.code, error.message)
            if user_message is None:
                raise
            raise PipelineError(error.code, user_message, error.field) from error
        report = result.report
        stages = ", ".join(f"{name} {seconds:.2f}s" for name, seconds in report.get("stage_seconds", {}).items())
        logger.info(
            "reconstruction %s head builder: %s (iyileştirme %s, katsayı %.2f)",
            bundle.reconstruction_id, stages, report.get("refinement_status"), report.get("refinement_factor") or 0.0,
        )
        return result.glb_bytes


def _load_yolo(settings: Settings):
    if not settings.yolo_enabled:
        return None
    from backend.reconstruction.yolo_pose import YoloPose
    logger.info("YOLO26n Pose baş seçimi açık: %s", settings.yolo_model)
    return YoloPose(settings.yolo_model)


def create_team_pipeline(settings: Settings) -> tuple[TeamVggtService, TeamHeadBuilder]:
    """İki modülü açılışta bir kez kurar (VGGT-Ω GPU'ya, FLAME belleğe yüklenir)."""
    if str(settings.vggt_source_dir) not in sys.path and (settings.vggt_source_dir / "vggt_omega").is_dir():
        sys.path.insert(0, str(settings.vggt_source_dir))

    from backend.head_builder.builder import HeadBuilder
    from backend.head_builder.config import HeadBuilderConfig
    from backend.reconstruction.config import ReconstructionConfig
    from backend.reconstruction.service import VggtOmegaService

    started = time.perf_counter()
    service = VggtOmegaService(
        ReconstructionConfig(
            checkpoint_path=settings.vggt_checkpoint,
            face_landmarker_path=settings.face_landmarker,
            head_segmenter_path=settings.head_segmenter,
            device=settings.device,
        ),
        # HeadBuilder FLAME ile eşlenen MediaPipe noktalarını (4, 33, 263, 61, 291, 98, 327) bekler.
        flame_compatible_landmarks=settings.surface_version != 'v20',
        yolo=_load_yolo(settings),
    )
    loaded_vggt = time.perf_counter()
    builder = HeadBuilder(
        HeadBuilderConfig(
            model_path=settings.flame_model,
            embedding_path=settings.flame_embedding,
            uv_atlas_path=settings.flame_uv_atlas,
            texture_resolution=64 if settings.surface_version == 'v20' else 2048,
        )
    )
    logger.info(
        "team pipeline loaded: VGGT-Ω %.1fs, FLAME HeadBuilder %.1fs",
        loaded_vggt - started, time.perf_counter() - loaded_vggt,
    )
    return TeamVggtService(service, surface_version=settings.surface_version,
        proxy_builder=builder.build_edit_proxy_with_report if settings.surface_version == 'v20' else None,
        proxy_fitter=builder.build_edit_proxy_with_report if settings.surface_version == 'v20' else None), TeamHeadBuilder(builder)
