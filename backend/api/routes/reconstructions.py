"""``POST /reconstructions`` (sözleşme §2)."""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, File, Header, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from ..capture import read_capture
from ..config import Settings
from ..contracts import PipelineError
from ..errors import classify_unexpected, new_reconstruction_id
from ..glb import verify_reconstruction_glb
from ..pipeline import ReconstructionPipeline

logger = logging.getLogger("eha.api")
router = APIRouter()

_GLB_RESPONSE = {
    200: {
        "content": {"model/gltf-binary": {}},
        "description": "Dokulu, düzenlenebilir baş modeli. `X-Reconstruction-Id` başlığı GLB içindeki kimlikle aynıdır.",
    },
    415: {"description": "UNSUPPORTED_INPUT"},
    422: {"description": "MISSING_INPUT, INVALID_IMAGE, FACE_NOT_FOUND, WRONG_VIEW, IMAGE_BLURRED, INSUFFICIENT_GEOMETRY"},
    500: {"description": "BUILD_FAILED"},
    503: {"description": "GPU_UNAVAILABLE"},
}


@router.post(
    "/reconstructions",
    response_class=Response,
    responses=_GLB_RESPONSE,
    summary="Üç fotoğraftan dokulu 3B kafa üret",
)
async def create_reconstruction(
    request: Request,
    front: UploadFile | None = File(None, description="Zorunlu · önden, nötr"),
    right_45: UploadFile | None = File(None, description="Zorunlu · baş kişinin sağına ~45°"),
    left_45: UploadFile | None = File(None, description="Zorunlu · baş kişinin soluna ~45°"),
    right_90: UploadFile | None = File(None, description="İsteğe bağlı · sağ profil"),
    left_90: UploadFile | None = File(None, description="İsteğe bağlı · sol profil"),
    base: UploadFile | None = File(None, description="İsteğe bağlı · basal açı (baş geride, burun ucu kaş hizasında; iki burun deliği görünür)"),
    video: UploadFile | None = File(None, description="İsteğe bağlı · yalnızca video desteği açıksa"),
    x_eha_display: str | None = Header(None, description="İsteğe bağlı · görünüm modu: direct, flame, remesh, ict (yoksa EHA_DISPLAY)"),
) -> Response:
    reconstruction_id = new_reconstruction_id()
    request.state.reconstruction_id = reconstruction_id
    settings: Settings = request.app.state.settings
    pipeline: ReconstructionPipeline = request.app.state.pipeline

    started = time.perf_counter()
    capture = await read_capture(
        reconstruction_id,
        {"front": front, "right_45": right_45, "left_45": left_45, "right_90": right_90, "left_90": left_90, "base": base, "video": video},
        settings,
    )
    from backend.reconstruction.display_surface import display_mode, display_mode_override

    def run_with_display():
        # Görünüm modu yalnız bu isteğin iş parçacığında geçerli (sözleşme alanı değil, ek başlık).
        with display_mode_override(x_eha_display):
            return pipeline.run(capture), display_mode()

    try:
        (glb, timings), used_display = await run_in_threadpool(run_with_display)
    except PipelineError:
        raise
    except Exception as error:  # modüllerin sarmadığı hata: GPU belleği → 503, diğerleri → 500
        logger.exception("reconstruction %s failed in pipeline", reconstruction_id)
        raise classify_unexpected(error) from error
    verify_reconstruction_glb(glb, reconstruction_id)
    total = time.perf_counter() - started
    logger.info(
        "reconstruction %s ok: %d photos, %.1f KB, total %.2fs (queue %.2fs, vggt %.2fs, head %.2fs)",
        reconstruction_id, len(capture.photos), len(glb) / 1024, total, timings.queued_s, timings.vggt_s, timings.head_s,
    )
    return Response(
        content=glb,
        media_type="model/gltf-binary",
        headers={
            "X-Reconstruction-Id": reconstruction_id,
            "X-Pipeline": pipeline.kind,
            "X-Surface-Version": getattr(pipeline.vggt_service, 'surface_version', pipeline.kind),
            "X-EHA-Display": used_display,
            "Cache-Control": "no-store",
            "Server-Timing": f"vggt;dur={timings.vggt_s * 1000:.0f}, head;dur={timings.head_s * 1000:.0f}",
        },
    )
