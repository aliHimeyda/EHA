"""``GET /health``: sunucunun ayakta olduğunu ve hangi üretim hattını kullandığını bildirir."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health", summary="Sunucu durumu")
async def health(request: Request) -> dict[str, object]:
    settings = request.app.state.settings
    pipeline = request.app.state.pipeline
    revision = None
    if getattr(pipeline.vggt_service,'surface_version',None) == 'v20':
        from backend.reconstruction.v20 import SURFACE_REVISION
        revision = SURFACE_REVISION
    return {
        "status": "ok",
        "pipeline": pipeline.label,
        "pipeline_kind": pipeline.kind,
        "surface_version": getattr(pipeline.vggt_service, 'surface_version', 'sample' if pipeline.kind == 'sample' else 'custom'),
        "surface_revision":revision,
        #: auto kipinde gerçek hattın açılmama nedenleri (dosya yolu, paket, GPU)
        "missing": list(pipeline.missing),
        "video_enabled": settings.enable_video,
        "max_upload_mb": settings.max_upload_mb,
    }
