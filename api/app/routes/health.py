"""``GET /health``: sunucunun ayakta olduğunu ve hangi üretim hattını kullandığını bildirir."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health", summary="Sunucu durumu")
async def health(request: Request) -> dict[str, object]:
    settings = request.app.state.settings
    return {
        "status": "ok",
        "pipeline": request.app.state.pipeline.label,
        "video_enabled": settings.enable_video,
        "max_upload_mb": settings.max_upload_mb,
    }
