"""Sözleşme §2 hata sözlüğü: ``PipelineError`` → HTTP durumu + ``ApiErrorEnvelope``.

Tüm 4xx/5xx yanıtlar aynı JSON biçimindedir; FastAPI'nin kendi doğrulama hataları da çevrilir.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .contracts import SOURCE_SLOTS, ErrorCode, PipelineError, SourceSlot

logger = logging.getLogger("eha.api")

HTTP_STATUS: dict[ErrorCode, int] = {
    "MISSING_INPUT": 422,
    "INVALID_IMAGE": 422,
    "UNSUPPORTED_INPUT": 415,
    "FACE_NOT_FOUND": 422,
    "WRONG_VIEW": 422,
    "IMAGE_BLURRED": 422,
    "INSUFFICIENT_GEOMETRY": 422,
    "GPU_UNAVAILABLE": 503,
    "BUILD_FAILED": 500,
}

SLOT_LABELS: dict[SourceSlot, str] = {
    "front": "Ön fotoğraf",
    "right_45": "Sağ çapraz fotoğraf",
    "left_45": "Sol çapraz fotoğraf",
    "right_90": "Sağ profil fotoğrafı",
    "left_90": "Sol profil fotoğrafı",
    "base": "Basal (burun tabanı) fotoğrafı",
    "video": "Video",
}


def new_reconstruction_id() -> str:
    """Standart, küçük harfli UUID metni (§2)."""
    return str(uuid.uuid4())


def request_reconstruction_id(request: Request) -> str:
    """İsteğe atanmış kimlik; rota çalışmadan oluşan hatalarda yenisi üretilir."""
    rid = getattr(request.state, "reconstruction_id", None)
    if not rid:
        rid = new_reconstruction_id()
        request.state.reconstruction_id = rid
    return rid


def error_response(code: ErrorCode, message: str, field: SourceSlot | None, reconstruction_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=HTTP_STATUS[code],
        content={"error": {"code": code, "message": message, "field": field, "reconstruction_id": reconstruction_id}},
        headers={"X-Reconstruction-Id": reconstruction_id, "Cache-Control": "no-store"},
    )


def classify_unexpected(error: BaseException) -> PipelineError:
    """Modüllerin sarmadığı hatalar: GPU belleği yetmezse 503, diğerleri 500."""
    name = type(error).__name__
    if name in ("OutOfMemoryError", "CudaError") or "CUDA out of memory" in str(error):
        return PipelineError("GPU_UNAVAILABLE", "GPU şu anda kullanılamıyor veya bellek yetmedi. Biraz sonra yeniden deneyin.")
    return PipelineError("BUILD_FAILED", "Model oluşturulurken beklenmeyen bir hata oluştu.")


def _validation_field(errors: list[dict[str, Any]]) -> SourceSlot | None:
    for item in errors:
        for part in item.get("loc", ()):
            if part in SOURCE_SLOTS:
                return part  # type: ignore[return-value]
    return None


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(PipelineError)
    async def _pipeline_error(request: Request, error: PipelineError) -> JSONResponse:
        rid = request_reconstruction_id(request)
        logger.info("reconstruction %s rejected: %s (%s): %s", rid, error.code, error.field, error.message)
        return error_response(error.code, error.message, error.field, rid)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        # Ör. dosya alanına metin gönderildi ya da gövde multipart değil.
        field = _validation_field(list(error.errors()))
        if field is None:
            message = "İstek multipart/form-data biçiminde front, right_45 ve left_45 dosyalarını içermeli."
            return error_response("MISSING_INPUT", message, None, request_reconstruction_id(request))
        return error_response(
            "INVALID_IMAGE", f"{SLOT_LABELS[field]} alanı bir dosya olmalı.", field, request_reconstruction_id(request)
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, error: Exception) -> JSONResponse:
        rid = request_reconstruction_id(request)
        logger.exception("reconstruction %s failed unexpectedly", rid)
        mapped = classify_unexpected(error)
        return error_response(mapped.code, mapped.message, None, rid)
