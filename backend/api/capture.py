"""Ali'nin girdi denetimi (§2): yükleme alanlarını okur ve ``CaptureSet`` kurar.

Burada yalnızca HTTP düzeyindeki kurallar uygulanır: zorunlu alanlar, boyut sınırı, desteklenen
biçim (JPEG/PNG, içerik baytlarından anlaşılır) ve kapalı video özelliği. Görüntünün açılıp
açılamadığı, yüz/poz/bulanıklık denetimleri Emirhan'ın ``VggtService`` katmanındadır.
"""

from __future__ import annotations

from fastapi import UploadFile

from .config import Settings
from .contracts import OPTIONAL_PHOTO_SLOTS, REQUIRED_PHOTO_SLOTS, CaptureSet, MediaFile, PhotoSlot, PipelineError, SourceSlot
from .errors import SLOT_LABELS

_JPEG = b"\xff\xd8\xff"
_PNG = b"\x89PNG\r\n\x1a\n"
VIDEO_TYPES = ("video/mp4", "video/quicktime", "video/webm")


def sniff_image_type(data: bytes) -> str | None:
    if data.startswith(_JPEG):
        return "image/jpeg"
    if data.startswith(_PNG):
        return "image/png"
    return None


def _is_present(upload: UploadFile | None) -> bool:
    # Tarayıcılar seçilmemiş dosya alanını boş adlı bir parça olarak gönderebilir.
    return upload is not None and bool(upload.filename or upload.size)


async def _read(upload: UploadFile, slot: SourceSlot, settings: Settings) -> bytes:
    limit = settings.max_upload_bytes
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise PipelineError(
            "UNSUPPORTED_INPUT", f"{SLOT_LABELS[slot]} çok büyük; en fazla {settings.max_upload_mb:g} MB olabilir.", slot
        )
    if not data:
        raise PipelineError("INVALID_IMAGE", f"{SLOT_LABELS[slot]} boş görünüyor; dosyayı yeniden seçin.", slot)
    return data


async def _read_photo(upload: UploadFile, slot: PhotoSlot, settings: Settings) -> MediaFile:
    data = await _read(upload, slot, settings)
    content_type = sniff_image_type(data)
    if content_type is None:
        raise PipelineError("UNSUPPORTED_INPUT", f"{SLOT_LABELS[slot]} JPEG veya PNG biçiminde olmalı.", slot)
    return MediaFile(data=data, content_type=content_type)


async def read_capture(
    reconstruction_id: str,
    uploads: dict[SourceSlot, UploadFile | None],
    settings: Settings,
) -> CaptureSet:
    """Alanları sözleşme sırasıyla denetler; ilk sorunlu alan için ``PipelineError`` fırlatır."""
    photos: dict[PhotoSlot, MediaFile] = {}
    for slot in REQUIRED_PHOTO_SLOTS:
        upload = uploads.get(slot)
        if not _is_present(upload):
            raise PipelineError("MISSING_INPUT", f"{SLOT_LABELS[slot]} eksik.", slot)
        photos[slot] = await _read_photo(upload, slot, settings)  # type: ignore[arg-type]

    for slot in OPTIONAL_PHOTO_SLOTS:
        upload = uploads.get(slot)
        if _is_present(upload):
            photos[slot] = await _read_photo(upload, slot, settings)  # type: ignore[arg-type]

    video: MediaFile | None = None
    upload = uploads.get("video")
    if _is_present(upload):
        if not settings.enable_video:
            raise PipelineError("UNSUPPORTED_INPUT", "Video desteği bu sürümde kapalı; yalnızca fotoğraf gönderin.", "video")
        content_type = (upload.content_type or "").split(";")[0].strip().lower()  # type: ignore[union-attr]
        if content_type not in VIDEO_TYPES:
            raise PipelineError("UNSUPPORTED_INPUT", "Video MP4, MOV veya WebM biçiminde olmalı.", "video")
        video = MediaFile(data=await _read(upload, "video", settings), content_type=content_type)  # type: ignore[arg-type]

    return CaptureSet(reconstruction_id=reconstruction_id, photos=photos, video=video)
