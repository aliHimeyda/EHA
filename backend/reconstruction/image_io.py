"""Yüklenen fotoğraf baytlarını güvenli biçimde RGB diziye çevirir."""

from __future__ import annotations

import io
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.contracts import MediaFile, PipelineError, SourceSlot

SUPPORTED_CONTENT_TYPES = {"image/jpeg": "JPEG", "image/jpg": "JPEG", "image/png": "PNG"}
MAX_IMAGE_PIXELS = 60_000_000  # ~60 MP; daha büyüğü bozuk veya kötü niyetli kabul edilir.
MIN_IMAGE_SIDE = 256


def decode_photo(media: MediaFile, slot: SourceSlot) -> np.ndarray:
    """JPEG/PNG baytlarını EXIF yönü uygulanmış ``uint8[Ho,Wo,3]`` sRGB diziye çevirir."""
    content_type = (media.content_type or "").split(";")[0].strip().lower()
    expected_format = SUPPORTED_CONTENT_TYPES.get(content_type)
    if expected_format is None:
        raise PipelineError(
            "UNSUPPORTED_INPUT",
            "Bu dosya biçimi desteklenmiyor. Lütfen JPEG veya PNG yükleyin.",
            slot,
        )
    if not media.data:
        raise PipelineError("INVALID_IMAGE", "Fotoğraf dosyası boş.", slot)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(media.data)) as image:
                if image.format != expected_format:
                    raise PipelineError(
                        "UNSUPPORTED_INPUT",
                        "Dosyanın içeriği bildirilen biçimle uyuşmuyor. Lütfen JPEG veya PNG yükleyin.",
                        slot,
                    )
                width, height = image.size
                if width * height > MAX_IMAGE_PIXELS:
                    raise PipelineError("INVALID_IMAGE", "Fotoğraf çözünürlüğü çok büyük.", slot)
                image.load()
                image = ImageOps.exif_transpose(image)
                image = _to_rgb(image)
                rgb = np.asarray(image, dtype=np.uint8)
    except PipelineError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise PipelineError("INVALID_IMAGE", "Fotoğraf açılamadı veya dosya bozuk.", slot) from exc

    if min(rgb.shape[0], rgb.shape[1]) < MIN_IMAGE_SIDE:
        raise PipelineError(
            "INVALID_IMAGE",
            f"Fotoğraf çok küçük. Kısa kenar en az {MIN_IMAGE_SIDE} piksel olmalı.",
            slot,
        )
    return np.ascontiguousarray(rgb)


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    if image.mode in ("I;16", "I;16B", "I;16L", "I"):
        array = np.asarray(image, dtype=np.float32)
        array = np.clip(np.round(array / 257.0), 0, 255).astype(np.uint8)  # 16 bit → 8 bit
        return Image.fromarray(array).convert("RGB")
    return image.convert("RGB")
