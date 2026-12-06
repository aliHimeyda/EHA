"""API katmanının sözleşme tipleri.

Ortak tipler ekibin ``backend/contracts.py`` dosyasından gelir (tek kaynak); böylece Emirhan'ın
``VggtOmegaService`` ve Hüsna'nın ``HeadBuilder`` modüllerinin fırlattığı ``PipelineError`` ile
API'nin yakaladığı aynı sınıftır ve aradaki nesneler dönüştürülmeden geçer.

Burada yalnızca HTTP katmanına ait ekler durur: ``base`` (alt açı) fotoğraf alanı, ``video``
dahil kaynak alanları ve GLB denetiminin beklediği kimlikler.
"""

from __future__ import annotations

from typing import Final, Literal, get_args

from backend.contracts import (
    CONTRACT_VERSION,
    LANDMARK_NAMES,
    PHOTO_SLOT_ORDER as PIPELINE_PHOTO_SLOTS,
    CaptureSet,
    ErrorCode,
    HeadBuilder,
    MediaFile,
    PipelineError,
    VggtBundle,
    VggtService,
    ViewObservation,
)

__all__ = [
    "CONTRACT_VERSION", "LANDMARK_NAMES", "PIPELINE_PHOTO_SLOTS", "CaptureSet", "ErrorCode", "HeadBuilder",
    "MediaFile", "PipelineError", "VggtBundle", "VggtService", "ViewObservation",
    "PhotoSlot", "SourceSlot", "REQUIRED_PHOTO_SLOTS", "OPTIONAL_PHOTO_SLOTS", "PHOTO_SLOTS", "SOURCE_SLOTS",
    "ERROR_CODES", "TOPOLOGY_ID", "RIG_ID",
]

#: HTTP'den kabul edilen fotoğraf alanları. ``base`` (alt açı, çene altından) sözleşme v1'e
#: eklenen isteğe bağlı alandır; üretim hattı henüz kullanmadığı için modüllere iletilmez.
PhotoSlot = Literal["front", "right_45", "left_45", "right_90", "left_90", "base"]
SourceSlot = Literal["front", "right_45", "left_45", "right_90", "left_90", "base", "video"]

REQUIRED_PHOTO_SLOTS: Final[tuple[PhotoSlot, ...]] = ("front", "right_45", "left_45")
OPTIONAL_PHOTO_SLOTS: Final[tuple[PhotoSlot, ...]] = ("right_90", "left_90", "base")
PHOTO_SLOTS: Final[tuple[PhotoSlot, ...]] = REQUIRED_PHOTO_SLOTS + OPTIONAL_PHOTO_SLOTS
SOURCE_SLOTS: Final[tuple[SourceSlot, ...]] = get_args(SourceSlot)
ERROR_CODES: Final[tuple[ErrorCode, ...]] = get_args(ErrorCode)

#: GLB içindeki ``nose_editor`` kimlikleri (sözleşme §4).
TOPOLOGY_ID: Final = "flame2023_open_v1"
RIG_ID: Final = "nose_v1"
