"""Ekip entegrasyon sözleşmesi v1 · Python ortak tipleri (§2–§3).

Emirhan (VGGT) ve Hüsna (FLAME/GLB) bu tipleri buradan alır:

    from app.contracts import CaptureSet, VggtBundle, PipelineError, ...

Alan adları sözleşmedekiyle aynıdır; değiştirmek sözleşme değişikliğidir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, Protocol, get_args

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
U8 = NDArray[np.uint8]
BoolArray = NDArray[np.bool_]

PhotoSlot = Literal["front", "right_45", "left_45", "right_90", "left_90", "base"]
SourceSlot = Literal["front", "right_45", "left_45", "right_90", "left_90", "base", "video"]
ErrorCode = Literal[
    "MISSING_INPUT", "INVALID_IMAGE", "UNSUPPORTED_INPUT", "FACE_NOT_FOUND",
    "WRONG_VIEW", "IMAGE_BLURRED", "INSUFFICIENT_GEOMETRY",
    "GPU_UNAVAILABLE", "BUILD_FAILED",
]

#: Zorunlu ve isteğe bağlı fotoğraflar; ``VggtBundle.views`` de bu sırayı izler.
REQUIRED_PHOTO_SLOTS: Final[tuple[PhotoSlot, ...]] = ("front", "right_45", "left_45")
#: ``base`` (alt açı, çene altından) sözleşme v1'e eklenen isteğe bağlı alandır; yoksa akış değişmez.
OPTIONAL_PHOTO_SLOTS: Final[tuple[PhotoSlot, ...]] = ("right_90", "left_90", "base")
PHOTO_SLOTS: Final[tuple[PhotoSlot, ...]] = REQUIRED_PHOTO_SLOTS + OPTIONAL_PHOTO_SLOTS
SOURCE_SLOTS: Final[tuple[SourceSlot, ...]] = get_args(SourceSlot)
ERROR_CODES: Final[tuple[ErrorCode, ...]] = get_args(ErrorCode)

#: Yedi yüz noktasının sabit sırası (§3). Sağ/sol anatomik olarak kişinindir.
LANDMARK_ORDER: Final[tuple[str, ...]] = (
    "nose_tip", "eye_outer_right", "eye_outer_left",
    "mouth_corner_right", "mouth_corner_left", "alar_base_right", "alar_base_left",
)

CONTRACT_VERSION: Final = "1.0"
TOPOLOGY_ID: Final = "flame2023_open_v1"
RIG_ID: Final = "nose_v1"


class PipelineError(Exception):
    """Modül hataları. ``message`` kullanıcıya gösterilecek Türkçe açıklamadır."""

    def __init__(self, code: ErrorCode, message: str, field: SourceSlot | None = None):
        super().__init__(message)
        self.code, self.message, self.field = code, message, field


@dataclass(frozen=True)
class MediaFile:
    data: bytes
    content_type: str


@dataclass(frozen=True)
class CaptureSet:
    reconstruction_id: str
    photos: dict[PhotoSlot, MediaFile]
    video: MediaFile | None = None


@dataclass(frozen=True)
class ViewObservation:
    slot: SourceSlot
    frame_time_ms: int | None
    original_rgb: U8
    original_to_model_px: F32
    face_mask: BoolArray
    landmarks_px: F32
    landmark_valid: BoolArray
    camera_k: F32
    world_to_camera: F32
    world_points: F32
    point_confidence: F32


@dataclass(frozen=True)
class VggtBundle:
    reconstruction_id: str
    views: tuple[ViewObservation, ...]


class VggtService(Protocol):
    def reconstruct(self, capture: CaptureSet) -> VggtBundle: ...


class HeadBuilder(Protocol):
    def build_glb(self, bundle: VggtBundle) -> bytes: ...
