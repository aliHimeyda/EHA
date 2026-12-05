"""Ekip entegrasyon sözleşmesi v1 · Python ortak tipleri.

Bu dosyadaki tip ve alan adları sözleşmenin 3. ve 4. bölümüyle birebir aynıdır.
Değiştirmeden önce dört kişinin onayı gerekir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

CONTRACT_VERSION = "1.0"

F32 = NDArray[np.float32]
U8 = NDArray[np.uint8]
BoolArray = NDArray[np.bool_]
PhotoSlot = Literal["front", "right_45", "left_45", "right_90", "left_90"]
SourceSlot = Literal["front", "right_45", "left_45", "right_90", "left_90", "video"]
ErrorCode = Literal[
    "MISSING_INPUT", "INVALID_IMAGE", "UNSUPPORTED_INPUT", "FACE_NOT_FOUND",
    "WRONG_VIEW", "IMAGE_BLURRED", "INSUFFICIENT_GEOMETRY",
    "GPU_UNAVAILABLE", "BUILD_FAILED",
]

REQUIRED_PHOTO_SLOTS: tuple[PhotoSlot, ...] = ("front", "right_45", "left_45")
PHOTO_SLOT_ORDER: tuple[PhotoSlot, ...] = ("front", "right_45", "left_45", "right_90", "left_90")

LANDMARK_NAMES: tuple[str, ...] = (
    "nose_tip",
    "eye_outer_right",
    "eye_outer_left",
    "mouth_corner_right",
    "mouth_corner_left",
    "alar_base_right",
    "alar_base_left",
)


class PipelineError(Exception):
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


@dataclass(frozen=True)
class FittedHead:
    vertices_m: F32
    triangles: NDArray[np.uint32]
    uv_coords: F32
    uv_triangles: NDArray[np.uint32]
    head_to_camera: F32
    scale_source: Literal["template_estimate", "measured_reference"]


@dataclass(frozen=True)
class TextureAtlas:
    atlas_rgb: U8
