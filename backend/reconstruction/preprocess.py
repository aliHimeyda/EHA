"""Yüz merkezli kırpma + VGGT-Ω girdi boyutu + ``original_to_model_px`` matrisi.

Piksel kuralı (sözleşme): x sağa, y aşağı; sol üst piksel merkezi (0,0).
Bir pikselin kenarları merkezin ±0.5 uzağındadır. PIL ``resize`` kenarı kenara eşler, bu yüzden
orijinal piksel x → model pikseli: (x - c0 + 0.5) * sx - 0.5.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

PAD_RGB = (255, 255, 255)  # VGGT-Ω load_fn ile aynı: padding değeri 1.0 (beyaz).


@dataclass(frozen=True)
class CropBox:
    """Orijinal görüntüde tam sayı piksel sınırları: sütun [c0, c0+width), satır [r0, r0+height)."""

    c0: int
    r0: int
    width: int
    height: int


def model_input_shape(image_resolution: int, patch_size: int, aspect_hw: float) -> tuple[int, int]:
    """VGGT-Ω ``balanced`` kuralı: token sayısı ~ (res/patch)^2, kenarlar patch katı."""
    token_number = (image_resolution // patch_size) ** 2
    w_patches = np.sqrt(token_number / aspect_hw)
    h_patches = token_number / w_patches
    return int(max(1, round(h_patches))) * patch_size, int(max(1, round(w_patches))) * patch_size


def face_crop_box(
    bbox_xyxy: np.ndarray, aspect_hw: float, face_scale: float, center_shift_up: float
) -> CropBox:
    x0, y0, x1, y1 = (float(v) for v in bbox_xyxy)
    face_h = max(y1 - y0, 1.0)
    face_w = max(x1 - x0, 1.0)
    crop_h = max(face_h, face_w * aspect_hw) * face_scale
    crop_w = crop_h / aspect_hw
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1) - center_shift_up * face_h
    height = int(round(crop_h))
    width = int(round(crop_w))
    return CropBox(c0=int(round(cx - width / 2.0)), r0=int(round(cy - height / 2.0)), width=width, height=height)


def head_crop_box(head_bbox_xyxy: np.ndarray, aspect_hw: float, head_scale: float,
                  min_width_scale: float = 1.15) -> CropBox:
    """Baş (saç + yüz) kutusundan kırpma: her görünümde baş aynı ölçekte ve ortada kalır."""
    x0, y0, x1, y1 = (float(v) for v in head_bbox_xyxy)
    head_h, head_w = max(y1 - y0, 1.0), max(x1 - x0, 1.0)
    crop_h = max(head_h * head_scale, head_w * min_width_scale * aspect_hw)
    crop_w = crop_h / aspect_hw
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    height, width = int(round(crop_h)), int(round(crop_w))
    return CropBox(c0=int(round(cx - width / 2.0)), r0=int(round(cy - height / 2.0)), width=width, height=height)


def _head_label_at_points(labels: np.ndarray, points: np.ndarray) -> int:
    xy = np.rint(points).astype(int)
    h, w = labels.shape
    inside = ((xy >= 0) & (xy < (w, h))).all(axis=1)
    seen = labels[xy[inside, 1], xy[inside, 0]]
    votes = np.bincount(seen, minlength=2)
    votes[0] = 0
    return int(votes.argmax()) if votes.max() >= 2 else 0


def guided_head_mask(mask: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    selected = _head_label_at_points(labels, points)
    if not selected or stats[selected, cv2.CC_STAT_AREA] < 0.04 * mask.size:
        return None
    return labels == selected


def head_bbox_from_categories(categories: np.ndarray, image_hw: tuple[int, int],
                              head_categories=(1, 3), min_fraction: float = 0.01,
                              *, head_points: np.ndarray | None = None) -> np.ndarray | None:
    """Segmentasyon sınıflarından en büyük baş bileşeninin kutusu (orijinal piksel)."""
    height, width = image_hw
    if categories.shape != (height, width):
        categories = cv2.resize(categories, (width, height), interpolation=cv2.INTER_NEAREST)
    head = np.isin(categories, head_categories).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(head)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if head_points is not None:
        matched = _head_label_at_points(labels, head_points)
        if not matched:
            return None
        largest = matched
    if stats[largest, cv2.CC_STAT_AREA] < min_fraction * height * width:
        return None
    x, y, w, h = (int(v) for v in stats[largest, :4])
    return np.array([x, y, x + w - 1, y + h - 1], dtype=np.float32)


def crop_to_model_matrix(box: CropBox, model_hw: tuple[int, int]) -> np.ndarray:
    model_h, model_w = model_hw
    sx = model_w / box.width
    sy = model_h / box.height
    return np.array(
        [
            [sx, 0.0, (0.5 - box.c0) * sx - 0.5],
            [0.0, sy, (0.5 - box.r0) * sy - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def crop_and_resize(rgb: np.ndarray, box: CropBox, model_hw: tuple[int, int]) -> np.ndarray:
    """Kırpma kutusu görüntü dışına taşarsa beyazla doldurur, sonra bicubic ölçekler."""
    height, width = rgb.shape[:2]
    canvas = np.empty((box.height, box.width, 3), dtype=np.uint8)
    canvas[...] = PAD_RGB
    src_c0, src_r0 = max(box.c0, 0), max(box.r0, 0)
    src_c1, src_r1 = min(box.c0 + box.width, width), min(box.r0 + box.height, height)
    if src_c1 > src_c0 and src_r1 > src_r0:
        canvas[src_r0 - box.r0:src_r1 - box.r0, src_c0 - box.c0:src_c1 - box.c0] = rgb[src_r0:src_r1, src_c0:src_c1]
    model_h, model_w = model_hw
    resized = Image.fromarray(canvas).resize((model_w, model_h), Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.uint8)


def valid_content_mask(rgb_shape: tuple[int, int], box: CropBox, original_to_model: np.ndarray,
                       model_hw: tuple[int, int]) -> np.ndarray:
    """Model pikselinin orijinal fotoğraf içine (padding dışına) düşüp düşmediği."""
    model_h, model_w = model_hw
    inverse = np.linalg.inv(original_to_model.astype(np.float64))
    ys, xs = np.mgrid[0:model_h, 0:model_w]
    ox = inverse[0, 0] * xs + inverse[0, 2]
    oy = inverse[1, 1] * ys + inverse[1, 2]
    height, width = rgb_shape
    return (ox >= -0.5) & (ox <= width - 0.5) & (oy >= -0.5) & (oy <= height - 0.5)


def apply_homogeneous(matrix: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    ones = np.ones((points.shape[0], 1))
    mapped = (matrix.astype(np.float64) @ np.concatenate([points, ones], axis=1).T).T
    return (mapped[:, :2] / mapped[:, 2:3]).astype(np.float32)


def polygon_mask(polygon_px: np.ndarray, model_hw: tuple[int, int]) -> np.ndarray:
    """Model pikselindeki kapalı konturu bool maskeye çevirir (alt piksel hassasiyetli)."""
    model_h, model_w = model_hw
    shift = 4
    points = np.round(np.asarray(polygon_px, dtype=np.float64) * (1 << shift)).astype(np.int32)
    mask = np.zeros((model_h, model_w), dtype=np.uint8)
    cv2.fillPoly(mask, [points.reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8, shift=shift)
    return mask.astype(bool)
