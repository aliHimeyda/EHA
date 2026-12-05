from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SemanticView:

    slot: str
    categories: np.ndarray
    original_categories_model: np.ndarray

    face_mask: np.ndarray
    hair_mask: np.ndarray
    body_skin_mask: np.ndarray
    accessory_mask: np.ndarray

    face_agreement: np.ndarray
    hair_agreement: np.ndarray
    body_skin_agreement: np.ndarray

    content_mask: np.ndarray
    head_mask: np.ndarray

    model_rgb: np.ndarray
    original_to_model_px: np.ndarray

    report: dict


class SemanticAnalyzer:

    def __init__(self, segmenter):

        self.segmenter = segmenter

    def analyze_view(self, view):

        h, w = view.face_mask.shape

        rgb = np.ascontiguousarray(
            view.original_rgb,
            dtype=np.uint8
        )

        transform = np.asarray(
            view.original_to_model_px,
            dtype=np.float32
        )

        model_rgb = cv2.warpPerspective(
            rgb,
            transform,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255)
        )

        content = cv2.warpPerspective(
            np.ones(rgb.shape[:2], dtype=np.uint8),
            transform,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderValue=0
        ).astype(bool)

        original_categories = (
            self.segmenter.segment_categories(rgb)
        )

        if original_categories.shape != rgb.shape[:2]:

            original_categories = cv2.resize(
                original_categories,
                (rgb.shape[1], rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

        original_model = cv2.warpPerspective(
            original_categories,
            transform,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderValue=0
        ).astype(np.uint8)

        categories = (
            self.segmenter.segment_categories(
                model_rgb
            )
        )

        if categories.shape != (h, w):

            categories = cv2.resize(
                categories,
                (w, h),
                interpolation=cv2.INTER_NEAREST
            )

        categories = categories.astype(
            np.uint8, copy=True
        )

        categories[~content] = 0
        original_model[~content] = 0

        hair = (categories == 1) & content
        body_skin = (categories == 2) & content
        face = (categories == 3) & content
        accessory = (categories == 5) & content

        hair_agreement = (
            hair & (original_model == 1)
        )

        face_agreement = (
            face & (original_model == 3)
        )

        body_skin_agreement = (
            body_skin & (original_model == 2)
        )

        head = (
            hair | face | accessory
            | (view.face_mask & content)
        )

        assert not np.any(
            hair_agreement & face_agreement
        )

        assert not np.any(
            hair_agreement & ~content
        )

        def iou(a, b):

            union = np.count_nonzero(a | b)

            if union == 0:
                return None

            return float(
                np.count_nonzero(a & b) / union
            )

        report = {
            "slot": str(view.slot),
            "model_shape": [h, w],
            "content_pixels": int(content.sum()),
            "face_pixels": int(face.sum()),
            "hair_pixels": int(hair.sum()),
            "body_skin_pixels": int(body_skin.sum()),
            "face_agreement_pixels": int(
                face_agreement.sum()
            ),
            "hair_agreement_pixels": int(
                hair_agreement.sum()
            ),
            "hair_iou": iou(
                hair, original_model == 1
            ),
            "face_iou": iou(
                face, original_model == 3
            )
        }

        return SemanticView(
            slot=view.slot,
            categories=categories,
            original_categories_model=original_model,
            face_mask=face,
            hair_mask=hair,
            body_skin_mask=body_skin,
            accessory_mask=accessory,
            face_agreement=face_agreement,
            hair_agreement=hair_agreement,
            body_skin_agreement=body_skin_agreement,
            content_mask=content,
            head_mask=head,
            model_rgb=model_rgb,
            original_to_model_px=transform.copy(),
            report=report
        )

    def analyze_bundle(self, bundle):

        results = {}

        for view in bundle.views:

            if view.slot in results:
                raise ValueError(
                    f"Duplicate view: {view.slot}"
                )

            results[view.slot] = (
                self.analyze_view(view)
            )

        return results
