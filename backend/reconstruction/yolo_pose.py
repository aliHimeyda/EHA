"""Optional YOLO head landmarks in original photo coordinates."""

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np


class YoloPose:
    def __init__(self, weights: Path) -> None:
        if not weights.is_file():
            raise FileNotFoundError("YOLO26n-pose ağırlığı bulunamadı.")
        with patch.dict(os.environ, {"YOLO_OFFLINE": "true", "YOLO_CONFIG_DIR": str(weights.parent / "ultralytics")}):
            from ultralytics import YOLO

            self.model = YOLO(str(weights), task="pose")

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        result = self.model.predict(np.ascontiguousarray(rgb[..., ::-1]), device="cpu", imgsz=640,
                                    conf=0.20, verbose=False)[0]
        if result.keypoints is None:
            return np.empty((0, 5, 3), dtype=np.float32)
        # COCO: nose, left eye, right eye, left ear, right ear.
        return result.keypoints.data[:, :5].cpu().numpy()


def match_head(poses: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """Use the YOLO detection that agrees with the selected face."""
    lo, hi = np.asarray(bbox, dtype=float).reshape(2, 2)
    span = np.maximum(hi - lo, 1)
    points = poses[..., :2]
    good = (poses[..., 2] >= 0.32) & np.isfinite(points).all(axis=-1)
    good &= ((points >= lo - span * 0.34) & (points <= hi + span * 0.34)).all(axis=-1)
    matches = np.flatnonzero((good.sum(axis=1) >= 2) & good[:, :3].any(axis=1))
    if not len(matches):
        return np.empty((0, 2), dtype=np.float32)
    score = np.where(good, poses[..., 2], 0).sum(axis=1)
    person = matches[np.argmax(score[matches])]
    return points[person, good[person]]
