"""MediaPipe yüz noktası ve baş segmentasyon modellerini repo kökündeki models/ altına indirir.

Çalıştırma (Windows host, repo kökünde):
    .venv\\Scripts\\python.exe tools\\reconstruction\\download_mediapipe_models.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODELS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/"
        "face_landmarker.task"
    ),
    "selfie_multiclass_256x256.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/"
        "selfie_multiclass_256x256.tflite"
    ),
}


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in MODELS.items():
        target = MODELS_DIR / name
        if target.is_file() and target.stat().st_size > 0:
            print(f"var: {target}")
        else:
            print(f"indiriliyor: {url}")
            temporary = target.with_suffix(target.suffix + ".part")
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        print(f"  {target.stat().st_size} bayt  sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
