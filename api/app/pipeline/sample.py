"""Geliştirme hattı: Emirhan ve Hüsna'nın modülleri gelene kadar uçtan uca akışı çalıştırır.

* ``SampleVggtService`` fotoğrafları gerçekten açar (bozuk dosya → ``INVALID_IMAGE``), EXIF yönünü
  uygular ve sözleşme biçiminde bir ``VggtBundle`` döndürür. Geometri tahmini yapmaz: 3B alanlar
  doğru şekil ve türde ama boş/birim değerlerdir.
* ``SampleHeadBuilder`` örnek kişinin dokulu GLB'sini döndürür; yalnızca
  ``nose_editor.reconstruction_id`` alanını bu isteğin kimliğiyle değiştirir. İsteğe bağlı bekleme,
  arayüzdeki üretim aşamalarının görülebilmesi içindir.

Sözleşme, entegrasyon başında Ali'nin örnek GLB ile çalışmasını öngörür (§8 "Paralel çalışmak için ilk teslimler").
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ..contracts import PHOTO_SLOTS, LANDMARK_ORDER, CaptureSet, PipelineError, VggtBundle, ViewObservation
from ..errors import SLOT_LABELS
from ..glb import parse_glb, verify_reconstruction_glb, with_reconstruction_id, nose_editor_metadata

#: Örnek hattın "model piksel" çözünürlüğü (gerçek VGGT girdisi değildir).
_MODEL_SIDE = 32


class SampleVggtService:
    def reconstruct(self, capture: CaptureSet) -> VggtBundle:
        views: list[ViewObservation] = []
        for slot in PHOTO_SLOTS:
            media = capture.photos.get(slot)
            if media is None:
                continue
            try:
                with Image.open(io.BytesIO(media.data)) as image:
                    image.load()
                    rgb = np.ascontiguousarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
            except (UnidentifiedImageError, OSError, ValueError) as error:
                raise PipelineError("INVALID_IMAGE", f"{SLOT_LABELS[slot]} açılamadı; dosya bozuk olabilir.", slot) from error
            views.append(_placeholder_view(slot, rgb))
        return VggtBundle(reconstruction_id=capture.reconstruction_id, views=tuple(views))


def _placeholder_view(slot, rgb: np.ndarray) -> ViewObservation:
    h = w = _MODEL_SIDE
    ho, wo = rgb.shape[:2]
    to_model = np.array([[w / wo, 0, 0], [0, h / ho, 0], [0, 0, 1]], dtype=np.float32)
    camera_k = np.array([[w, 0, (w - 1) / 2], [0, h, (h - 1) / 2], [0, 0, 1]], dtype=np.float32)
    world_to_camera = np.hstack([np.eye(3, dtype=np.float32), np.zeros((3, 1), dtype=np.float32)])
    return ViewObservation(
        slot=slot,
        frame_time_ms=None,
        original_rgb=rgb,
        original_to_model_px=to_model,
        face_mask=np.zeros((h, w), dtype=np.bool_),
        landmarks_px=np.zeros((len(LANDMARK_ORDER), 2), dtype=np.float32),
        landmark_valid=np.zeros(len(LANDMARK_ORDER), dtype=np.bool_),
        camera_k=camera_k,
        world_to_camera=world_to_camera,
        world_points=np.zeros((h, w, 3), dtype=np.float32),
        point_confidence=np.zeros((h, w), dtype=np.float32),
    )


class SampleHeadBuilder:
    def __init__(self, glb_path: Path, *, delay_seconds: float = 0.0) -> None:
        if not glb_path.is_file():
            raise FileNotFoundError(f"Örnek GLB bulunamadı: {glb_path}")
        self._glb = glb_path.read_bytes()
        nose_editor_metadata(parse_glb(self._glb))  # açılışta biçimi doğrula
        self._delay = delay_seconds

    def build_glb(self, bundle: VggtBundle) -> bytes:
        if self._delay:
            time.sleep(self._delay)
        glb = with_reconstruction_id(self._glb, bundle.reconstruction_id)
        verify_reconstruction_glb(glb, bundle.reconstruction_id)
        return glb
