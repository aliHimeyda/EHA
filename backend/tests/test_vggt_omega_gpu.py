"""Gerçek VGGT-Ω-1B-512 ağırlığıyla duman testi. Yüz gerektirmez: repo örnek videosundan 3 kare kullanır.

Çalıştırma: .venv\\Scripts\\python.exe -m pytest -m gpu -s
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from backend.reconstruction import geometry, preprocess
from backend.reconstruction.config import DEVELOPMENT_ROOT, ReconstructionConfig

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

CONFIG = ReconstructionConfig()
VIDEO = DEVELOPMENT_ROOT / "third_party" / "vggt-omega" / "examples" / "lake_speedboat.mp4"

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA yok"),
    pytest.mark.skipif(not Path(CONFIG.checkpoint_path).is_file(), reason="ağırlık yok"),
    pytest.mark.skipif(not VIDEO.is_file(), reason="örnek video yok"),
]


def video_frames(count: int, model_hw) -> np.ndarray:
    capture = cv2.VideoCapture(str(VIDEO))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for index in np.linspace(0, total * 0.5, count).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        assert ok
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        crop_w = int(round(h / CONFIG.crop_aspect_hw))
        box = preprocess.CropBox((w - crop_w) // 2, 0, crop_w, h)
        frames.append(preprocess.crop_and_resize(rgb, box, model_hw))
    capture.release()
    return np.stack(frames)


@pytest.fixture(scope="module")
def runner():
    from backend.reconstruction.vggt_omega_runner import VggtOmegaRunner

    dtype = os.environ.get("VGGT_AGG_DTYPE", CONFIG.aggregator_weight_dtype)
    return VggtOmegaRunner(CONFIG.checkpoint_path, aggregator_weight_dtype=dtype)


def test_forward_shapes_memory_and_geometry(runner):
    model_hw = preprocess.model_input_shape(CONFIG.image_resolution, CONFIG.patch_size, CONFIG.crop_aspect_hw)
    for num_views in (3, 5):
        images = video_frames(num_views, model_hw)
        raw = runner.predict(images)
        H, W = model_hw
        print(f"\n{num_views} görünüm {model_hw}: {raw.inference_ms:.0f} ms, tepe VRAM {raw.peak_vram_gb:.2f} GB, "
              f"aggregator={runner.aggregator_weight_dtype}")
        assert raw.depth.shape == (num_views, H, W) and raw.depth_conf.shape == (num_views, H, W)
        assert raw.camera_k.shape == (num_views, 3, 3) and raw.world_to_camera.shape == (num_views, 3, 4)
        assert np.isfinite(raw.depth).all() and (raw.depth > 0).all() and (raw.depth_conf >= 1).all()
        # ilk kamera referans: birim dönüşüm
        assert np.allclose(raw.world_to_camera[0, :, :3], np.eye(3), atol=1e-3)
        assert np.allclose(raw.world_to_camera[0, :, 3], 0, atol=1e-3)

        world = geometry.unproject_depth(raw.depth, raw.camera_k, raw.world_to_camera)
        ys, xs = np.mgrid[0:H:37, 0:W:29]
        for s in range(num_views):
            pts = world[s, ys, xs].reshape(-1, 3)
            pixels, z = geometry.project_points(pts, raw.camera_k[s], raw.world_to_camera[s])
            assert np.allclose(pixels, np.stack([xs.ravel(), ys.ravel()], 1), atol=0.05)
        print("  kamera merkezleri:", np.round([geometry.camera_center(e) for e in raw.world_to_camera], 3).tolist())
        print("  derinlik medyan:", np.round(np.median(raw.depth, axis=(1, 2)), 3).tolist(),
              " güven medyan:", np.round(np.median(raw.depth_conf, axis=(1, 2)), 2).tolist())
