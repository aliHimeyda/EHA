"""VGGT-Ω-1B-512 ağırlıklarını güvenli yükler ve tek ileri geçişi çalıştırır."""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.contracts import PipelineError
from backend.reconstruction.config import DEVELOPMENT_ROOT

logger = logging.getLogger(__name__)

_VGGT_OMEGA_SRC = DEVELOPMENT_ROOT / "third_party" / "vggt-omega"


def _import_vggt_omega():
    try:
        import vggt_omega  # noqa: F401
    except ImportError:
        if str(_VGGT_OMEGA_SRC) not in sys.path:
            sys.path.insert(0, str(_VGGT_OMEGA_SRC))
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.pose_enc import encoding_to_camera

    return VGGTOmega, encoding_to_camera


@dataclass(frozen=True)
class RawPrediction:
    """CPU üzerinde float32 ham çıktılar. S = görünüm sayısı."""

    depth: np.ndarray  # [S,H,W]
    depth_conf: np.ndarray  # [S,H,W]
    camera_k: np.ndarray  # [S,3,3]
    world_to_camera: np.ndarray  # [S,3,4] OpenCV, kamera-dünya
    inference_ms: float
    peak_vram_gb: float


class VggtOmegaRunner:
    def __init__(self, checkpoint_path: Path, device: str = "cuda", aggregator_weight_dtype: str = "auto") -> None:
        import torch

        if not torch.cuda.is_available():
            raise PipelineError("GPU_UNAVAILABLE", "Sunucuda kullanılabilir GPU bulunamadı.")
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"VGGT-Ω ağırlığı bulunamadı: {checkpoint_path}")

        VGGTOmega, self._encoding_to_camera = _import_vggt_omega()
        self._torch = torch
        self._device = torch.device(device)
        self._lock = threading.Lock()

        started = time.perf_counter()
        model = VGGTOmega().eval()
        # weights_only=True: pickle içinde yalnız tensör ve OrderedDict kabul edilir, kod çalışmaz.
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state_dict, strict=True)
        del state_dict

        total_vram_gb = torch.cuda.get_device_properties(self._device).total_memory / 1024**3
        dtype_choice = aggregator_weight_dtype
        if dtype_choice == "auto":
            # Ölçüm (RTX 4060 8 GB, 5 görünüm 592x448): fp32 tepe 5.1 GB; bf16 3.4 GB ama odakta ~%1 sapma.
            dtype_choice = "bfloat16" if total_vram_gb < 7 else "float32"
        if dtype_choice == "bfloat16":
            if not torch.cuda.is_bf16_supported():
                dtype_choice = "float16"
            # Aggregator zaten autocast altında bf16 hesaplar; ağırlığı da bf16 tutmak ~2 GB VRAM kazandırır.
            # Kamera ve yoğun başlıklar fp32 kalır (orijinal kodda autocast kapalı çalışırlar).
            # Yalnız parametreler; RoPE periyotları ve normalizasyon buffer'ları fp32 kalır.
            target_dtype = getattr(torch, dtype_choice)
            for parameter in model.aggregator.parameters():
                parameter.data = parameter.data.to(target_dtype)
        self.aggregator_weight_dtype = dtype_choice

        try:
            self._model = model.to(self._device)
        except torch.cuda.OutOfMemoryError as exc:
            raise PipelineError("GPU_UNAVAILABLE", "Model GPU belleğine sığmadı.") from exc
        torch.cuda.synchronize(self._device)
        logger.info(
            "VGGT-Ω yüklendi: %.1f s, aggregator=%s, VRAM %.2f GB / %.1f GB",
            time.perf_counter() - started, dtype_choice,
            torch.cuda.memory_allocated(self._device) / 1024**3, total_vram_gb,
        )

    def predict(self, images_uint8: np.ndarray) -> RawPrediction:
        """``images_uint8[S,H,W,3]`` (RGB, aynı boyut) → kamera ve derinlik."""
        torch = self._torch
        if images_uint8.ndim != 4 or images_uint8.shape[-1] != 3:
            raise ValueError(f"Beklenen [S,H,W,3], gelen {images_uint8.shape}")
        num_views, height, width, _ = images_uint8.shape

        with self._lock:
            try:
                torch.cuda.reset_peak_memory_stats(self._device)
                images = torch.from_numpy(np.ascontiguousarray(images_uint8)).to(self._device)
                images = images.permute(0, 3, 1, 2).float().div_(255.0)
                started = time.perf_counter()
                with torch.inference_mode():
                    predictions = self._model(images)
                    extrinsics, intrinsics = self._encoding_to_camera(predictions["pose_enc"], (height, width))
                torch.cuda.synchronize(self._device)
                inference_ms = (time.perf_counter() - started) * 1000.0
                result = RawPrediction(
                    depth=predictions["depth"][0, ..., 0].float().cpu().numpy(),
                    depth_conf=predictions["depth_conf"][0].float().cpu().numpy(),
                    camera_k=intrinsics[0].float().cpu().numpy(),
                    world_to_camera=extrinsics[0].float().cpu().numpy(),
                    inference_ms=inference_ms,
                    peak_vram_gb=torch.cuda.max_memory_allocated(self._device) / 1024**3,
                )
            except torch.cuda.OutOfMemoryError as exc:
                raise PipelineError(
                    "GPU_UNAVAILABLE", "GPU belleği yetmedi. Lütfen biraz sonra tekrar deneyin."
                ) from exc
            except RuntimeError as exc:
                if "CUDA" in str(exc) or "cuda" in str(exc):
                    raise PipelineError("GPU_UNAVAILABLE", "GPU şu anda kullanılamıyor.") from exc
                raise
            finally:
                predictions = None  # noqa: F841
                torch.cuda.empty_cache()

        if result.depth.shape != (num_views, height, width):
            raise RuntimeError(f"Beklenmeyen derinlik şekli {result.depth.shape}")
        return result
