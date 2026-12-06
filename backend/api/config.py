"""Ortam ayarları. Değerler ortam değişkenlerinden ya da ``backend/.env`` dosyasından okunur (bkz. ``backend/.env.example``).

Göreli yollar repo köküne göredir. Model dosyaları repoya girmez (kök ``.gitignore``: ``/models/``, ``/weights/``,
``/third_party/``); varsayılan yerleri ``backend/README.md`` kurulum adımlarıyla aynıdır.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

API_ROOT = Path(__file__).resolve().parent
BACKEND_ROOT = API_ROOT.parent
REPO_ROOT = BACKEND_ROOT.parent

#: auto: gerçek hat kuruluysa onu, değilse örnek hattı açar · team: gerçek hat (eksik varsa açılmaz)
#: sample: örnek GLB · custom: EHA_VGGT_SERVICE / EHA_HEAD_BUILDER fabrikaları
PipelineMode = Literal["auto", "team", "sample", "custom"]
PIPELINE_MODES: tuple[PipelineMode, ...] = ("auto", "team", "sample", "custom")


def _load_dotenv(path: Path) -> None:
    """Basit ``KEY=VALUE`` okuyucu; ortamda zaten tanımlı değerleri ezmez."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _float(value: str | None, default: float) -> float:
    try:
        return float(value) if value not in (None, "") else default
    except ValueError:
        return default


def _path(value: str | None, default: Path) -> Path:
    if value is None or value.strip() == "":
        return default
    path = Path(value.strip())
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    pipeline: PipelineMode = "team"
    #: custom kipte servis fabrikaları, "paket.modul:fabrika" biçiminde (argümansız çağrılır)
    vggt_service: str | None = None
    head_builder: str | None = None

    # ---- Gerçek hat (team): Emirhan'ın VGGT-Ω servisi + Hüsna'nın FLAME HeadBuilder'ı
    #: VGGT-Ω-1B-512 ağırlığı (Emirhan'ın modülüyle aynı ortam değişkeni: VGGT_OMEGA_CHECKPOINT)
    vggt_checkpoint: Path = REPO_ROOT / "weights" / "vggt_omega_1b_512.pt"
    #: facebookresearch/vggt-omega kaynak kodu (repoya girmez)
    vggt_source_dir: Path = REPO_ROOT / "third_party" / "vggt-omega"
    face_landmarker: Path = REPO_ROOT / "models" / "face_landmarker.task"
    head_segmenter: Path = REPO_ROOT / "models" / "selfie_multiclass_256x256.tflite"
    flame_model: Path = REPO_ROOT / "models" / "flame" / "FLAME2023Open" / "flame2023_Open.pkl"
    flame_embedding: Path = (
        REPO_ROOT / "models" / "flame" / "mediapipe_landmark_embedding" / "mediapipe_landmark_embedding.npz"
    )
    flame_uv_atlas: Path = REPO_ROOT / "models" / "flame" / "flame_uv_atlas.npz"
    device: str = "cuda"
    surface_version: str = "v20"
    #: YOLO26n Pose baş seçimi: auto (model dosyası varsa açık), true, false
    yolo: str = "auto"
    yolo_model: Path = REPO_ROOT / "models" / "yolo26n-pose.pt"

    @property
    def yolo_enabled(self) -> bool:
        return self.yolo == "true" or (self.yolo == "auto" and self.yolo_model.is_file())

    # ---- Örnek hat (sample)
    sample_glb: Path = API_ROOT / "samples" / "95_real_person.glb"
    #: üretim süresini taklit eden bekleme (arayüzdeki aşamalar görülsün diye)
    sample_delay_seconds: float = 4.0

    enable_video: bool = False
    max_upload_mb: float = 25.0
    cors_origins: tuple[str, ...] = field(
        default=("http://localhost:5173", "http://127.0.0.1:5173"),
    )
    host: str = "127.0.0.1"
    port: int = 8000

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv(BACKEND_ROOT / ".env")
        env = os.environ.get
        mode = (env("EHA_PIPELINE") or "team").strip().lower()
        if mode not in PIPELINE_MODES:
            raise ValueError(f"EHA_PIPELINE yalnızca {', '.join(PIPELINE_MODES)} olabilir (gelen: {mode!r}).")
        origins = env("EHA_CORS_ORIGINS")
        surface_version = (env('EHA_SURFACE_VERSION') or 'v20').strip().lower()
        if surface_version not in ('v20', 'legacy'):
            raise ValueError('EHA_SURFACE_VERSION v20 veya legacy olmalı.')
        return cls(
            pipeline=mode,  # type: ignore[arg-type]
            vggt_service=(env("EHA_VGGT_SERVICE") or "").strip() or None,
            head_builder=(env("EHA_HEAD_BUILDER") or "").strip() or None,
            vggt_checkpoint=_path(env("VGGT_OMEGA_CHECKPOINT"), cls.vggt_checkpoint),
            vggt_source_dir=_path(env("EHA_VGGT_SOURCE_DIR"), cls.vggt_source_dir),
            face_landmarker=_path(env("EHA_FACE_LANDMARKER"), cls.face_landmarker),
            head_segmenter=_path(env("EHA_HEAD_SEGMENTER"), cls.head_segmenter),
            flame_model=_path(env("EHA_FLAME_MODEL"), cls.flame_model),
            flame_embedding=_path(env("EHA_FLAME_EMBEDDING"), cls.flame_embedding),
            flame_uv_atlas=_path(env("EHA_FLAME_UV_ATLAS"), cls.flame_uv_atlas),
            device=(env("EHA_DEVICE") or cls.device).strip(),
            surface_version=surface_version,
            yolo=(env("EHA_YOLO") or "auto").strip().lower(),
            yolo_model=_path(env("EHA_YOLO_MODEL"), cls.yolo_model),
            sample_glb=_path(env("EHA_SAMPLE_GLB"), cls.sample_glb),
            sample_delay_seconds=max(0.0, _float(env("EHA_SAMPLE_DELAY_SECONDS"), cls.sample_delay_seconds)),
            enable_video=_bool(env("EHA_ENABLE_VIDEO"), False),
            max_upload_mb=max(1.0, _float(env("EHA_MAX_UPLOAD_MB"), cls.max_upload_mb)),
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()) if origins else cls().cors_origins,
            host=(env("EHA_HOST") or cls.host).strip(),
            port=int(env("EHA_PORT") or cls.port),
        )
