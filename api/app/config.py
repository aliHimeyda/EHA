"""Ortam ayarları. Değerler ortam değişkenlerinden ya da ``api/.env`` dosyasından okunur (bkz. ``.env.example``)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

API_ROOT = Path(__file__).resolve().parent.parent

PipelineMode = Literal["sample", "custom"]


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


@dataclass(frozen=True)
class Settings:
    #: sample: örnek GLB ile geliştirme hattı · custom: Emirhan + Hüsna'nın servisleri
    pipeline: PipelineMode = "sample"
    #: custom kipte servis fabrikaları, "paket.modul:fabrika" biçiminde (argümansız çağrılır)
    vggt_service: str | None = None
    head_builder: str | None = None
    #: sample kipinde döndürülen model ve üretim süresini taklit eden bekleme
    sample_glb: Path = API_ROOT / "samples" / "95_real_person.glb"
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
        _load_dotenv(API_ROOT / ".env")
        env = os.environ.get
        mode = (env("EHA_PIPELINE") or "sample").strip().lower()
        if mode not in ("sample", "custom"):
            raise ValueError(f"EHA_PIPELINE yalnızca 'sample' ya da 'custom' olabilir (gelen: {mode!r}).")
        sample = env("EHA_SAMPLE_GLB")
        origins = env("EHA_CORS_ORIGINS")
        return cls(
            pipeline=mode,  # type: ignore[arg-type]
            vggt_service=(env("EHA_VGGT_SERVICE") or "").strip() or None,
            head_builder=(env("EHA_HEAD_BUILDER") or "").strip() or None,
            sample_glb=(API_ROOT / sample).resolve() if sample else cls.sample_glb,
            sample_delay_seconds=max(0.0, _float(env("EHA_SAMPLE_DELAY_SECONDS"), cls.sample_delay_seconds)),
            enable_video=_bool(env("EHA_ENABLE_VIDEO"), False),
            max_upload_mb=max(1.0, _float(env("EHA_MAX_UPLOAD_MB"), cls.max_upload_mb)),
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()) if origins else cls().cors_origins,
            host=(env("EHA_HOST") or cls.host).strip(),
            port=int(env("EHA_PORT") or cls.port),
        )
