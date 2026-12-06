from __future__ import annotations

import io
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.config import Settings
from backend.api.main import create_app
from backend.api.pipeline import ReconstructionPipeline


def image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (64, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 150, 120)).save(buffer, fmt)
    return buffer.getvalue()


def photo_files(*slots: str) -> dict[str, tuple[str, bytes, str]]:
    return {slot: (f"{slot}.jpg", image_bytes(), "image/jpeg") for slot in slots}


REQUIRED = ("front", "right_45", "left_45")


@pytest.fixture
def settings() -> Settings:
    return Settings(pipeline="sample", sample_delay_seconds=0)


def make_client(settings: Settings, pipeline: ReconstructionPipeline | None = None) -> TestClient:
    return TestClient(create_app(settings, pipeline), raise_server_exceptions=False)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with make_client(settings) as test_client:
        yield test_client
