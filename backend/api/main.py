"""FastAPI uygulaması. Repo kökünden: ``python -m backend.api`` ya da ``uvicorn backend.api.main:app``."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings
from .errors import install_error_handlers
from .pipeline import ReconstructionPipeline, build_pipeline
from .routes import health, reconstructions


def create_app(settings: Settings | None = None, pipeline: ReconstructionPipeline | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Model ağırlıkları açılışta bir kez yüklenir (§2); sonraki istekler hazır modeli kullanır.
        app.state.pipeline = pipeline or build_pipeline(settings)
        yield

    app = FastAPI(
        title="3B Burun Simülasyonu API",
        version="1.0.0",
        summary="Üç fotoğraftan dokulu, düzenlenebilir 3B kafa (sözleşme v1).",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        # Farklı origin'den çağrılırsa tarayıcı kimlik başlığını okuyabilsin (§2).
        expose_headers=["X-Reconstruction-Id", "X-Pipeline", "X-Surface-Version", "X-EHA-Display"],
    )
    install_error_handlers(app)
    app.include_router(reconstructions.router)
    app.include_router(health.router)
    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
