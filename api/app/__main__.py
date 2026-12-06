"""``python -m app``: ayarlardaki adres ve portta sunucuyu başlatır."""

import uvicorn

from .config import Settings

if __name__ == "__main__":
    settings = Settings.from_env()
    uvicorn.run("app.main:app", host=settings.host, port=settings.port)
