"""FastAPI application factory with lifespan model loading."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from thoth.api.v1.routes import router
from thoth.core.config import settings
from thoth.core.models import load_all_models

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load ML models on startup; log shutdown on teardown."""
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    await load_all_models(settings)
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Application factory — returns a configured FastAPI instance."""
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Offline vehicle recognition API — plates, type, color, make/model",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router, prefix="/api/v1")

    return app


app = create_app()


def start() -> None:
    """Entry-point used by the `thoth` CLI script defined in pyproject.toml."""
    import uvicorn

    uvicorn.run(
        "thoth.api.main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,  # Single worker to share model memory
        log_level="debug" if settings.debug else "info",
    )
