# ──────────────────────────────────────────────────────────────
# app/main.py — FastAPI Application Factory
# Assembles the STT inference service.
# Wires up:
#   • Global application state (settings, model registry, service)
#   • Lifespan events (startup preload/warmup, shutdown cleanup)
#   • Global exception handlers (mapping AppError to JSON)
#   • API routers (/health, /v1/stt)
# ──────────────────────────────────────────────────────────────

"""FastAPI application factory and entrypoint."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import health, stt
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logger import configure_logging, get_logger
from app.models.loaders import build_model_registry
from app.services.stt_service import STTService

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown events."""

    settings: Settings = app.state.settings
    configure_logging(settings.log_level)
    logger.info("app_starting", version=settings.app_version, env=settings.environment)

    registry = build_model_registry(settings)
    app.state.model_registry = registry

    app.state.stt_service = STTService(registry=registry, settings=settings)

    if settings.load_models_on_startup:
        logger.info("app_preloading_models")
        registry.preload()

        if settings.warmup_on_startup:
            logger.info("app_warming_up_models")
            registry.warmup()

    logger.info("app_ready")
    yield

    logger.info("app_shutting_down")


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""

    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )

    app.state.settings = settings

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        """Map internal AppErrors to standardized JSON API responses."""

        from app.core.errors import ErrorEnvelope

        envelope = ErrorEnvelope(
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=envelope.to_dict(),
        )

    app.include_router(health.router)
    app.include_router(stt.router)

    return app


app = create_app()
