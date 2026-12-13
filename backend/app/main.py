"""FastAPI application: Multi-Modal Fake Content Detection and Verification System.

Run (from ``backend/``):  ``uvicorn app.main:app --host 127.0.0.1 --port 8000``
"""

from __future__ import annotations

import inspect
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .api import routes_analyze, routes_history, routes_system
from .core import concurrency
from .core.config import get_settings
from .core.errors import AppError
from .core.logging import configure_logging, redact
from .database import repository as repo
from .database.session import dispose, init_engine
from .services.job_manager import init_job_manager
from .services.orchestration_service import init_orchestrator

log = logging.getLogger("app")
API_PREFIX = "/api/v1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    init_engine(settings.resolved_database_url)
    concurrency.configure(settings.max_concurrent_inference)
    jm = init_job_manager(settings.job_workers)
    orch = init_orchestrator(settings)
    n = repo.mark_interrupted()
    if n:
        log.warning("%d unfinished job(s) from a previous run were marked as failed", n)
    purged = orch.purge_expired()
    if purged:
        log.info("retention: removed %d analyses older than %d days", purged, settings.retention_days)
    for mod, st in (("image", orch.image.model.availability()), ("video", orch.video.model.availability())):
        log.info("%s model: %s (%s)", mod, st[0], st[1])
    log.info("text verification: %s", orch.text.status()["state"])
    yield
    jm.shutdown()
    dispose()


def _error(status: int, code: str, message: str, details=None) -> JSONResponse:
    body = {"error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(status_code=status, content=body)


def _telemetry_kwargs() -> dict:
    """Turn off FastAPI's built-in OpenTelemetry instrumentation (FastAPI >= 0.165).

    The app does not use it, and FastAPI 0.165.x calls ``opentelemetry._logs.get_logger`` with
    positional arguments that opentelemetry-api 1.46 no longer accepts, so every request failed with
    ``TypeError: get_logger() takes 1 positional argument``. Older FastAPI versions have no
    ``telemetry`` parameter, so it is only passed when it exists.
    """
    if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
        return {
            "telemetry": {
                "tracing": False,
                "metrics": False,
                "logs": False,
                "auto_configure": False,
            }
        }
    return {}


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
        docs_url=f"{API_PREFIX}/docs",
        openapi_url=f"{API_PREFIX}/openapi.json",
        description=(
            "Integrates three existing detectors: evidence-based text verification, "
            "ResNet50+CBAM+SRM image deepfake detection, and EfficientNetV2B0+BiGRU video "
            "manipulation detection. Scores from different engines are never combined."
        ),
        **_telemetry_kwargs(),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def _app_error(_req: Request, exc: AppError):
        return _error(exc.status_code, exc.code, redact(exc.message), exc.details)

    @app.exception_handler(RequestValidationError)
    async def _validation(_req: Request, exc: RequestValidationError):
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg")} for e in exc.errors()[:10]]
        return _error(422, "INVALID_REQUEST", "The request is invalid.", details)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_req: Request, exc: StarletteHTTPException):
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 413: "FILE_TOO_LARGE"}.get(exc.status_code, "HTTP_ERROR")
        return _error(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _unhandled(_req: Request, exc: Exception):
        log.exception("unhandled error")
        return _error(500, "INTERNAL_ERROR", "An unexpected server error occurred.")

    for r in (routes_system.router, routes_analyze.router, routes_history.router):
        app.include_router(r, prefix=API_PREFIX)

    _mount_frontend(app, settings.frontend_dist if settings.serve_frontend else None)
    return app


def _mount_frontend(app: FastAPI, dist: Path | None) -> None:
    """Serve the built React app (frontend/dist) with SPA fallback, if it exists."""
    if dist is None or not (dist / "index.html").is_file():
        @app.get("/", include_in_schema=False)
        def _root():
            return {"message": "API is running. Open /api/v1/docs, or start the frontend dev server "
                               "(npm run dev in frontend/)."}
        return

    root = dist.resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    def _spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (root / full_path).resolve()
        if full_path and root in candidate.parents and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(root / "index.html")


app = create_app()