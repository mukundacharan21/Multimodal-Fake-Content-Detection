"""Health, model availability and public configuration."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from ..core.config import get_settings
from ..services.orchestration_service import get_orchestrator
from ..utils.files import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

router = APIRouter(tags=["system"])


@router.get("/health", summary="Liveness and database check")
def health() -> dict:
    from sqlalchemy import text

    from ..database.session import get_engine

    db_ok = True
    try:
        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
    except Exception:                
        db_ok = False
    s = get_settings()
    return {"status": "ok" if db_ok else "degraded", "database": "ok" if db_ok else "error",
            "version": s.app_version, "app": s.app_name}


@router.get("/models/status", summary="Availability of each detection engine (never includes secrets)")
def models_status() -> dict:
    return get_orchestrator().models_status()


@router.post("/models/{modality}/load", summary="Load a model now instead of on first use")
async def load_model(modality: Literal["text", "image", "video"]) -> dict:
    return await run_in_threadpool(get_orchestrator().preload, modality)


@router.get("/config", summary="Public limits and supported formats for the UI")
def public_config() -> dict:
    s = get_settings()
    max_chars, min_chars = s.max_text_chars, 25
    try:                                                                                          
        ts = get_orchestrator().text.settings()
        max_chars, min_chars = ts.max_article_chars, ts.min_article_chars
    except Exception:                
        pass
    return {
        "max_image_upload_mb": s.max_image_upload_mb,
        "max_video_upload_mb": s.max_video_upload_mb,
        "max_text_chars": max_chars,
        "min_text_chars": min_chars,
        "image_extensions": sorted(IMAGE_EXTENSIONS),
        "video_extensions": sorted(VIDEO_EXTENSIONS),
        "retention_days": s.retention_days,
        "keep_original_uploads": s.keep_original_uploads,
    }
