"""Jobs, history, statistics, reports and artifacts."""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Query, Response
from fastapi.responses import FileResponse

from ..core.errors import InvalidInputError, NotFoundError
from ..database import repository as repo
from ..schemas.common import HistoryPage, JobStatusResponse, StatsResponse, TERMINAL_STATUSES, AnalysisRecord
from ..services.orchestration_service import get_orchestrator
from ..services.report_service import build_report
from ..utils.artifacts import resolve_artifact

router = APIRouter()


@router.get("/jobs/{job_id}", response_model=JobStatusResponse, tags=["jobs"], summary="Job status and progress")
def job_status(job_id: str) -> JobStatusResponse:
    rec = repo.get(job_id)
    if rec is None:
        raise NotFoundError("Job not found.")
    return JobStatusResponse(
        job_id=rec.analysis_id, analysis_id=rec.analysis_id, modality=rec.modality, status=rec.status,
        progress=rec.progress, error=rec.error, created_at=rec.created_at, started_at=rec.started_at,
        completed_at=rec.completed_at, record=rec if rec.status in TERMINAL_STATUSES else None,
    )


@router.get("/history", response_model=HistoryPage, tags=["history"], summary="List previous analyses")
def history(modality: Optional[Literal["text", "image", "video", "crossmodal"]] = None,
            status: Optional[str] = None, q: Optional[str] = Query(None, max_length=100),
            limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)) -> HistoryPage:
    items, total = repo.list_page(modality=modality, status=status, q=q, limit=limit, offset=offset)
    return HistoryPage(items=items, total=total, limit=limit, offset=offset)


@router.get("/history/{analysis_id}", response_model=AnalysisRecord, tags=["history"], summary="One full report")
def history_item(analysis_id: str) -> AnalysisRecord:
    rec = repo.get(analysis_id)
    if rec is None:
        raise NotFoundError("Analysis not found.")
    return rec


@router.delete("/history/{analysis_id}", tags=["history"], summary="Delete one analysis and its artifacts")
def delete_item(analysis_id: str) -> dict:
    get_orchestrator().delete(analysis_id)
    return {"deleted": analysis_id}


@router.delete("/history", tags=["history"], summary="Clear history")
def clear_history(confirm: bool = Query(False, description="Must be true"),
                  modality: Optional[Literal["text", "image", "video", "crossmodal"]] = None) -> dict:
    if not confirm:
        raise InvalidInputError("Add ?confirm=true to clear the history.")
    n = get_orchestrator().clear(modality)
    return {"deleted": n}


@router.get("/history/{analysis_id}/report", tags=["history"], summary="Download a report (html, md, json)")
def report(analysis_id: str, format: str = Query("html", pattern="^(html|md|json)$")) -> Response:
    content, media, filename = build_report(repo.get(analysis_id), format)
    return Response(content=content, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/stats", response_model=StatsResponse, tags=["history"], summary="Dashboard statistics from stored records")
def stats() -> StatsResponse:
    return StatsResponse(**repo.stats())


@router.get("/artifacts/{analysis_id}/{name}", tags=["history"], summary="Generated images for an analysis")
def artifact(analysis_id: str, name: str):
    p = resolve_artifact(analysis_id, name)
    if p is None:
        raise NotFoundError("Artifact not found.")
    return FileResponse(p, headers={"Cache-Control": "private, max-age=86400",
                                    "X-Content-Type-Options": "nosniff"})
