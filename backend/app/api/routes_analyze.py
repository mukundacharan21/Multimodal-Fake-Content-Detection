"""Analysis endpoints: one per modality, an auto-routing endpoint, and combined (batch) submissions."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, File, Form, UploadFile, status
from pydantic import BaseModel, Field

from ..core.errors import InvalidInputError
from ..schemas.common import AnalysisRecord, BatchAccepted, BatchSummary, JobAccepted
from ..services.orchestration_service import get_orchestrator

router = APIRouter(tags=["analysis"])


class TextRequest(BaseModel):
    text: str = Field(..., description="English news article text to verify claim by claim.")


@router.post("/analyze/text", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED,
             summary="Verify a news article (asynchronous job)")
def analyze_text(body: TextRequest) -> JobAccepted:
    """Validates the article and starts the evidence-based verification job. Poll ``/jobs/{job_id}``."""
    return get_orchestrator().submit_text(body.text)


@router.post("/analyze/image", response_model=AnalysisRecord, summary="Detect image deepfakes (synchronous)")
async def analyze_image(file: UploadFile = File(..., description="JPG, PNG, WEBP or BMP image")) -> AnalysisRecord:
    return await get_orchestrator().analyze_image(file)


@router.post("/analyze/video", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED,
             summary="Detect video manipulation (asynchronous job)")
async def analyze_video(file: UploadFile = File(..., description="MP4, MOV, AVI, MKV or WEBM video")) -> JobAccepted:
    return await get_orchestrator().submit_video(file)


@router.post("/analyze/cross-modal", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED,
             summary="Verify an article together with its image (asynchronous job)")
async def analyze_cross_modal(article: Optional[str] = Form(None, description="English news article text"),
                              image: Optional[UploadFile] = File(None, description="Image published with the article")
                              ) -> JobAccepted:
    """Four stages: claim verification, image authenticity, visual understanding (without the article) and a
    claim-to-image comparison. Three separate findings are reported; nothing is fused into one score."""
    return await get_orchestrator().submit_cross_modal(article, image)


@router.get("/analyze/cross-modal/{analysis_id}", summary="Flat cross-modal result (after the job has finished)")
def cross_modal_result(analysis_id: str) -> dict:
    return get_orchestrator().cross_modal_result(analysis_id)


@router.post("/analyze", summary="Modality detection router: send text or one file")
async def analyze_auto(text: Optional[str] = Form(None), file: Optional[UploadFile] = File(None)):
    """Routes the input to the matching engine: text -> text verification job, image -> image detector,
    video -> video job. Send exactly one of ``text`` or ``file``."""
    orch = get_orchestrator()
    has_text = bool(text and text.strip())
    if has_text == (file is not None):
        raise InvalidInputError("Send exactly one input: either 'text' or 'file'. Use /analyze/batch for several.")
    if has_text:
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(orch.submit_text, text)
    mod = orch.detect_file_modality(file)
    if mod == "image":
        return await orch.analyze_image(file)
    return await orch.submit_video(file)


@router.post("/analyze/batch", response_model=BatchAccepted, status_code=status.HTTP_202_ACCEPTED,
             summary="Analyse several items, each with its own engine")
async def analyze_batch(text: Optional[str] = Form(None),
                        files: List[UploadFile] = File(default_factory=list)) -> BatchAccepted:
    return await get_orchestrator().submit_batch(text, files or [])


@router.get("/batches/{batch_id}", response_model=BatchSummary, summary="Side-by-side summary of a batch")
def batch_summary(batch_id: str) -> BatchSummary:
    return get_orchestrator().batch_summary(batch_id)
