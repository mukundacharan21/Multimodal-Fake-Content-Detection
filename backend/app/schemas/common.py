"""Unified API schemas shared by the three modalities.

Every analysis has the same envelope (id, modality, timestamps, status, model, verdict, warnings,
limitations, error) but a modality-specific ``result``. Scores from different models are never
combined: text uses evidence-based verdicts, image a sigmoid probability at 0.5, and video a
temporally aggregated suspicion score at its calibrated threshold.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

Modality = Literal["text", "image", "video", "crossmodal"]
JobStatus = Literal["queued", "processing", "completed", "completed_with_limitations", "failed"]
TERMINAL_STATUSES = ("completed", "completed_with_limitations", "failed")


class ModelInfo(BaseModel):
    id: str
    name: str
    version: str
    framework: str
    details: Dict[str, Any] = Field(default_factory=dict)


class ProgressInfo(BaseModel):
    stage: str
    percent: float = Field(ge=0, le=100)
    message: str = ""
    updated_at: Optional[datetime] = None
    stages: Optional[Dict[str, Any]] = None                                    


class ErrorInfo(BaseModel):
    code: str
    message: str
    details: Optional[Any] = None


class AnalysisSummary(BaseModel):
    analysis_id: str
    modality: Modality
    status: JobStatus
    created_at: datetime
    completed_at: Optional[datetime] = None
    title: Optional[str] = None
    verdict: Optional[str] = None
    headline: Optional[str] = None
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    batch_id: Optional[str] = None
    summary_counts: Optional[Dict[str, int]] = None


class AnalysisRecord(AnalysisSummary):
    started_at: Optional[datetime] = None
    model: Optional[ModelInfo] = None
    input: Dict[str, Any] = Field(default_factory=dict)
    progress: Optional[ProgressInfo] = None
    result: Optional[Dict[str, Any]] = None
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    error: Optional[ErrorInfo] = None
    report_formats: List[str] = Field(default_factory=list)


class JobAccepted(BaseModel):
    job_id: str
    analysis_id: str
    modality: Modality
    status: JobStatus
    status_url: str
    result_url: str


class JobStatusResponse(BaseModel):
    job_id: str
    analysis_id: str
    modality: Modality
    status: JobStatus
    progress: Optional[ProgressInfo] = None
    error: Optional[ErrorInfo] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    record: Optional[AnalysisRecord] = None


class HistoryPage(BaseModel):
    items: List[AnalysisSummary]
    total: int
    limit: int
    offset: int


class StatsResponse(BaseModel):
    total: int
    by_modality: Dict[str, int]
    by_status: Dict[str, int]
    verdicts: Dict[str, Dict[str, int]]
    recent: List[AnalysisSummary]
    daily: List[Dict[str, Any]]


class BatchItem(BaseModel):
    analysis_id: str
    modality: Modality
    title: Optional[str] = None
    status: JobStatus


class BatchAccepted(BaseModel):
    batch_id: str
    items: List[BatchItem]
    rejected: List[Dict[str, Any]] = Field(default_factory=list)


class BatchSummary(BaseModel):
    batch_id: str
    created_at: Optional[datetime]
    complete: bool
    items: List[AnalysisSummary]
    findings: List[str]
    note: str
