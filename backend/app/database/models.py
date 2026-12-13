"""ORM model. One row per analysis; asynchronous jobs use the analysis id as the job id."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import JSON, DateTime, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    modality: Mapped[str] = mapped_column(String(10), index=True)                                
    status: Mapped[str] = mapped_column(String(32), index=True)                                                   
    batch_id: Mapped[Optional[str]] = mapped_column(String(36), index=True, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    title: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)                                   
    verdict: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)                                                   
    headline: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary_counts: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)                              

    model_info: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    input_meta: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    progress: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    result: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    warnings: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    limitations: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)

    __table_args__ = (Index("ix_analyses_modality_created", "modality", "created_at"),)
