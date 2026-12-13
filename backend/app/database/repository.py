"""Data access for analysis records (thin layer over SQLAlchemy so PostgreSQL works unchanged)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import delete, func, or_, select

from ..schemas.common import AnalysisRecord, AnalysisSummary, ErrorInfo, ModelInfo, ProgressInfo
from .models import Analysis, utcnow
from .session import session_scope

REPORT_FORMATS = {"text": ["html", "md", "json"], "image": ["html", "json"], "video": ["html", "json"],
                  "crossmodal": ["html", "json"]}
MODALITIES = ("text", "image", "video", "crossmodal")


def _aware(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def to_summary(a: Analysis) -> AnalysisSummary:
    mi = a.model_info or {}
    return AnalysisSummary(
        analysis_id=a.id, modality=a.modality, status=a.status, created_at=_aware(a.created_at),
        completed_at=_aware(a.completed_at), title=a.title, verdict=a.verdict, headline=a.headline,
        model_id=mi.get("id"), model_version=mi.get("version"), batch_id=a.batch_id,
        summary_counts=a.summary_counts,
    )


def to_record(a: Analysis) -> AnalysisRecord:
    s = to_summary(a)
    done = a.status in ("completed", "completed_with_limitations")
    return AnalysisRecord(
        **s.model_dump(),
        started_at=_aware(a.started_at),
        model=ModelInfo(**a.model_info) if a.model_info else None,
        input=a.input_meta or {},
        progress=ProgressInfo(**a.progress) if a.progress else None,
        result=a.result,
        warnings=list(a.warnings or []),
        limitations=list(a.limitations or []),
        error=ErrorInfo(**a.error) if a.error else None,
        report_formats=REPORT_FORMATS.get(a.modality, []) if (done or (a.modality == "text" and a.result)) else [],
    )


def create(*, analysis_id: str, modality: str, status: str, title: Optional[str], input_meta: Dict[str, Any],
           model_info: Optional[Dict[str, Any]] = None, batch_id: Optional[str] = None,
           progress: Optional[Dict[str, Any]] = None) -> AnalysisRecord:
    with session_scope() as s:
        a = Analysis(id=analysis_id, modality=modality, status=status, title=(title or "")[:300] or None,
                     input_meta=input_meta, model_info=model_info, batch_id=batch_id, created_at=utcnow(),
                     progress=progress)
        s.add(a)
        s.flush()
        return to_record(a)


def update(analysis_id: str, **fields: Any) -> None:
    with session_scope() as s:
        a = s.get(Analysis, analysis_id)
        if a is None:
            return
        for k, v in fields.items():
            setattr(a, k, v)


def set_progress(analysis_id: str, stage: str, percent: float, message: str) -> None:
    update(analysis_id, progress={"stage": stage, "percent": round(max(0.0, min(100.0, percent)), 1),
                                  "message": message[:300], "updated_at": utcnow().isoformat()})


def set_progress_full(analysis_id: str, progress: Dict[str, Any]) -> None:
    """Store a complete progress dict (used by cross-modal jobs, which also report per-stage status)."""
    update(analysis_id, progress={**progress, "updated_at": utcnow().isoformat()})


def get(analysis_id: str) -> Optional[AnalysisRecord]:
    with session_scope() as s:
        a = s.get(Analysis, analysis_id)
        return to_record(a) if a else None


def get_status(analysis_id: str) -> Optional[str]:
    with session_scope() as s:
        a = s.get(Analysis, analysis_id)
        return a.status if a else None


def list_page(*, modality: Optional[str], status: Optional[str], q: Optional[str], limit: int,
              offset: int, batch_id: Optional[str] = None) -> Tuple[List[AnalysisSummary], int]:
    with session_scope() as s:
        stmt = select(Analysis)
        cnt = select(func.count()).select_from(Analysis)
        conds = []
        if modality:
            conds.append(Analysis.modality == modality)
        if status:
            conds.append(Analysis.status == status)
        if batch_id:
            conds.append(Analysis.batch_id == batch_id)
        if q:
            like = f"%{q.strip()[:100]}%"
            conds.append(or_(Analysis.title.ilike(like), Analysis.headline.ilike(like), Analysis.verdict.ilike(like)))
        for c in conds:
            stmt, cnt = stmt.where(c), cnt.where(c)
        total = int(s.execute(cnt).scalar_one())
        rows = s.execute(stmt.order_by(Analysis.created_at.desc()).limit(limit).offset(offset)).scalars().all()
        return [to_summary(r) for r in rows], total


def delete_one(analysis_id: str) -> bool:
    with session_scope() as s:
        a = s.get(Analysis, analysis_id)
        if a is None:
            return False
        s.delete(a)
        return True


def delete_all(modality: Optional[str] = None) -> List[str]:
    with session_scope() as s:
        stmt = select(Analysis.id)
        if modality:
            stmt = stmt.where(Analysis.modality == modality)
        ids = list(s.execute(stmt).scalars().all())
        d = delete(Analysis)
        if modality:
            d = d.where(Analysis.modality == modality)
        s.execute(d)
        return ids


def ids_older_than(days: int) -> List[str]:
    cutoff = utcnow() - timedelta(days=days)
    with session_scope() as s:
        return list(s.execute(select(Analysis.id).where(Analysis.created_at < cutoff)).scalars().all())


def delete_many(ids: Iterable[str]) -> int:
    ids = list(ids)
    if not ids:
        return 0
    with session_scope() as s:
        s.execute(delete(Analysis).where(Analysis.id.in_(ids)))
    return len(ids)


def mark_interrupted() -> int:
    """Jobs that were queued or running when the server stopped cannot resume."""
    with session_scope() as s:
        rows = s.execute(select(Analysis).where(Analysis.status.in_(("queued", "processing")))).scalars().all()
        for a in rows:
            a.status = "failed"
            a.completed_at = utcnow()
            a.error = {"code": "INTERRUPTED", "message": "The server restarted before this analysis finished. "
                       "Please submit it again."}
        return len(rows)


def stats(recent: int = 8) -> Dict[str, Any]:
    with session_scope() as s:
        rows = s.execute(select(Analysis.modality, Analysis.status, Analysis.verdict, Analysis.created_at,
                                Analysis.summary_counts)).all()
        by_mod = Counter(r[0] for r in rows)
        by_status = Counter(r[1] for r in rows)
        verdicts: Dict[str, Counter] = {m: Counter() for m in MODALITIES}
        for mod, st, verdict, _c, counts in rows:
            if st not in ("completed", "completed_with_limitations"):
                continue
            if mod == "text" and isinstance(counts, dict):                                                    
                for k, n in counts.items():
                    verdicts["text"][k] += int(n or 0)
            elif verdict:
                verdicts.setdefault(mod, Counter())[verdict] += 1
        today = utcnow().date()
        days = [(today - timedelta(days=i)) for i in range(13, -1, -1)]
        daily = {d.isoformat(): {"date": d.isoformat(), **{m: 0 for m in MODALITIES}} for d in days}
        for mod, _st, _v, created, _c in rows:
            key = _aware(created).date().isoformat()
            if key in daily:
                daily[key][mod] = daily[key].get(mod, 0) + 1
        recent_rows = s.execute(select(Analysis).order_by(Analysis.created_at.desc()).limit(recent)).scalars().all()
        return {
            "total": len(rows),
            "by_modality": {m: by_mod.get(m, 0) for m in MODALITIES},
            "by_status": dict(by_status),
            "verdicts": {k: dict(v) for k, v in verdicts.items()},
            "recent": [to_summary(r) for r in recent_rows],
            "daily": list(daily.values()),
        }
