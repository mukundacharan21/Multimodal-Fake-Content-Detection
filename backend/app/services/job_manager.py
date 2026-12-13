"""Background job execution for long analyses (video and text).

Jobs run on a small thread pool; their state lives in the ``analyses`` table, so the status is
visible to every API worker thread and survives until the record is deleted. A watchdog marks a
job as failed when it exceeds its time limit (the worker thread cannot be killed safely, so its
late result is discarded instead of overwriting the failure).
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Dict, Optional

from ..core.errors import AppError
from ..core.logging import redact
from ..database import repository as repo
from ..database.models import utcnow

log = logging.getLogger(__name__)

JobFn = Callable[[str], None]


class JobManager:
    def __init__(self, workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="analysis-job")
        self._futures: Dict[str, Future] = {}
        self._deadlines: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._watchdog = threading.Thread(target=self._watch, name="job-watchdog", daemon=True)
        self._watchdog.start()

    def submit(self, analysis_id: str, fn: JobFn, *, timeout_seconds: float) -> None:
        with self._lock:
            self._deadlines[analysis_id] = time.time() + timeout_seconds
            self._futures[analysis_id] = self._pool.submit(self._run, analysis_id, fn)

    def _run(self, analysis_id: str, fn: JobFn) -> None:
        if repo.get_status(analysis_id) != "queued":                                       
            return
        repo.update(analysis_id, status="processing", started_at=utcnow())
        try:
            fn(analysis_id)
        except AppError as exc:
            self._fail(analysis_id, exc.code, exc.message, exc.details)
        except Exception as exc:                
            log.exception("job %s failed", analysis_id)
            self._fail(analysis_id, "INTERNAL_ERROR",
                       redact(f"Unexpected error during analysis ({type(exc).__name__}: {exc})")[:500])
        finally:
            with self._lock:
                self._futures.pop(analysis_id, None)
                self._deadlines.pop(analysis_id, None)

    @staticmethod
    def _fail(analysis_id: str, code: str, message: str, details=None) -> None:
        if repo.get_status(analysis_id) in (None, "failed"):
            return
        repo.update(analysis_id, status="failed", completed_at=utcnow(),
                    error={"code": code, "message": message, "details": details})

    def _watch(self) -> None:
        while not self._stop.wait(5.0):
            now = time.time()
            with self._lock:
                expired = [aid for aid, dl in self._deadlines.items() if now > dl]
                for aid in expired:
                    self._deadlines.pop(aid, None)
            for aid in expired:
                log.warning("job %s exceeded its time limit", aid)
                self._fail(aid, "TIMEOUT", "The analysis exceeded its time limit and was stopped.")

    def active_jobs(self) -> int:
        with self._lock:
            return len(self._futures)

    def shutdown(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)


_manager: Optional[JobManager] = None


def init_job_manager(workers: int) -> JobManager:
    global _manager
    _manager = JobManager(workers)
    return _manager


def get_job_manager() -> JobManager:
    if _manager is None:
        raise RuntimeError("job manager not initialised")
    return _manager


def still_active(analysis_id: str) -> bool:
    """Workers call this before writing results: a timed-out or deleted job must not be revived."""
    return repo.get_status(analysis_id) == "processing"
