"""Central orchestration: routes each input to its engine, manages records, jobs and artifacts.

Each modality keeps its own result format. There is no fused multimodal score: no jointly trained
fusion classifier exists, so combined submissions get a descriptive summary of separate findings.
"""

from __future__ import annotations

import logging
import shutil
import uuid
from typing import Any, Dict, List, Optional

from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool

from ..core import concurrency
from ..core.config import AppSettings
from ..core.errors import (AppError, InferenceError, InvalidInputError, ModelUnavailableError, NotFoundError,
                           UnsupportedMediaError)
from ..core.logging import redact
from ..database import repository as repo
from ..database.models import utcnow
from ..schemas.common import AnalysisRecord, BatchAccepted, BatchItem, BatchSummary, JobAccepted
from ..utils import artifacts
from ..utils.files import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, require_extension, save_upload
from .image_service import ImageService
from .job_manager import get_job_manager, still_active
from .text_service import TextService, headline_of
from .video_service import VideoService, ensure_available
from .visual_understanding_service import VisualUnderstandingService

log = logging.getLogger(__name__)
MB = 1024 * 1024


def new_id() -> str:
    return uuid.uuid4().hex


def _short_title(text: str, limit: int = 110) -> str:
    t = " ".join(text.split())
    if len(t) <= limit:
        return t
    cut = t[:limit].rsplit(" ", 1)[0].rstrip(",.;:")
    return cut + "…"


class Orchestrator:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.text = TextService()
        self.image = ImageService(settings)
        self.video = VideoService(settings)
        self.vision = VisualUnderstandingService(settings)

                                                                          
                        
                                                                          
    @staticmethod
    def detect_file_modality(upload: UploadFile) -> str:
        ext = (upload.filename or "").lower().rsplit(".", 1)[-1] if "." in (upload.filename or "") else ""
        ctype = (upload.content_type or "").lower()
        if f".{ext}" in IMAGE_EXTENSIONS or ctype.startswith("image/"):
            return "image"
        if f".{ext}" in VIDEO_EXTENSIONS or ctype.startswith("video/"):
            return "video"
        raise UnsupportedMediaError("Could not determine whether the file is an image or a video. "
                                    "Supported images: JPG, PNG, WEBP, BMP. Supported videos: MP4, MOV, AVI, MKV, WEBM.")

                                                                          
                             
                                                                          
    def submit_text(self, text: str, batch_id: Optional[str] = None) -> JobAccepted:
        if text is None or not str(text).strip():
            raise InvalidInputError("The article text is empty. Paste an English news article.")
        if len(text) > self.settings.max_text_chars * 2:
            raise InvalidInputError(f"The text is far too long (limit {self.settings.max_text_chars:,} characters).")
        s, meta, warnings = self.text.precheck(text)
        aid = new_id()
        title = _short_title(meta["excerpt"])
        repo.create(analysis_id=aid, modality="text", status="queued", title=title, input_meta=meta,
                    model_info=self.text.model_info(s), batch_id=batch_id,
                    progress={"stage": "queued", "percent": 0, "message": "Waiting to start"})
        if warnings:
            repo.update(aid, warnings=warnings)

        def job(analysis_id: str) -> None:
            def progress(stage: str, pct: float, msg: str) -> None:
                if still_active(analysis_id):
                    repo.set_progress(analysis_id, stage, pct, msg)

            result, data = self.text.analyze(text, s, progress)
            if not still_active(analysis_id):
                return
            status = {"completed": "completed", "completed_with_limitations": "completed_with_limitations",
                      "failed": "failed"}[result.status]
            error = None
            if result.status == "failed":
                error = {"code": "TEXT_PIPELINE_FAILED", "message": redact("; ".join(result.errors) or "The analysis failed."),
                         "details": {"failed_stage": result.failed_stage}}
            counts = data["verdict_counts"]
            repo.update(analysis_id, status=status, completed_at=utcnow(), result=data, error=error,
                        headline=headline_of(result), verdict=None,
                        summary_counts={k: v for k, v in counts.items() if v},
                        model_info=self.text.model_info(s, result),
                        warnings=list(dict.fromkeys((warnings or []) + list(result.input_warnings))),
                        limitations=list(dict.fromkeys(result.limitations)),
                        progress={"stage": "done", "percent": 100, "message": "Finished",
                                  "updated_at": utcnow().isoformat()})

        get_job_manager().submit(aid, job, timeout_seconds=self.settings.text_job_timeout_seconds)
        return self._accepted(aid, "text")

                                                                          
                         
                                                                          
    async def analyze_image(self, upload: UploadFile, batch_id: Optional[str] = None) -> AnalysisRecord:
        ext = require_extension(upload.filename or "", IMAGE_EXTENSIONS, "image")
        stored = await save_upload(upload, upload_root=self.settings.upload_dir,
                                   max_bytes=int(self.settings.max_image_upload_mb * MB), suffix=ext or ".img")
        try:
                                                                                         
            return await run_in_threadpool(self._image_sync, stored, batch_id)
        finally:
            stored.cleanup()

    def _image_sync(self, stored, batch_id) -> AnalysisRecord:
        img, meta, warnings = self.image.validate(stored)
        return self._run_image(img, meta, warnings, stored, batch_id)

    def _run_image(self, img, meta, warnings, stored, batch_id) -> AnalysisRecord:
        with concurrency.inference_slot(self.settings.inference_wait_timeout_seconds, "image analysis"):
            self.image.model.get()                                                                 
            aid = new_id()
            repo.create(analysis_id=aid, modality="image", status="processing", title=meta["filename"],
                        input_meta=meta, model_info=self.image.model_info(), batch_id=batch_id,
                        progress={"stage": "inference", "percent": 50, "message": "Running the image model"})
            repo.update(aid, started_at=utcnow())
            try:
                result, extra_warnings = self.image.analyze(aid, img)
            except AppError:
                repo.update(aid, status="failed", completed_at=utcnow(),
                            error={"code": "INFERENCE_FAILED", "message": "Image inference failed."})
                raise
            except Exception as exc:                
                log.exception("image inference failed")
                msg = redact(f"Image inference failed ({type(exc).__name__}).")
                repo.update(aid, status="failed", completed_at=utcnow(), error={"code": "INFERENCE_FAILED", "message": msg})
                raise InferenceError(msg, details={"analysis_id": aid})
        if self.settings.keep_original_uploads:
            self._keep_original(aid, stored.path, "original_upload" + stored.path.suffix, result)
        label = result["label"]
        headline = (f"{label}: fake probability {result['fake_probability'] * 100:.1f}% "
                    f"(threshold 50%), confidence {result['confidence'] * 100:.1f}%")
        repo.update(aid, status="completed", completed_at=utcnow(), result=result, verdict=label, headline=headline,
                    warnings=warnings + extra_warnings, model_info=self.image.model_info(),
                    limitations=[
                        "The classifier was trained on a balanced multi-source face dataset (real vs fake/AI-generated "
                        "faces, 224x224). Results on other kinds of images are less reliable.",
                        "The output is a model probability, not proof of authenticity or manipulation.",
                        "Grad-CAM explains the RGB branch only; the SRM noise branch also contributes to the score.",
                    ],
                    progress={"stage": "done", "percent": 100, "message": "Finished", "updated_at": utcnow().isoformat()})
        return repo.get(aid)

    async def submit_image_job(self, upload: UploadFile, batch_id: str) -> JobAccepted:
        """Batch submissions run images as jobs too, so one request never blocks on many inferences."""
        ext = require_extension(upload.filename or "", IMAGE_EXTENSIONS, "image")
        stored = await save_upload(upload, upload_root=self.settings.upload_dir,
                                   max_bytes=int(self.settings.max_image_upload_mb * MB), suffix=ext or ".img")
        try:
            img, meta, warnings = await run_in_threadpool(self.image.validate, stored)
            state, message = self.image.model.availability()
            if state not in ("ready", "not_loaded", "loading"):
                raise ModelUnavailableError(f"Image deepfake detector is unavailable: {message}", details={"state": state})
        except Exception:
            stored.cleanup()
            raise
        aid = new_id()
        repo.create(analysis_id=aid, modality="image", status="queued", title=meta["filename"], input_meta=meta,
                    model_info=self.image.model_info(), batch_id=batch_id,
                    progress={"stage": "queued", "percent": 0, "message": "Waiting for a free model slot"})

        def job(analysis_id: str) -> None:
            try:
                with concurrency.inference_slot(None, "image analysis"):
                    repo.set_progress(analysis_id, "inference", 50, "Running the image model")
                    result, extra = self.image.analyze(analysis_id, img)
                if not still_active(analysis_id):
                    return
                label = result["label"]
                repo.update(analysis_id, status="completed", completed_at=utcnow(), result=result, verdict=label,
                            headline=f"{label}: fake probability {result['fake_probability'] * 100:.1f}% (threshold 50%)",
                            warnings=warnings + extra, model_info=self.image.model_info(),
                            progress={"stage": "done", "percent": 100, "message": "Finished",
                                      "updated_at": utcnow().isoformat()})
            finally:
                stored.cleanup()

        get_job_manager().submit(aid, job, timeout_seconds=self.settings.video_job_timeout_seconds)
        return self._accepted(aid, "image")

                                                                          
                              
                                                                          
    async def submit_video(self, upload: UploadFile, batch_id: Optional[str] = None) -> JobAccepted:
        ext = require_extension(upload.filename or "", VIDEO_EXTENSIONS, "video")
        stored = await save_upload(upload, upload_root=self.settings.upload_dir,
                                   max_bytes=int(self.settings.max_video_upload_mb * MB), suffix=ext or ".vid")
        try:
            ensure_available(self.video)
            meta = await run_in_threadpool(self.video.validate, stored)
        except Exception:
            stored.cleanup()
            raise
        aid = new_id()
        repo.create(analysis_id=aid, modality="video", status="queued", title=meta["filename"], input_meta=meta,
                    model_info=self.video.model_info(), batch_id=batch_id,
                    progress={"stage": "queued", "percent": 0, "message": "Waiting for a free model slot"})

        def job(analysis_id: str) -> None:
            try:
                def progress(stage: str, pct: float, msg: str) -> None:
                    if still_active(analysis_id):
                        repo.set_progress(analysis_id, stage, pct, msg)

                progress("waiting", 2, "Waiting for a free model slot")
                with concurrency.inference_slot(None, "video analysis"):
                    result, warnings, limitations = self.video.analyze(analysis_id, stored.path, stored.sha256, progress)
                if not still_active(analysis_id):
                    return
                if self.settings.keep_original_uploads:
                    self._keep_original(analysis_id, stored.path, "original_upload" + stored.path.suffix, result)
                label = result["label"]
                headline = (f"{label}: suspicion score {result['suspicion_score']:.3f} "
                            f"(threshold {result['threshold']:.3f}, {result['clips_evaluated']} clips)")
                status = "completed"
                repo.update(analysis_id, status=status, completed_at=utcnow(), result=result, verdict=label,
                            headline=headline, warnings=warnings, limitations=limitations,
                            model_info=self.video.model_info(),
                            progress={"stage": "done", "percent": 100, "message": "Finished",
                                      "updated_at": utcnow().isoformat()})
            finally:
                stored.cleanup()

        get_job_manager().submit(aid, job, timeout_seconds=self.settings.video_job_timeout_seconds)
        return self._accepted(aid, "video")

                                                                          
                                                                  
                                                                          
    async def submit_cross_modal(self, article: Optional[str], image: Optional[UploadFile]) -> JobAccepted:
        from .cross_modal_job import submit_cross_modal

        return await submit_cross_modal(self, article, image)

    @staticmethod
    def cross_modal_result(analysis_id: str) -> Dict[str, Any]:
        from .cross_modal_job import flat_result

        return flat_result(analysis_id)

                                                                          
                                  
                                                                          
    async def submit_batch(self, text: Optional[str], files: List[UploadFile]) -> BatchAccepted:
        batch_id = new_id()
        items: List[BatchItem] = []
        rejected: List[Dict[str, Any]] = []
        if text and text.strip():
            try:
                acc = await run_in_threadpool(self.submit_text, text, batch_id)
                items.append(BatchItem(analysis_id=acc.analysis_id, modality="text", title="Pasted article",
                                       status=acc.status))
            except AppError as exc:
                rejected.append({"item": "text", "error": exc.to_dict()})
        for f in files:
            name = f.filename or "file"
            try:
                mod = self.detect_file_modality(f)
                acc = await (self.submit_image_job(f, batch_id) if mod == "image" else self.submit_video(f, batch_id))
                items.append(BatchItem(analysis_id=acc.analysis_id, modality=mod, title=name, status=acc.status))
            except AppError as exc:
                rejected.append({"item": name, "error": exc.to_dict()})
        if not items and not rejected:
            raise InvalidInputError("Provide article text and/or at least one image or video file.")
        return BatchAccepted(batch_id=batch_id, items=items, rejected=rejected)

    def batch_summary(self, batch_id: str) -> BatchSummary:
        summaries, _total = repo.list_page(modality=None, status=None, q=None, limit=100, offset=0, batch_id=batch_id)
        if not summaries:
            raise NotFoundError("Batch not found.")
        findings = []
        for s in sorted(summaries, key=lambda x: x.created_at):
            name = s.title or s.analysis_id[:8]
            if s.status in ("queued", "processing"):
                findings.append(f"{s.modality.capitalize()} '{name}': still running.")
            elif s.status == "failed":
                findings.append(f"{s.modality.capitalize()} '{name}': analysis failed.")
            elif s.modality == "text":
                counts = s.summary_counts or {}
                prof = ", ".join(f"{n} {k.replace('_', ' ').lower()}" for k, n in counts.items()) or "no claims assessed"
                findings.append(f"Text '{name}': claim-level findings: {prof}. {s.headline or ''}".strip())
            else:
                findings.append(f"{s.modality.capitalize()} '{name}': {s.headline}")
        return BatchSummary(
            batch_id=batch_id, created_at=min(s.created_at for s in summaries),
            complete=all(s.status not in ("queued", "processing") for s in summaries),
            items=summaries, findings=findings,
            note=("Each item was analysed by its own engine. The results are listed side by side and are not "
                  "combined: no jointly trained multimodal fusion model exists, so no overall score is computed."),
        )

                                                                          
             
                                                                          
    @staticmethod
    def _accepted(aid: str, modality: str) -> JobAccepted:
        return JobAccepted(job_id=aid, analysis_id=aid, modality=modality, status="queued",
                           status_url=f"/api/v1/jobs/{aid}", result_url=f"/api/v1/history/{aid}")

    @staticmethod
    def _keep_original(aid: str, src, name: str, result: Dict[str, Any]) -> None:
        try:
            dst = artifacts.analysis_dir(aid) / name
            shutil.copyfile(src, dst)
            result.setdefault("original_upload_url", artifacts.artifact_url(aid, name))
        except Exception:                
            log.warning("could not keep the original upload for %s", aid)

    def delete(self, analysis_id: str) -> None:
        if not repo.delete_one(analysis_id):
            raise NotFoundError("Analysis not found.")
        artifacts.remove_artifacts(analysis_id)

    def clear(self, modality: Optional[str]) -> int:
        ids = repo.delete_all(modality)
        for aid in ids:
            artifacts.remove_artifacts(aid)
        return len(ids)

    def purge_expired(self) -> int:
        days = int(self.settings.retention_days or 0)
        if days <= 0:
            return 0
        ids = repo.ids_older_than(days)
        for aid in ids:
            artifacts.remove_artifacts(aid)
        return repo.delete_many(ids)

    def models_status(self) -> Dict[str, Any]:
        return {"text": self.text.status(), "image": self.image.status(), "video": self.video.status(),
                "vision": self.vision.status(),
                "inference": {"max_concurrent": self.settings.max_concurrent_inference,
                              "active": concurrency.active_inferences(),
                              "active_jobs": get_job_manager().active_jobs()}}

    def preload(self, modality: str) -> Dict[str, Any]:
        if modality == "image":
            with concurrency.inference_slot(self.settings.inference_wait_timeout_seconds, "model loading"):
                self.image.model.get()
            return self.image.status()
        if modality == "video":
            with concurrency.inference_slot(self.settings.inference_wait_timeout_seconds, "model loading"):
                self.video.model.get()
            return self.video.status()
        if modality == "text":
            return self.text.status()
        raise NotFoundError("Unknown modality.")


_orchestrator: Optional[Orchestrator] = None


def init_orchestrator(settings: AppSettings) -> Orchestrator:
    global _orchestrator
    _orchestrator = Orchestrator(settings)
    return _orchestrator


def get_orchestrator() -> Orchestrator:
    if _orchestrator is None:
        raise RuntimeError("orchestrator not initialised")
    return _orchestrator


__all__ = ["Orchestrator", "init_orchestrator", "get_orchestrator"]
