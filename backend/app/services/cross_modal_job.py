"""Cross-modal (article + image) job: four stages in one background job.

Stage 1-3 run in parallel (ThreadPoolExecutor(3)):
  text         - TextService.analyze (claims, web evidence, nine verdicts), unchanged
  authenticity - ImageService.analyze (ResNet50 + CBAM + SRM classifier and Grad-CAM), unchanged threshold
  visual       - VisualUnderstandingService.describe (vision model, never shown the article)
Stage 4:
  comparison   - CrossModalVerificationService.compare (claim-to-element comparison + fixed rules)

The three findings stay separate; nothing is averaged into one score.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional

from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool

from ..core import concurrency
from ..core.errors import InvalidInputError, ModelUnavailableError, NotFoundError
from ..core.logging import redact
from ..database import repository as repo
from ..database.models import utcnow
from ..schemas.common import JobAccepted
from ..utils.files import IMAGE_EXTENSIONS, require_extension, save_upload
from .cross_modal_verification_service import (
    CrossModalVerificationService,
    article_factuality,
    claims_from_text,
    combined_interpretation,
    image_authenticity,
)
from .job_manager import get_job_manager, still_active

log = logging.getLogger(__name__)
MB = 1024 * 1024

STAGE_LABELS = {
    "text": "Article claim verification",
    "authenticity": "Image authenticity detection",
    "visual": "Visual content understanding",
    "comparison": "Cross-modal comparison",
}
FLAT_KEYS = ("analysis_id", "article_factuality", "article_claims", "image_authenticity", "fake_probability",
             "image_description", "extracted_visual_elements", "claim_image_comparisons", "relationship_verdict",
             "final_assessment", "limitations", "analysis_timestamp")
NOT_SUBSTITUTE = ("The image could not be compared with the article. The image classifier is not a substitute for "
                  "visual understanding, so no relationship verdict is given.")
BASE_LIMITATIONS = [
    "These are automated assessments, not definitive proof.",
    "The image classifier was trained on face images (real vs fake or AI-generated faces); on other images its result "
    "is less reliable.",
    "The image description and comparison come from a general vision model, which can miss or misread details.",
    "Article factuality is derived from claim verdicts weighted by confidence and independent sources; it is not a "
    "probability that the article is true.",
]


class _Stages:
    """Thread-safe per-stage progress, written to the record's progress.stages."""

    def __init__(self, analysis_id: str) -> None:
        self.aid = analysis_id
        self.lock = threading.Lock()
        self.stages: Dict[str, Dict[str, Any]] = {
            k: {"label": v, "status": "pending", "percent": 0.0, "message": ""} for k, v in STAGE_LABELS.items()}

    def set(self, key: str, status: str, percent: float, message: str = "") -> None:
        with self.lock:
            self.stages[key] = {"label": STAGE_LABELS[key], "status": status,
                                "percent": round(max(0.0, min(100.0, percent)), 1), "message": message[:300]}
            overall = sum(s["percent"] if s["status"] in ("running", "pending") else 100.0
                          for s in self.stages.values()) / len(self.stages)
            running = [k for k, s in self.stages.items() if s["status"] == "running"]
            if still_active(self.aid):
                repo.set_progress_full(self.aid, {
                    "stage": running[0] if running else key, "percent": round(min(overall, 99.0), 1),
                    "message": message[:300], "stages": {k: dict(v) for k, v in self.stages.items()}})

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {k: dict(v) for k, v in self.stages.items()}


async def submit_cross_modal(orch, article: Optional[str], upload: Optional[UploadFile]) -> JobAccepted:
    if article is None or not article.strip():
        raise InvalidInputError("The article text is empty. Paste the English news article.")
    if upload is None:
        raise InvalidInputError("Add the image published with the article.")
    s = orch.settings
    ext = require_extension(upload.filename or "", IMAGE_EXTENSIONS, "image")
    stored = await save_upload(upload, upload_root=s.upload_dir, max_bytes=int(s.max_image_upload_mb * MB),
                               suffix=ext or ".img")
    try:
        ts, tmeta, twarn = await run_in_threadpool(orch.text.precheck, article)
        img, imeta, iwarn = await run_in_threadpool(orch.image.validate, stored)
        state, message = orch.image.model.availability()
        if state not in ("ready", "not_loaded", "loading"):
            raise ModelUnavailableError(f"Image deepfake detector is unavailable: {message}", details={"state": state})
    except Exception:
        stored.cleanup()
        raise
    from .orchestration_service import _short_title, new_id

    aid = new_id()
    vision_status = orch.vision.status()
    model_info = {"id": "cross-modal-verification", "name": "Cross-modal article and image verification",
                  "version": "1.0", "framework": "Text pipeline + PyTorch classifier + vision model",
                  "details": {"text": orch.text.model_info(ts)["details"],
                              "image": {"id": orch.image.model_info()["id"], "version": orch.image.model_info()["version"]},
                              "vision": {"provider": vision_status.get("provider"), "model": vision_status.get("model"),
                                         "state": vision_status["state"]}}}
    stages = _Stages(aid)
    repo.create(analysis_id=aid, modality="crossmodal", status="queued", title=_short_title(tmeta["excerpt"]),
                input_meta={"article": tmeta, "image": imeta}, model_info=model_info,
                progress={"stage": "queued", "percent": 0, "message": "Waiting to start", "stages": stages.snapshot()})
    warnings = list(dict.fromkeys((twarn or []) + (iwarn or [])))
    if warnings:
        repo.update(aid, warnings=warnings)

    def job(analysis_id: str) -> None:
        try:
            _run(orch, analysis_id, article, ts, img, stages, warnings, model_info)
        finally:
            stored.cleanup()

    get_job_manager().submit(aid, job, timeout_seconds=max(s.text_job_timeout_seconds, s.video_job_timeout_seconds))
    return JobAccepted(job_id=aid, analysis_id=aid, modality="crossmodal", status="queued",
                       status_url=f"/api/v1/jobs/{aid}", result_url=f"/api/v1/history/{aid}")


def _run(orch, aid, article, ts, img, stages: _Stages, warnings, model_info) -> None:
    repo.update(aid, status="processing", started_at=utcnow())

    def text_stage():
        stages.set("text", "running", 2, "Extracting claims")

        def progress(_stage, pct, msg):
            stages.set("text", "running", pct, msg)

        result, data = orch.text.analyze(article, ts, progress)
        n = len(data.get("claims", []))
        stages.set("text", "done" if result.status != "failed" else "failed", 100,
                   f"{n} claims extracted and checked" if result.status != "failed" else "Claim verification failed")
        return result, data

    def image_stage():
        stages.set("authenticity", "running", 10, "Waiting for a free model slot")
        with concurrency.inference_slot(None, "image analysis"):
            stages.set("authenticity", "running", 50, "Running the image classifier")
            res, extra = orch.image.analyze(aid, img)
        stages.set("authenticity", "done", 100, "Classifier and Grad-CAM finished")
        return res, extra

    def visual_stage():
        stages.set("visual", "running", 30, "Describing the image (the vision model does not see the article)")
        out = orch.vision.describe(img)
        if out.status == "completed":
            stages.set("visual", "done", 100, f"{len(out.description.elements)} visual elements described")
        else:
            stages.set("visual", "unavailable" if out.status == "unavailable" else "failed", 100, out.reason or out.status)
        return out

    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="crossmodal") as pool:
        f_text, f_img, f_vis = pool.submit(text_stage), pool.submit(image_stage), pool.submit(visual_stage)
        try:
            image_result, image_warnings = f_img.result()
        except Exception as exc:                
            log.exception("cross-modal image stage failed")
            f_text.cancel()
            stages.set("authenticity", "failed", 100, "Image analysis failed")
            repo.update(aid, status="failed", completed_at=utcnow(),
                        error={"code": "INFERENCE_FAILED", "message": redact(f"Image analysis failed ({type(exc).__name__}).")},
                        progress={"stage": "failed", "percent": 100, "message": "Image analysis failed",
                                  "stages": stages.snapshot(), "updated_at": utcnow().isoformat()})
            return
        text_result, text_data = f_text.result()
        vision = f_vis.result()
    if not still_active(aid):
        return

    claims = claims_from_text(text_data)
    reason = None
    comparison = None
    if vision.status != "completed":
        reason = vision.reason or "Visual understanding did not complete."
        stages.set("comparison", "skipped", 100, f"Comparison not completed: {reason}")
    elif not claims:
        reason = "No claims were extracted from the article."
        stages.set("comparison", "skipped", 100, reason)
    else:
        stages.set("comparison", "running", 40, f"Comparing {len(claims)} claims with the image")
        try:
            provider = orch.vision.new_provider(vision.prepared)
            comparison = CrossModalVerificationService().compare(claims, vision.description, provider)
        except Exception as exc:                
            log.exception("cross-modal comparison failed")
            comparison = None
            reason = redact(f"The comparison failed ({type(exc).__name__}).")
        if comparison is not None and comparison.status != "completed":
            reason = comparison.reason or "The comparison could not be completed."
            comparison = None
        if comparison is None:
            stages.set("comparison", "failed", 100, f"Comparison not completed: {reason}")
        else:
            stages.set("comparison", "done", 100, f"{len(comparison.comparisons)} claims compared with the image")

    factuality = article_factuality(text_data)
    authenticity = image_authenticity(image_result)
    if comparison is not None:
        relationship = comparison.details
        rel_verdict, comps = comparison.verdict, comparison.comparisons
    else:
        relationship = {"verdict": None, "status": "not_completed", "label": "Not compared", "reason": reason,
                        "explanation": NOT_SUBSTITUTE}
        rel_verdict, comps = None, []
    final = combined_interpretation(factuality, authenticity, relationship)

    desc = vision.description.model_dump(mode="json") if vision.status == "completed" else None
    elements = desc.pop("elements", []) if desc else []
    limitations = []
    if rel_verdict is None:
        limitations.append(f"The article-image comparison could not be completed: {reason}")
    limitations += BASE_LIMITATIONS + [c for c in final["cautions"] if c not in BASE_LIMITATIONS]
    limitations += [f"Article verification: {x}" for x in text_data.get("limitations", [])]
    limitations = list(dict.fromkeys(limitations))
    now = utcnow()
    result = {
        "analysis_id": aid, "analysis_timestamp": now.isoformat(),
        "article_factuality": factuality, "article_claims": claims,
        "image_authenticity": authenticity, "fake_probability": authenticity["fake_probability"],
        "image_description": desc, "extracted_visual_elements": elements,
        "claim_image_comparisons": comps, "relationship_verdict": rel_verdict, "relationship": relationship,
        "final_assessment": final, "limitations": limitations,
        "visual_understanding": {"status": vision.status, "provider": vision.provider, "model": vision.model,
                                 "reason": vision.reason},
        "stages": stages.snapshot(),
    }
    all_warnings = list(dict.fromkeys(list(warnings) + list(image_warnings) + list(vision.warnings)))
    counts = {k: v for k, v in (text_data.get("verdict_counts") or {}).items() if v}
    limited = rel_verdict is None or text_result.status == "failed"
    repo.update(aid, status="completed_with_limitations" if limited else "completed", completed_at=now,
                result=result, verdict=rel_verdict or "NOT_COMPARED", headline=final["headline"],
                summary_counts=counts, warnings=all_warnings, limitations=limitations, model_info=model_info,
                progress={"stage": "done", "percent": 100, "message": "Finished", "stages": stages.snapshot(),
                          "updated_at": now.isoformat()})


def flat_result(analysis_id: str) -> Dict[str, Any]:
    rec = repo.get(analysis_id)
    if rec is None or rec.modality != "crossmodal":
        raise NotFoundError("Cross-modal analysis not found.")
    if rec.status not in ("completed", "completed_with_limitations") or not rec.result:
        raise NotFoundError("This analysis has not finished yet. Poll /api/v1/jobs/{id} until it completes.")
    return {k: rec.result.get(k) for k in FLAT_KEYS}
