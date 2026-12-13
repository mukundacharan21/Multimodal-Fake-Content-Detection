"""Evidence-based text verification service. Wraps the vendored ``fake_news_verification`` pipeline.

The pipeline is used as is: claim extraction, per-claim queries, live Tavily search, source
selection, evidence classification, claim verification (nine verdicts), overall assessment.
This service only adds job progress, persistence and the HTTP-facing result format.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..core.errors import InvalidInputError, ModelUnavailableError
from ..core.logging import redact

log = logging.getLogger(__name__)

MODEL_ID = "text-evidence-verification"
MODEL_NAME = "Evidence-first claim verification pipeline"
MODEL_VERSION = "1.0 (fake_news_verification, Version 1)"

ProgressFn = Callable[[str, float, str], None]


def _pkg():
    from fake_news_verification.src import claim_extraction, config, pipeline, report_generation, schemas

    return claim_extraction, config, pipeline, report_generation, schemas


class TextService:
                                                                          
    def settings(self):
        _, config, _, _, _ = _pkg()
        return config.Settings.from_env()

    def status(self) -> Dict[str, Any]:
        _, config, _, _, schemas = _pkg()
        try:
            s = config.Settings.from_env()
        except config.ConfigurationError as exc:
            return self._status("not_configured", str(exc), None)
        problems = []
        for check in (s.validate_llm, s.validate_search):
            try:
                check()
            except config.ConfigurationError as exc:
                problems.append(str(exc))
        if problems:
            return self._status("not_configured", " ".join(problems), s)
        return self._status("ready", "API credentials configured (validity is confirmed on the first real call).", s)

    def _status(self, state: str, message: str, s) -> Dict[str, Any]:
        _, _, _, _, schemas = _pkg()
        return {
            "modality": "text", "state": state, "available": state == "ready", "loaded": state == "ready",
            "message": redact(message), "model_id": MODEL_ID, "name": MODEL_NAME, "framework": "Pydantic + LLM + Tavily",
            "configuration": (s.describe() if s is not None else {}),
            "env_vars": ["TAVILY_API_KEY", "ACTIVE_LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL",
                         "OPENAI_API_KEY", "OPENAI_MODEL"],
            "verdicts": [v.value for v in schemas.VERDICT_ORDER],
            "details": {"pipeline": ["input validation", "claim extraction (LLM)", "per-claim query generation",
                                     "live web search (Tavily)", "source selection and page extraction",
                                     "evidence classification", "claim verification", "overall assessment",
                                     "report with verified citations"]},
        }

    def model_info(self, s=None, result=None) -> Dict[str, Any]:
        details: Dict[str, Any] = {}
        if s is not None:
            details.update({"llm_provider": s.active_llm_provider, "llm_model": s.active_model or None,
                            "search_provider": "tavily", "research_depth": s.tavily_search_depth,
                            "max_claims": s.max_claims, "searches_per_claim": s.searches_per_claim,
                            "sources_per_claim": s.sources_per_claim})
        if result is not None:
            details.update({"llm_provider": result.metadata.llm_provider or details.get("llm_provider"),
                            "llm_model": result.metadata.llm_model or details.get("llm_model"),
                            "search_provider": result.metadata.search_provider or "tavily"})
        return {"id": MODEL_ID, "name": MODEL_NAME, "version": MODEL_VERSION,
                "framework": "Pydantic + Tavily + Gemini/OpenAI", "details": details}

                                                                          
    def precheck(self, text: str) -> Tuple[Any, Dict[str, Any], List[str]]:
        """Synchronous checks before a job is created: configuration, then the module's own validation."""
        claim_extraction, config, _, _, _ = _pkg()
        try:
            s = config.Settings.from_env()
            s.validate_llm()
            s.validate_search()
        except config.ConfigurationError as exc:
            raise ModelUnavailableError(f"Text verification is not configured: {redact(str(exc))}",
                                        details={"state": "not_configured"})
        v = claim_extraction.validate_article_text(text, s)
        if not v.ok:
            raise InvalidInputError(" ".join(v.errors), details={"errors": v.errors, "warnings": v.warnings})
        words = len(re.findall(r"\w+", v.cleaned_text))
        meta = {"char_count": len(v.cleaned_text), "word_count": words,
                "excerpt": v.cleaned_text[:280], "language": "en (checked heuristically)"}
        return s, meta, v.warnings

    def analyze(self, text: str, settings, progress: ProgressFn,
                *, llm=None, search=None) -> Tuple[Any, Dict[str, Any]]:
        """Run ``analyze_news`` and return (AnalysisResult, serialisable dict)."""
        _, _, pipeline, _, schemas = _pkg()
        tracker = _ProgressTracker(progress)
        result = pipeline.analyze_news(text, settings=settings, llm=llm, search=search,
                                       show_report=False, verbose=False, log_callback=tracker)
        return result, serialise_result(result)


class _ProgressTracker:
    """Maps the pipeline's debug-log messages to a percentage."""

    _claim_done = re.compile(r"^\[(C\d+)\] (verdict:|FAILED:|STOPPED:|classified as)")

    def __init__(self, progress: ProgressFn) -> None:
        self.progress = progress
        self.total = 0
        self.done: set = set()

    def __call__(self, msg: str) -> None:
        m = msg.strip()
        if m.startswith("Stage 1/6"):
            self.progress("validation", 4, "Validating and preprocessing the article")
        elif m.startswith("Stage 2/6"):
            self.progress("claim_extraction", 10, "Extracting claims with the LLM")
        elif re.match(r"^\d+ claims \(\d+ factual\)", m):
            n = re.match(r"^(\d+) claims \((\d+) factual\)", m)
            self.total = int(n.group(1))
            self.progress("claim_extraction", 20, f"{n.group(1)} claims extracted ({n.group(2)} factual)")
        elif m.startswith("Stage 3/6"):
            self.progress("query_generation", 24, "Generating claim-specific search queries")
        elif m.startswith("Stage 4-6/6"):
            self.progress("research", 28, "Searching the web and verifying each claim")
        elif self._claim_done.match(m):
            cid = self._claim_done.match(m).group(1)
            self.done.add(cid)
            total = max(self.total, len(self.done), 1)
            pct = 28 + 62 * len(self.done) / total
            self.progress("research", pct, f"{cid} processed ({len(self.done)}/{total} claims)")
        elif m.startswith("Writing the overall assessment"):
            self.progress("overall", 92, "Writing the overall assessment")
        elif m.startswith("Done."):
            self.progress("finalising", 97, "Preparing the report")


def serialise_result(result) -> Dict[str, Any]:
    """JSON form of the pipeline's AnalysisResult (full page text removed, as in ``save_report``)."""
    _, _, _, _, schemas = _pkg()
    slim = result.model_copy(deep=True)
    for s in slim.sources:
        s.content = ""
    data = slim.model_dump(mode="json")
    counts = result.verdict_counts()
    data["verdict_counts"] = {v.value: counts[v] for v in schemas.VERDICT_ORDER}
    data["verdict_labels"] = {v.value: schemas.VERDICT_LABELS[v] for v in schemas.VERDICT_ORDER}
    data["verdict_colors"] = {v.value: schemas.VERDICT_COLORS[v] for v in schemas.VERDICT_ORDER}
    data["source_category_labels"] = dict(schemas.SOURCE_CATEGORY_LABELS)
    data["claims_total"] = len(result.claims)
    data["factual_claims"] = sum(1 for c in result.claims if c.is_factual)
    data["pipeline_status"] = result.status
    data["confidence_note"] = ("Confidence (0-100; 80+ high, 60-79 moderate, under 60 low) expresses confidence in "
                               "the evidence-based assessment, not the probability that the claim is true.")
    return data


def rebuild_result(data: Dict[str, Any]):
    """Back to the pipeline's AnalysisResult so its own HTML / Markdown renderers can be reused."""
    _, _, _, _, schemas = _pkg()
    return schemas.AnalysisResult.model_validate(data)


def render_report(data: Dict[str, Any], fmt: str) -> str:
    _, _, _, report_generation, _ = _pkg()
    result = rebuild_result(data)
    if fmt == "html":
        body = (report_generation.render_report_html(result) if result.status != "failed"
                else report_generation.render_error_html(result))
        return ("<!doctype html><html><head><meta charset='utf-8'><title>Verification report</title>"
                "<style>body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:32px;color:#111}"
                "a{color:#1f4fd0}</style></head><body>" + body + "</body></html>")
    if fmt == "md":
        return report_generation.render_report_markdown(result)
    raise ValueError(fmt)


def headline_of(result) -> Optional[str]:
    if result.overall is not None:
        return result.overall.headline
    if result.status == "failed":
        return f"Analysis could not be completed (stage: {result.failed_stage or 'unknown'})"
    return None
