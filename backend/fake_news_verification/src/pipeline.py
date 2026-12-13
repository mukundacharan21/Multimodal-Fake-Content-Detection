"""End-to-end orchestration: ``analyze_news(news_text)``.

Pipeline stages (each one lives in its own module and is independently callable):

 1  input validation + preprocessing      claim_extraction.validate_article_text
 2  claim extraction (LLM, validated)      claim_extraction.extract_claims
 3  search-query generation (per claim)    query_generation.generate_queries
 4  live search + source selection         evidence_extraction.retrieve_sources
 5  evidence classification + excerpts     evidence_extraction.classify_evidence
 6  claim verification + confidence        verification.verify_claim
 7  overall assessment + report            report_generation.*

Error policy: configuration / authentication / quota problems stop the affected
stage with a clear message; one claim failing never invents a verdict for it and
does not prevent the other claims from being analysed.
"""

import time
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple

from .claim_extraction import extract_claims, validate_article_text
from .config import (
    AuthenticationFailure,
    CallLimitExceeded,
    ConfigurationError,
    InputValidationError,
    PipelineError,
    QuotaExceededError,
    Settings,
    UsageTracker,
    redact_secrets,
)
from .evidence_extraction import IdAllocator, SourceRegistry, classify_evidence, retrieve_sources
from .llm_providers import LLMProvider, create_llm_provider
from .query_generation import fallback_queries, generate_queries
from .report_generation import display_report, generate_overall_assessment
from .schemas import (
    AnalysisResult,
    ClaimAnalysis,
    ExtractedClaim,
    ResearchMetadata,
    SearchQuery,
    Verdict,
)
from .verification import non_factual_verification, verify_claim
from .web_search import SearchProvider, TavilySearchProvider

_FATAL = (AuthenticationFailure, QuotaExceededError, CallLimitExceeded, ConfigurationError)


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def build_components(
    settings: Settings,
    llm: Optional[LLMProvider] = None,
    search: Optional[SearchProvider] = None,
) -> Tuple[LLMProvider, SearchProvider, UsageTracker]:
    """Create (or reuse) the LLM provider and search provider with one shared call budget."""
    tracker = UsageTracker.from_settings(settings)
    if llm is None:
        llm = create_llm_provider(settings, tracker)
    elif getattr(llm, "tracker", None) is None:
        llm.tracker = tracker
    else:
        tracker = llm.tracker
    if search is None:
        search = TavilySearchProvider.from_settings(settings, tracker)
    elif getattr(search, "tracker", None) is None:
        search.tracker = tracker
    return llm, search, tracker


def _failed(stage: str, errors: List[str], base: AnalysisResult) -> AnalysisResult:
    base.status = "failed"
    base.failed_stage = stage
    base.errors = [redact_secrets(e) for e in errors]
    return base


def research_and_verify_claim(
    claim: ExtractedClaim,
    queries: List[SearchQuery],
    llm: LLMProvider,
    search: SearchProvider,
    registry: SourceRegistry,
    ids: IdAllocator,
    settings: Settings,
    log: Callable[[str], None],
    counters: Dict[str, int],
) -> ClaimAnalysis:
    """Stages 4-6 for one factual claim. Raises fatal errors; wraps recoverable ones in ``status='error'``."""
    analysis = ClaimAnalysis(claim=claim, status="verified", queries=queries)
    try:
        research = retrieve_sources(claim, queries, search, registry, settings, log)
        counters["search_failures"] += research.search_failures
        counters["extraction_failures"] += research.extraction_failures
        analysis.source_ids = [s.source_id for s in research.sources]
        analysis.limitations.extend(research.limitations)

        classification = classify_evidence(claim, research.sources, llm, ids, settings, log)
        counters["rejected_excerpts"] += classification.rejected_excerpts
        analysis.evidence = classification.items
        analysis.limitations.extend(classification.limitations)
        log(f"[{claim.claim_id}] {len(research.sources)} sources -> {len(classification.items)} usable evidence items")

        analysis.verification = verify_claim(claim, analysis.evidence, analysis.limitations, llm, settings, log)
        log(f"[{claim.claim_id}] verdict: {analysis.verification.verdict.value}")
    except _FATAL:
        raise
    except PipelineError as exc:
        analysis.status = "error"
        analysis.verification = None
        analysis.error = redact_secrets(str(exc))
        log(f"[{claim.claim_id}] FAILED: {analysis.error}")
    return analysis


def analyze_news(
    news_text: str,
    *,
    settings: Optional[Settings] = None,
    llm: Optional[LLMProvider] = None,
    search: Optional[SearchProvider] = None,
    provider_override: Optional[str] = None,
    show_report: bool = True,
    verbose: bool = True,
    log_callback: Optional[Callable[[str], None]] = None,
) -> AnalysisResult:
    """Run the complete evidence-first verification pipeline on pasted English news text.

    Returns an ``AnalysisResult`` (also when something fails: see ``status`` / ``errors``).
    With ``show_report=True`` the full report is rendered in the notebook.

    ``log_callback`` (optional, added for the web integration) receives every debug-log
    message as it is produced so a caller can display live progress. It never changes the
    analysis; exceptions raised by the callback are swallowed.
    """
    started = time.time()
    debug: List[str] = []

    def log(msg: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S')}  {msg}"
        debug.append(line)
        if verbose:
            print(line)
        if log_callback is not None:
            try:
                log_callback(msg)
            except Exception:                                                                   
                pass

    result = AnalysisResult(status="completed", debug_log=debug)
    result.metadata.analysis_timestamp = _now_utc()

    def finish(r: AnalysisResult) -> AnalysisResult:
        r.metadata.duration_seconds = round(time.time() - started, 1)
        if show_report:
            display_report(r)
        return r

    try:
        settings = settings or Settings.from_env(provider_override=provider_override)
    except ConfigurationError as exc:
        return finish(_failed("configuration", [str(exc)], result))

                                                    
    log("Stage 1/6: validating and preprocessing the article text")
    validation = validate_article_text(news_text, settings)
    result.input_warnings = validation.warnings
    if not validation.ok:
        return finish(_failed("input_validation", validation.errors, result))
    article = validation.cleaned_text
    result.article_text = article

                               
    try:
        if llm is None:
            settings.validate_llm()
        if search is None:
            settings.validate_search()
        llm, search, tracker = build_components(settings, llm, search)
    except ConfigurationError as exc:
        return finish(_failed("configuration", [str(exc)], result))
    result.metadata.llm_provider = getattr(llm, "name", "custom")
    result.metadata.llm_model = getattr(llm, "model", "")
    result.metadata.search_provider = getattr(search, "name", "custom")

                                
    log("Stage 2/6: extracting claims")
    try:
        outcome = extract_claims(article, llm, settings)
    except PipelineError as exc:
        return finish(_failed("claim_extraction", [str(exc)], result))
    result.article_summary = outcome.summary
    result.claims = outcome.claims
    result.limitations.extend(outcome.warnings)
    if not outcome.claims:
        return finish(_failed("claim_extraction", ["No claims were found in the text. Paste a complete news article."], result))
    factual = [c for c in outcome.claims if c.is_factual]
    log(f"  {len(outcome.claims)} claims ({len(factual)} factual)")

                                                                      
    queries: Dict[str, List[SearchQuery]] = {}
    if factual:
        log("Stage 3/6: generating claim-specific search queries")
        try:
            queries = generate_queries(factual, llm, settings)
        except _FATAL as exc:
            return finish(_failed("query_generation", [str(exc)], result))
        except PipelineError as exc:
            result.limitations.append(
                f"Query generation by the model failed ({redact_secrets(str(exc))[:160]}); simple fallback queries built "
                "from the claim text were used instead."
            )
            queries = {c.claim_id: fallback_queries(c, settings.searches_per_claim) for c in factual}

                                                     
    log("Stage 4-6/6: researching and verifying each claim")
    registry, ids = SourceRegistry(), IdAllocator()
    counters = {"search_failures": 0, "extraction_failures": 0, "rejected_excerpts": 0}
    fatal_message: Optional[str] = None
    for claim in outcome.claims:
        if not claim.is_factual:
            result.claim_analyses.append(
                ClaimAnalysis(claim=claim, status="not_applicable", verification=non_factual_verification(claim))
            )
            log(f"[{claim.claim_id}] classified as {claim.claim_type}: not verified as a fact")
            continue
        if fatal_message:
            result.claim_analyses.append(
                ClaimAnalysis(claim=claim, status="error", error=f"Skipped because an earlier stage failed: {fatal_message}")
            )
            continue
        try:
            analysis = research_and_verify_claim(
                claim, queries.get(claim.claim_id) or fallback_queries(claim, settings.searches_per_claim),
                llm, search, registry, ids, settings, log, counters,
            )
        except _FATAL as exc:
            fatal_message = redact_secrets(str(exc))
            log(f"[{claim.claim_id}] STOPPED: {fatal_message}")
            analysis = ClaimAnalysis(claim=claim, status="error", error=fatal_message)
            result.errors.append(fatal_message)
        result.claim_analyses.append(analysis)

    result.sources = registry.all()

                        
    log("Writing the overall assessment")
    verified_any = any(a.status == "verified" for a in result.claim_analyses)
    if not verified_any and factual:
        result.failed_stage = "verification"
        result.errors = result.errors or [
            "None of the factual claims could be verified because processing failed for every claim (see the claim notes)."
        ]
        result.status = "failed"
    else:
        result.overall = generate_overall_assessment(result, llm if fatal_message is None else None, settings)
        result.status = "completed"

                 
    for a in result.claim_analyses:
        for note in a.limitations:
            result.limitations.append(f"{a.claim.claim_id}: {note}")
        if a.status == "error":
            result.limitations.append(f"{a.claim.claim_id}: verification did not complete ({a.error}).")
        elif a.verification and a.verification.verdict == Verdict.UNVERIFIABLE and a.status == "verified":
            result.limitations.append(f"{a.claim.claim_id}: insufficient reliable evidence was retrieved to verify this claim.")
        elif a.verification and a.verification.verdict == Verdict.DISPUTED:
            result.limitations.append(f"{a.claim.claim_id}: credible sources conflict; the disagreement is reported, not resolved.")
    all_evidence = [e for a in result.claim_analyses for e in a.evidence]
    no_date = [e for e in all_evidence if not e.publication_date]
    if no_date:
        result.limitations.append(
            f"Publication dates were unavailable for {len(no_date)} of {len(all_evidence)} evidence items, which limits "
            "judgements about whether information is current."
        )
    if result.input_warnings:
        result.limitations.extend(result.input_warnings)
    if result.status == "completed" and (result.errors or any(a.status == "error" for a in result.claim_analyses)):
        result.status = "completed_with_limitations"

              
    m = result.metadata
    m.claims_analyzed = sum(1 for a in result.claim_analyses if a.status == "verified")
    m.searches_performed = tracker.search_calls
    m.extract_calls = tracker.extract_calls
    m.llm_calls = tracker.llm_calls
    m.unique_search_results_seen = len(registry.seen_result_keys)
    m.unique_sources_retrieved = len(result.sources)
    m.usable_evidence_items = sum(1 for e in all_evidence if e.is_usable)
    m.search_failures = counters["search_failures"]
    m.extraction_failures = counters["extraction_failures"]
    m.rejected_excerpts = counters["rejected_excerpts"]
    log(f"Done. Status: {result.status}")
    return finish(result)


                                                                               
                                                        
                                                                               
def analyze_single_claim(
    claim_text: str,
    context: str = "",
    *,
    settings: Optional[Settings] = None,
    llm: Optional[LLMProvider] = None,
    search: Optional[SearchProvider] = None,
    verbose: bool = False,
) -> ClaimAnalysis:
    """Verify one already-extracted claim (skips claim extraction; useful for benchmarking verification alone)."""
    settings = settings or Settings.from_env()
    llm, search, _tracker = build_components(settings, llm, search)
    claim = ExtractedClaim(
        claim_id="C1", original_text=claim_text, normalized_claim=claim_text, claim_type="factual",
        category="other", entities=[], dates=[], numbers=[], regions=[], attribution=None, qualifiers=[],
        context=context or claim_text,
    )
    log = (lambda m: print(m)) if verbose else (lambda _m: None)
    queries = generate_queries([claim], llm, settings).get("C1") or fallback_queries(claim, settings.searches_per_claim)
    counters = {"search_failures": 0, "extraction_failures": 0, "rejected_excerpts": 0}
    return research_and_verify_claim(claim, queries, llm, search, SourceRegistry(), IdAllocator(), settings, log, counters)
