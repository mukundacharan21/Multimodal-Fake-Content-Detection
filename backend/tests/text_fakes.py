"""Scripted LLM and search fakes for the text pipeline (adapted from the original module's tests,
but bound to ``fake_news_verification.src`` as imported by the backend). No network, no keys."""

from __future__ import annotations

import json
import re
from typing import Dict, List

from pydantic import BaseModel

from fake_news_verification.src.llm_providers import LLMProvider
from fake_news_verification.src.schemas import (
    ClaimEvidenceAssessment,
    ClaimExtractionResult,
    ExtractedClaim,
    OverallAssessmentLLM,
    QueryGenerationResult,
    VerificationLLMOutput,
)
from fake_news_verification.src.web_search import ExtractedPage, SearchHit, SearchProvider

ARTICLE = (
    "India launched a new satellite on 15 August 2026. The satellite will provide free high-speed internet to every "
    "Indian citizen. The mission cost Rs 500 crore. The mission was funded entirely by private companies. "
    "Critics say it is a terrible idea."
)
PIB, HINDU, REUTERS, BOOM = ("https://pib.gov.in/1", "https://www.thehindu.com/2", "https://www.reuters.com/3",
                             "https://www.boomlive.in/fact-check/4")
PAGES = {
    PIB: "ISRO launched the satellite on 15 August 2026 from Sriharikota, the Press Information Bureau said.",
    HINDU: "The Hindu reported the satellite lifted off on 15 August 2026 as planned.",
    REUTERS: "Reuters reported that the mission was financed by the government budget, not by private companies.",
    BOOM: "Fact check: the satellite will offer limited broadband in remote districts, not free internet for everyone.",
}
RESULTS = {"C1": [(PIB, "PIB"), (HINDU, "The Hindu")], "C2": [(BOOM, "BOOM fact check")], "C3": [],
           "C4": [(REUTERS, "Reuters")]}
EXCERPTS = {
    ("C1", "pib.gov.in"): ("supports", "ISRO launched the satellite on 15 August 2026 from Sriharikota"),
    ("C1", "thehindu.com"): ("supports", "the satellite lifted off on 15 August 2026 as planned"),
    ("C2", "boomlive.in"): ("provides_context", "limited broadband in remote districts, not free internet for everyone"),
    ("C4", "reuters.com"): ("contradicts", "the mission was financed by the government budget, not by private companies"),
}
CLAIMS = {
    "C1": "India launched a new satellite on 15 August 2026.",
    "C2": "The satellite will provide free high-speed internet to every Indian citizen.",
    "C3": "The mission cost Rs 500 crore.",
    "C4": "The mission was funded entirely by private companies.",
}
PLAN = {"C1": "SUPPORTED", "C2": "MISLEADING", "C3": "UNVERIFIABLE", "C4": "CONTRADICTED"}


def _claim(cid, text, ctype="factual"):
    return ExtractedClaim(claim_id=cid, original_text=text, normalized_claim=text, claim_type=ctype, category="event",
                          entities=[], dates=[], numbers=[], regions=[], attribution=None, qualifiers=[], context=text)


def _cid(prompt):
    return re.search(r"claim_id: (C\d+)", prompt).group(1)


def _extraction(_p):
    claims = [_claim(c, t) for c, t in CLAIMS.items()] + [_claim("C5", "Critics say it is a terrible idea.", "opinion")]
    return ClaimExtractionResult(article_summary="India launched a satellite; funding and benefits are described.",
                                 claims=claims)


def _queries(prompt):
    ids = re.findall(r"claim_id: (C\d+)", prompt)
    return {"items": [{"claim_id": c, "queries": [
        {"query": f"{c} official data verify satellite", "purpose": "verify", "rationale": "r"},
        {"query": f"{c} independent report challenge satellite", "purpose": "challenge", "rationale": "r"}]}
        for c in ids]}


def _classify(prompt):
    cid = _cid(prompt)
    items = []
    for sid, domain in re.findall(r"--- source_id: (S\d+)\ntitle: .*\ndomain: (\S+)", prompt):
        rel, excerpt = EXCERPTS.get((cid, domain), ("neutral_or_inconclusive", ""))
        items.append(dict(source_id=sid, relationship=rel, relevance="high" if excerpt else "none",
                          directness="direct", evidence_type="secondary", excerpt=excerpt,
                          relevance_explanation="Relevant to the assertion.", confirms=None, contradicts=None,
                          missing_context=None, discrepancies=[], republishes_source_id=None))
    return {"claim_id": cid, "items": items}


def _verify(prompt):
    cid = _cid(prompt)
    verdict = PLAN[cid]
    ev = re.findall(r"evidence_id: (E\d+)\s+\(source_id: (S\d+)\)(?:.|\n)*?relationship \(assessed earlier\): (\w+)",
                    prompt)
    sup = [e for e, _, r in ev if r == "supports"]
    con = [e for e, _, r in ev if r == "contradicts"]
    ctx = [e for e, _, r in ev if r in ("provides_context", "neutral_or_inconclusive")]
    ids = {"SUPPORTED": dict(s=sup, c=[], x=[]), "CONTRADICTED": dict(s=[], c=con, x=[]),
           "UNVERIFIABLE": dict(s=[], c=[], x=ctx)}.get(verdict, dict(s=sup, c=con, x=ctx))
    first = (sup + con + ctx or [None])[0]
    return dict(claim_id=cid, verdict=verdict, confidence_score=80 if verdict != "UNVERIFIABLE" else 55,
                confidence_explanation="Reliable, direct and independent evidence was found.",
                short_explanation=f"Assessment based on [{first}]." if first else "No evidence was retrieved.",
                supporting_evidence_ids=ids["s"], contradicting_evidence_ids=ids["c"], context_evidence_ids=ids["x"],
                missing_information=["Cost could not be established"] if verdict == "UNVERIFIABLE" else [],
                final_reasoning="The cited evidence determines this verdict.",
                why_not_other_verdicts="Other verdicts are not justified by the cited evidence.",
                timeline_notes="Timeline explained." if verdict == "MISLEADING" else None)


OVERALL = {"headline": "Mixed findings", "summary": "C1 is supported, C4 is contradicted and C3 could not be verified.",
           "key_findings": ["C1 supported", "C4 contradicted"], "reader_guidance": "Treat with caution."}


class FakeLLM(LLMProvider):
    name = "fake"

    def __init__(self):
        super().__init__("fake-model", sleep=lambda _s: None)
        self.script = {ClaimExtractionResult: _extraction, QueryGenerationResult: _queries,
                       ClaimEvidenceAssessment: _classify, VerificationLLMOutput: _verify,
                       OverallAssessmentLLM: lambda _p: OVERALL}
        self.calls: List[str] = []

    def _generate_raw(self, system_prompt, prompt, schema):
        self.calls.append(schema.__name__)
        out = self.script[schema](prompt)
        return out.model_dump_json() if isinstance(out, BaseModel) else json.dumps(out)


class FakeSearch(SearchProvider):
    name = "fake-search"

    def __init__(self):
        self.tracker = None
        self.queries: List[str] = []

    def search(self, query, max_results=5):
        self.queries.append(query)
        if self.tracker is not None:
            self.tracker.record_search_call()
        cid = re.match(r"(C\d)", query).group(1)
        return [SearchHit(title=t, url=u, content="snippet text", score=0.8) for u, t in RESULTS.get(cid, [])][:max_results]

    def extract(self, urls) -> Dict[str, ExtractedPage]:
        if self.tracker is not None:
            self.tracker.record_extract_call()
        return {u: (ExtractedPage(u, PAGES[u]) if u in PAGES else ExtractedPage(u, None, "blocked (403)")) for u in urls}
