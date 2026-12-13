"""Shared fakes and fixtures. Nothing here touches the network or needs API keys."""

import json
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Type

import pytest
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings, UsageTracker              
from src.llm_providers import LLMProvider              
from src.schemas import EvidenceItem, ExtractedClaim              
from src.web_search import ExtractedPage, SearchHit, SearchProvider              


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: live-API test (needs real keys; skipped by default)")


                                                                               
                                                                                 
                                                                               
class FakeLLM(LLMProvider):
    """Returns scripted output per schema.

    ``script[SchemaClass]`` may be a callable ``(prompt) -> BaseModel | dict | str``,
    a value, or a list consumed in order (the last item repeats).
    """

    name = "fake"

    def __init__(self, script: Optional[Dict[Type[BaseModel], object]] = None, **kw):
        kw.setdefault("sleep", lambda _s: None)
        super().__init__("fake-model", **kw)
        self.script = script or {}
        self.calls: List[Dict[str, str]] = []
        self._pos: Dict[str, int] = {}

    def _generate_raw(self, system_prompt, prompt, schema):
        self.calls.append({"schema": schema.__name__, "prompt": prompt, "system": system_prompt})
        entry = self.script.get(schema)
        if entry is None:
            raise AssertionError(f"FakeLLM has no script for {schema.__name__}")
        if isinstance(entry, list):
            i = self._pos.get(schema.__name__, 0)
            self._pos[schema.__name__] = i + 1
            entry = entry[min(i, len(entry) - 1)]
        if callable(entry):
            entry = entry(prompt)
        if isinstance(entry, BaseModel):
            return entry.model_dump_json()
        if isinstance(entry, dict):
            return json.dumps(entry)
        if isinstance(entry, Exception):
            raise entry
        return str(entry)

    def count(self, schema_name: str) -> int:
        return sum(1 for c in self.calls if c["schema"] == schema_name)


                                                                               
                      
                                                                               
class FakeSearch(SearchProvider):
    name = "fake-search"

    def __init__(self, results_for: Optional[Callable[[str], List[SearchHit]]] = None,
                 pages: Optional[Dict[str, str]] = None, fail_extract: Sequence[str] = (),
                 search_error: Optional[Exception] = None, tracker: Optional[UsageTracker] = None):
        self.results_for = results_for or (lambda q: [])
        self.pages = pages or {}
        self.fail_extract = set(fail_extract)
        self.search_error = search_error
        self.tracker = tracker
        self.queries: List[str] = []
        self.extracted: List[str] = []

    def search(self, query, max_results=5):
        self.queries.append(query)
        if self.tracker:
            self.tracker.record_search_call()
        if self.search_error is not None:
            err = self.search_error
            if callable(err):
                err = err(query)
            if err is not None:
                raise err
        return self.results_for(query)[:max_results]

    def extract(self, urls):
        if self.tracker:
            self.tracker.record_extract_call()
        out = {}
        for u in urls:
            self.extracted.append(u)
            if u in self.fail_extract or u not in self.pages:
                out[u] = ExtractedPage(u, None, "blocked (403)")
            else:
                out[u] = ExtractedPage(u, self.pages[u])
        return out


def hit(url: str, title: str = "", content: str = "snippet text", score: float = 0.8, date: Optional[str] = None) -> SearchHit:
    return SearchHit(title=title or f"Title for {url}", url=url, content=content, score=score, published_date=date)


                                                                               
                  
                                                                               
def make_claim(cid: str = "C1", text: str = "India launched a satellite on 15 August 2026.",
               ctype: str = "factual", **kw) -> ExtractedClaim:
    base = dict(claim_id=cid, original_text=text, normalized_claim=text, claim_type=ctype, category="event",
                entities=[], dates=[], numbers=[], regions=[], attribution=None, qualifiers=[], context=text)
    base.update(kw)
    return ExtractedClaim(**base)


def make_evidence(eid="E1", cid="C1", sid="S1", rel="supports", category="primary", domain="pib.gov.in",
                  excerpt="India launched a satellite on 15 August 2026.", group="G1", url=None,
                  evidence_type="primary", **kw) -> EvidenceItem:
    base = dict(
        evidence_id=eid, claim_id=cid, source_id=sid, source_title=f"Page {sid}", publisher=domain,
        url=url or f"https://{domain}/{sid.lower()}", domain=domain, publication_date=None,
        retrieval_date="2026-11-16 00:00:00 UTC", source_category=category, effective_category=category,
        excerpt=excerpt, evidence_relationship=rel, relevance="high", directness="direct",
        evidence_type=evidence_type, relevance_explanation="Directly addresses the claim.",
        content_status="full_text", independence_group=group,
    )
    base.update(kw)
    return EvidenceItem(**base)


def verdict_json(claim_id="C1", verdict="SUPPORTED", score=85, sup=(), con=(), ctx=(), missing=(), timeline=None,
                 short="Evidence [E1] supports the claim.", **kw) -> dict:
    d = dict(
        claim_id=claim_id, verdict=verdict, confidence_score=score,
        confidence_explanation="Reliable, direct and independent evidence was found.",
        short_explanation=short, supporting_evidence_ids=list(sup), contradicting_evidence_ids=list(con),
        context_evidence_ids=list(ctx), missing_information=list(missing),
        final_reasoning="The cited evidence determines this verdict.",
        why_not_other_verdicts="Other verdicts are not justified by the cited evidence.", timeline_notes=timeline,
    )
    d.update(kw)
    return d


def parse_evidence_from_prompt(prompt: str):
    """(evidence_id, source_id, relationship) triples from a verification prompt."""
    out = []
    for m in re.finditer(r"evidence_id: (E\d+)\s+\(source_id: (S\d+)\)(?:.|\n)*?relationship \(assessed earlier\): (\w+)", prompt):
        out.append(m.groups())
    return out


@pytest.fixture
def settings() -> Settings:
    return Settings.from_env(env={
        "ACTIVE_LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "gem-test-key-123456", "GEMINI_MODEL": "test-gemini",
        "OPENAI_API_KEY": "sk-test-key-1234567890", "OPENAI_MODEL": "test-openai", "TAVILY_API_KEY": "tvly-test-key-1234",
    })
