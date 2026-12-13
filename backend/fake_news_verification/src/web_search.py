"""Live web search behind a provider-neutral interface (Tavily implementation).

``SearchProvider`` is deliberately small so another engine can be plugged in
later without touching the rest of the pipeline.  ``TavilySearchProvider``
uses the official ``tavily-python`` SDK:

* ``search``  -> ``TavilyClient.search``  (stage 1: find candidate documents)
* ``extract`` -> ``TavilyClient.extract`` (stage 2: fuller content for the few
  sources that were actually selected)

Both calls are cached in memory, counted against the configured budget,
retried with exponential back-off for transient failures, and never log keys.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .source_assessment import normalize_url
from .config import (
    ConfigurationError,
    PipelineError,
    SearchError,
    Settings,
    UsageTracker,
    convert_exception,
    redact_secrets,
    retry_call,
)


@dataclass
class SearchHit:
    """One search result exactly as returned by the provider."""

    title: str
    url: str
    content: str                                        
    score: Optional[float] = None
    published_date: Optional[str] = None
    raw_content: Optional[str] = None


@dataclass
class ExtractedPage:
    """Result of fetching one page (``text`` is None when it could not be retrieved)."""

    url: str
    text: Optional[str]
    error: Optional[str] = None


class SearchProvider(ABC):
    name: str = "base"

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> List[SearchHit]:
        """Return relevant documents for ``query``."""

    @abstractmethod
    def extract(self, urls: Sequence[str]) -> Dict[str, ExtractedPage]:
        """Fetch fuller content for the given URLs (failures are reported per URL)."""


class TavilySearchProvider(SearchProvider):
    name = "tavily"

    def __init__(
        self,
        api_key: str,
        *,
        search_depth: str = "basic",
        topic: str = "general",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        base_delay: float = 1.5,
        tracker: Optional[UsageTracker] = None,
        client=None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self.search_depth = search_depth
        self.topic = topic
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.tracker = tracker
        self._client = client
        self.sleep = sleep
        self._search_cache: Dict[Tuple, List[SearchHit]] = {}
        self._extract_cache: Dict[str, ExtractedPage] = {}
        self.cache_hits = 0

    @classmethod
    def from_settings(cls, settings: Settings, tracker: Optional[UsageTracker] = None, **kw) -> "TavilySearchProvider":
        settings.validate_search()
        return cls(
            settings.tavily_api_key,
            search_depth=settings.tavily_search_depth,
            topic=settings.tavily_topic,
            timeout_seconds=settings.search_timeout_seconds,
            max_retries=settings.search_max_retries,
            base_delay=settings.retry_base_delay,
            tracker=tracker,
            **kw,
        )

                                                                          
    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                                                                                          
                raise ConfigurationError("TAVILY_API_KEY is missing; live web research cannot run.")
            try:
                from tavily import TavilyClient
            except ImportError as exc:
                raise ConfigurationError(
                    "The 'tavily-python' package is not installed. Run: pip install -r requirements.txt"
                ) from exc
            self._client = TavilyClient(api_key=self._api_key)
        return self._client

    def _call(self, fn: Callable[[], object]):
        def once():
            try:
                return fn()
            except PipelineError:
                raise
            except Exception as exc:                
                raise convert_exception(exc, "Tavily") from None

        return retry_call(once, max_retries=self.max_retries, base_delay=self.base_delay, sleep=self.sleep)

                                                                          
    def search(self, query: str, max_results: int = 5) -> List[SearchHit]:
        key = (query.strip().lower(), max_results, self.search_depth, self.topic)
        if key in self._search_cache:
            self.cache_hits += 1
            return list(self._search_cache[key])

        client = self._get_client()

        def request():
            if self.tracker is not None:
                self.tracker.record_search_call()
            return client.search(
                query=query,
                search_depth=self.search_depth,
                topic=self.topic,
                max_results=max_results,
                include_answer=False,
                include_raw_content=False,
                timeout=self.timeout_seconds,
            )

        response = self._call(request)
        results = (response or {}).get("results") if isinstance(response, dict) else None
        if results is None:
            raise SearchError("Tavily returned an unexpected response format (no 'results' field).")

        hits: List[SearchHit] = []
        for r in results:
            url = (r.get("url") or "").strip()
            if not url:
                continue
            hits.append(
                SearchHit(
                    title=(r.get("title") or url).strip(),
                    url=url,
                    content=(r.get("content") or "").strip(),
                    score=r.get("score"),
                    published_date=r.get("published_date") or None,
                    raw_content=r.get("raw_content") or None,
                )
            )
        self._search_cache[key] = hits
        return list(hits)

    def extract(self, urls: Sequence[str]) -> Dict[str, ExtractedPage]:
        out: Dict[str, ExtractedPage] = {}
        todo: List[str] = []
        for u in urls:
            if u in self._extract_cache:
                self.cache_hits += 1
                out[u] = self._extract_cache[u]
            elif u not in todo:
                todo.append(u)
        if not todo:
            return out

        client = self._get_client()

        def request():
            if self.tracker is not None:
                self.tracker.record_extract_call()
            return client.extract(urls=todo, extract_depth="basic", format="text", timeout=self.timeout_seconds)

        try:
            response = self._call(request)
        except PipelineError as exc:
                                                                                        
            from .config import AuthenticationFailure, CallLimitExceeded, QuotaExceededError

            if isinstance(exc, (AuthenticationFailure, CallLimitExceeded, QuotaExceededError)):
                raise
            for u in todo:
                out[u] = ExtractedPage(u, None, redact_secrets(str(exc))[:200])
            return out

        returned: Dict[str, ExtractedPage] = {}                                                                       
        for r in (response or {}).get("results", []) or []:
            url = r.get("url")
            text = (r.get("raw_content") or "").strip()
            if url:
                returned[normalize_url(url)] = ExtractedPage(url, text or None, None if text else "Page returned no text.")
        for r in (response or {}).get("failed_results", []) or []:
            url = r.get("url")
            if url:
                returned[normalize_url(url)] = ExtractedPage(url, None, str(r.get("error") or "Extraction failed.")[:200])
        for u in todo:
            found = returned.get(normalize_url(u))
            page = ExtractedPage(u, found.text, found.error) if found else ExtractedPage(
                u, None, "Page was not returned by the extraction service."
            )
            self._extract_cache[u] = page
            out[u] = page
        return out
