"""Configuration, error types, retry logic, call budgets and secret redaction.

Everything that is configurable comes from environment variables (optionally
loaded from a local ``.env`` file).  API keys are never printed: use
``Settings.describe()`` for a safe summary and ``redact_secrets()`` for any
text that might contain a credential.
"""

import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Set, TypeVar

T = TypeVar("T")

SUPPORTED_PROVIDERS = ("gemini", "openai")


                                                                               
            
                                                                               
class PipelineError(Exception):
    """Base class for all expected, user-presentable pipeline errors."""


class ConfigurationError(PipelineError):
    """Missing / invalid configuration (keys, provider, model names)."""


class InputValidationError(PipelineError):
    """The user's article text failed validation."""


class AuthenticationFailure(PipelineError):
    """A service rejected our credentials."""


class ServiceRateLimitError(PipelineError):
    """A service reported a rate limit or quota problem (retryable with back-off)."""


class QuotaExceededError(PipelineError):
    """A plan / billing quota is exhausted (not retryable)."""


class TransientServiceError(PipelineError):
    """Timeouts, connection resets and 5xx errors (retryable)."""


class ProviderRequestError(PipelineError):
    """The request itself was rejected (bad model name, bad parameters ...)."""


class StructuredOutputError(PipelineError):
    """The LLM did not return valid structured output after all retries."""


class SemanticValidationError(ValueError):
    """Output was well-formed JSON but violated a pipeline rule (e.g. bad IDs)."""


class CitationValidationError(SemanticValidationError):
    """Output cited a source / evidence id (or URL) that was not retrieved."""


class SearchError(PipelineError):
    """Web search or page extraction failed."""


class CallLimitExceeded(PipelineError):
    """A configured API-call budget was exhausted."""


                                                                               
                  
                                                                               
_SECRETS: Set[str] = set()


def register_secret(value: Optional[str]) -> None:
    """Remember a credential so it can be scrubbed from any text we emit."""
    if value and len(value) >= 6:
        _SECRETS.add(value)


def redact_secrets(text: str) -> str:
    """Replace any registered credential (and common key patterns) with ***."""
    out = str(text)
    for secret in _SECRETS:
        out = out.replace(secret, "***")
    out = re.sub(r"\b(sk-[A-Za-z0-9_\-]{10,})", "***", out)
    out = re.sub(r"\b(AIza[0-9A-Za-z_\-]{20,})", "***", out)
    out = re.sub(r"\b(tvly-[A-Za-z0-9_\-]{8,})", "***", out)
    return out


                                                                               
          
                                                                               
def _clean(value: Optional[str]) -> str:
    """Strip whitespace/quotes; treat '.env.example' placeholders as unset."""
    v = (value or "").strip().strip('"').strip("'").strip()
    if v.lower().startswith("your_") or v.lower() in {"changeme", "none", "null"}:
        return ""
    return v


def _int(env: Mapping[str, str], name: str, default: int, minimum: int = 0) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        raise ConfigurationError(f"{name} must be an integer, got {raw!r}.")


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigurationError(f"{name} must be a number, got {raw!r}.")


def _bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = (env.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """All runtime configuration for one analysis session."""

    active_llm_provider: str = "gemini"
    gemini_api_key: str = ""
    openai_api_key: str = ""
    tavily_api_key: str = ""
    gemini_model: str = ""
    openai_model: str = ""

                  
    min_article_chars: int = 25
    max_article_chars: int = 15000

                                                                             
    max_claims: int = 10
    max_non_factual_claims: int = 5
    searches_per_claim: int = 2
    results_per_search: int = 5
    sources_per_claim: int = 3
    tavily_search_depth: str = "basic"
    tavily_topic: str = "general"
    use_extract: bool = True
    max_source_chars: int = 20000
    passage_chars: int = 2500

                                 
    max_search_calls: int = 40
    max_extract_calls: int = 20
    max_llm_calls: int = 80

                
    llm_max_retries: int = 2
    search_max_retries: int = 2
    retry_base_delay: float = 1.5
    llm_timeout_seconds: float = 90.0
    search_timeout_seconds: float = 30.0

    extra: Dict[str, str] = field(default_factory=dict)

                                                                          
    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
        dotenv_path: Optional[Path] = None,
        provider_override: Optional[str] = None,
    ) -> "Settings":
        """Build settings from environment variables.

        ``env`` can be a plain dict (used by unit tests); when omitted the real
        process environment is used after loading a ``.env`` file if present.
        """
        if env is None:
            try:
                from dotenv import load_dotenv

                load_dotenv(dotenv_path=dotenv_path, override=False)
            except ImportError:                                            
                pass
            env = os.environ

        provider = (provider_override or env.get("ACTIVE_LLM_PROVIDER") or "gemini").strip().lower()
        s = cls(
            active_llm_provider=provider,
            gemini_api_key=_clean(env.get("GEMINI_API_KEY")),
            openai_api_key=_clean(env.get("OPENAI_API_KEY")),
            tavily_api_key=_clean(env.get("TAVILY_API_KEY")),
            gemini_model=_clean(env.get("GEMINI_MODEL")),
            openai_model=_clean(env.get("OPENAI_MODEL")),
            min_article_chars=_int(env, "MIN_ARTICLE_CHARS", 25, 1),
            max_article_chars=_int(env, "MAX_ARTICLE_CHARS", 15000, 100),
            max_claims=_int(env, "MAX_CLAIMS", 10, 1),
            max_non_factual_claims=_int(env, "MAX_NON_FACTUAL_CLAIMS", 5, 0),
            searches_per_claim=min(_int(env, "SEARCHES_PER_CLAIM", 2, 1), 3),
            results_per_search=_int(env, "RESULTS_PER_SEARCH", 5, 1),
            sources_per_claim=min(_int(env, "SOURCES_PER_CLAIM", 3, 1), 5),
            tavily_search_depth=(env.get("TAVILY_SEARCH_DEPTH") or "basic").strip().lower(),
            tavily_topic=(env.get("TAVILY_TOPIC") or "general").strip().lower(),
            use_extract=_bool(env, "USE_EXTRACT", True),
            max_source_chars=_int(env, "MAX_SOURCE_CHARS", 20000, 1000),
            passage_chars=_int(env, "PASSAGE_CHARS", 2500, 500),
            max_search_calls=_int(env, "MAX_SEARCH_CALLS", 40, 1),
            max_extract_calls=_int(env, "MAX_EXTRACT_CALLS", 20, 0),
            max_llm_calls=_int(env, "MAX_LLM_CALLS", 80, 1),
            llm_max_retries=_int(env, "LLM_MAX_RETRIES", 2, 0),
            search_max_retries=_int(env, "SEARCH_MAX_RETRIES", 2, 0),
            retry_base_delay=_float(env, "RETRY_BASE_DELAY", 1.5),
            llm_timeout_seconds=_float(env, "LLM_TIMEOUT_SECONDS", 90.0),
            search_timeout_seconds=_float(env, "SEARCH_TIMEOUT_SECONDS", 30.0),
        )
        for secret in (s.gemini_api_key, s.openai_api_key, s.tavily_api_key):
            register_secret(secret)
        return s

                                                                          
    @property
    def active_api_key(self) -> str:
        return self.gemini_api_key if self.active_llm_provider == "gemini" else self.openai_api_key

    @property
    def active_model(self) -> str:
        return self.gemini_model if self.active_llm_provider == "gemini" else self.openai_model

    def validate_llm(self) -> None:
        """Raise ConfigurationError with an actionable message if the LLM setup is unusable."""
        p = self.active_llm_provider
        if p not in SUPPORTED_PROVIDERS:
            raise ConfigurationError(
                f"ACTIVE_LLM_PROVIDER={p!r} is not supported. Use one of: {', '.join(SUPPORTED_PROVIDERS)}."
            )
        key_name = "GEMINI_API_KEY" if p == "gemini" else "OPENAI_API_KEY"
        model_name = "GEMINI_MODEL" if p == "gemini" else "OPENAI_MODEL"
        if not self.active_api_key:
            raise ConfigurationError(
                f"{key_name} is missing. Add it to your .env file (see .env.example) "
                f"or switch ACTIVE_LLM_PROVIDER."
            )
        if not self.active_model:
            raise ConfigurationError(
                f"{model_name} is missing. Model ids change often, so none is hardcoded: copy a "
                f"currently supported model id from the {p.capitalize()} documentation into your .env file."
            )

    def validate_search(self) -> None:
        if not self.tavily_api_key:
            raise ConfigurationError(
                "TAVILY_API_KEY is missing. Live web research needs a Tavily key "
                "(https://tavily.com). Add it to your .env file."
            )
        if self.tavily_search_depth not in {"basic", "advanced", "fast", "ultra-fast"}:
            raise ConfigurationError("TAVILY_SEARCH_DEPTH must be basic, advanced, fast or ultra-fast.")
        if self.tavily_topic not in {"general", "news", "finance"}:
            raise ConfigurationError("TAVILY_TOPIC must be general, news or finance.")

    def validate_all(self) -> None:
        self.validate_llm()
        self.validate_search()

    def describe(self) -> Dict[str, str]:
        """Safe, human-readable summary (never contains key values)."""
        mark = lambda v: "set" if v else "MISSING"              
        return {
            "ACTIVE_LLM_PROVIDER": self.active_llm_provider,
            "Active model": self.active_model or "MISSING",
            "GEMINI_API_KEY": mark(self.gemini_api_key),
            "OPENAI_API_KEY": mark(self.openai_api_key),
            "TAVILY_API_KEY": mark(self.tavily_api_key),
            "Claims cap": str(self.max_claims),
            "Searches per claim": str(self.searches_per_claim),
            "Sources per claim": str(self.sources_per_claim),
            "Call budgets (LLM/search/extract)": f"{self.max_llm_calls}/{self.max_search_calls}/{self.max_extract_calls}",
        }

    def __repr__(self) -> str:                                  
        return f"Settings(provider={self.active_llm_provider!r}, model={self.active_model!r}, keys=<hidden>)"


                                                                               
                               
                                                                               
@dataclass
class UsageTracker:
    """Counts real API requests and enforces the configured budgets."""

    max_llm_calls: int = 80
    max_search_calls: int = 40
    max_extract_calls: int = 20
    llm_calls: int = 0
    search_calls: int = 0
    extract_calls: int = 0

    @classmethod
    def from_settings(cls, s: Settings) -> "UsageTracker":
        return cls(s.max_llm_calls, s.max_search_calls, s.max_extract_calls)

    def record_llm_call(self) -> None:
        if self.llm_calls >= self.max_llm_calls:
            raise CallLimitExceeded(f"LLM call budget ({self.max_llm_calls}) exhausted.")
        self.llm_calls += 1

    def record_search_call(self) -> None:
        if self.search_calls >= self.max_search_calls:
            raise CallLimitExceeded(f"Search call budget ({self.max_search_calls}) exhausted.")
        self.search_calls += 1

    def record_extract_call(self) -> None:
        if self.extract_calls >= self.max_extract_calls:
            raise CallLimitExceeded(f"Extract call budget ({self.max_extract_calls}) exhausted.")
        self.extract_calls += 1


                                                                               
                                 
                                                                               
def is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, (ServiceRateLimitError, TransientServiceError))


def retry_call(
    fn: Callable[[], T],
    *,
    max_retries: int = 2,
    base_delay: float = 1.5,
    max_delay: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
    retryable: Callable[[BaseException], bool] = is_retryable,
    on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
) -> T:
    """Call ``fn`` and retry recoverable failures with exponential back-off + jitter."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:                                                             
            if attempt >= max_retries or not retryable(exc):
                raise
            delay = min(max_delay, base_delay * (2**attempt))
            delay *= 1 + random.random() * 0.25
            if on_retry:
                on_retry(attempt + 1, exc, delay)
            sleep(delay)
            attempt += 1


                                                                               
                                                        
                                                                               
_AUTH_NAMES = {"AuthenticationError", "InvalidAPIKeyError", "MissingAPIKeyError"}
_FORBIDDEN_NAMES = {"PermissionDeniedError", "ForbiddenError"}
_RATE_NAMES = {"RateLimitError", "UsageLimitExceededError", "TavilyKeylessLimitError"}
_TRANSIENT_NAMES = {
    "APITimeoutError", "TimeoutError", "Timeout", "ReadTimeout", "ConnectTimeout",
    "APIConnectionError", "ConnectionError", "ConnectError", "ReadError",
    "RemoteProtocolError", "ServerError", "InternalServerError", "ChunkedEncodingError",
}
_BAD_REQUEST_NAMES = {"BadRequestError", "NotFoundError", "UnprocessableEntityError"}


def convert_exception(exc: BaseException, service: str) -> PipelineError:
    """Map an arbitrary SDK exception onto one of our PipelineError subclasses.

    The message is redacted so credentials never reach logs or notebook output.
    """
    if isinstance(exc, PipelineError):
        return exc
    names = {c.__name__ for c in type(exc).__mro__}
    msg = redact_secrets(str(exc))[:400]
    lower = msg.lower()
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = getattr(exc, "code", None)
    if not isinstance(status, int):
        status = None

    key_markers = ("api key not valid", "api_key_invalid", "invalid api key", "incorrect api key",
                   "invalid_api_key", "api key is invalid", "unauthorized")
    quota_markers = ("plan", "quota", "billing", "credits", "usage limit")

    if names & _AUTH_NAMES or status == 401 or any(m in lower for m in key_markers):
        return AuthenticationFailure(f"{service} rejected the API key ({type(exc).__name__}). Check your .env file.")
    if names & _FORBIDDEN_NAMES or status in (403, 432, 433):
        if any(m in lower for m in quota_markers) or status in (432, 433):
            return QuotaExceededError(f"{service} quota/plan limit reached: {msg}")
        return AuthenticationFailure(f"{service} denied access (permission problem): {msg}")
    if names & _RATE_NAMES or status == 429:
        return ServiceRateLimitError(f"{service} rate limit or quota reached: {msg}")
    if names & _TRANSIENT_NAMES or status in (408, 409, 500, 502, 503, 504, 529) or (status or 0) >= 500:
        return TransientServiceError(f"{service} temporary failure ({type(exc).__name__}): {msg}")
    if names & _BAD_REQUEST_NAMES or status in (400, 404, 422):
        return ProviderRequestError(
            f"{service} rejected the request ({type(exc).__name__}). "
            f"If this mentions the model, check your *_MODEL setting. Details: {msg}"
        )
    return ProviderRequestError(f"{service} request failed ({type(exc).__name__}): {msg}")
