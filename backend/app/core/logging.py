"""Logging setup with a redaction filter so API keys can never reach log output."""

from __future__ import annotations

import logging
import os
import re

_SECRET_ENV_NAMES = ("TAVILY_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")
_PATTERNS = [
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{10,})"),
    re.compile(r"\b(AIza[0-9A-Za-z_\-]{20,})"),
    re.compile(r"\b(tvly-[A-Za-z0-9_\-]{8,})"),
]


def redact(text: str) -> str:
    out = str(text)
    for name in _SECRET_ENV_NAMES:
        v = (os.environ.get(name) or "").strip()
        if len(v) >= 6:
            out = out.replace(v, "***")
    for p in _PATTERNS:
        out = p.sub("***", out)
    return out


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:                
            return True
        red = redact(msg)
        if red != msg:
            record.msg, record.args = red, ()
        return True


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if not any(isinstance(f, RedactingFilter) for h in root.handlers for f in h.filters):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        handler.addFilter(RedactingFilter())
        root.addHandler(handler)
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "urllib3", "h5py", "absl", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
