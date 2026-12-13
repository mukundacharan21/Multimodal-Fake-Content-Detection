"""OPTIONAL live integration test. Uses real API keys and spends credits.

Run explicitly:   RUN_LIVE_TESTS=1 python -m pytest tests/test_integration_live.py -m integration -s
It is skipped by default, so the normal unit-test suite never needs credentials.
"""

import os

import pytest

from src.config import Settings

pytestmark = pytest.mark.integration

LIVE = os.environ.get("RUN_LIVE_TESTS") == "1"


@pytest.mark.skipif(not LIVE, reason="set RUN_LIVE_TESTS=1 (and real keys in .env) to run live tests")
def test_live_end_to_end_small_article():
    from src.pipeline import analyze_news

    settings = Settings.from_env()
    settings.validate_all()
    settings.max_claims = 2
    text = ("The Reserve Bank of India is the central bank of India. "
            "The Reserve Bank of India is headquartered in Mumbai.")
    result = analyze_news(text, settings=settings, show_report=False, verbose=True)
    assert result.status in {"completed", "completed_with_limitations"}
    assert result.metadata.searches_performed >= 1
    for s in result.sources:
        assert s.url.startswith("http")
