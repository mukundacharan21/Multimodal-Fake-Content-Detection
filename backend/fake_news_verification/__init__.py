"""Vendored copy of the evidence-first fake news verification project (Text.zip).

The pipeline lives in ``fake_news_verification.src`` and is used unchanged by the web
backend, apart from one backward-compatible addition: ``analyze_news(..., log_callback=...)``
so the website can show live progress. See ``docs/MODEL_INTEGRATION.md``.
"""
