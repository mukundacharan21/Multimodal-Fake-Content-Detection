"""Evidence-first fake news detection and claim verification system (Version 1).

Typical notebook use::

    from src import analyze_news
    result = analyze_news(NEWS_TEXT)

Each stage is also importable on its own (see the module docstrings).
"""

from .config import Settings, UsageTracker
from .pipeline import analyze_news, analyze_single_claim, build_components
from .report_generation import display_report, render_report_html, render_report_markdown, save_report
from .schemas import AnalysisResult, Verdict

__all__ = [
    "Settings",
    "UsageTracker",
    "analyze_news",
    "analyze_single_claim",
    "build_components",
    "display_report",
    "render_report_html",
    "render_report_markdown",
    "save_report",
    "AnalysisResult",
    "Verdict",
]
