"""Overall assessment, report rendering (HTML + Markdown), tables and charts.

All text that originates from the web or from an LLM is HTML-escaped before it
is rendered, and links are only emitted for http(s) URLs, so a malicious page
cannot inject markup or scripts into the notebook output.
"""

import html
import re
from typing import Dict, List, Optional

import pandas as pd

from .config import PipelineError, SemanticValidationError, Settings
from .llm_providers import LLMProvider, make_nonce, wrap_untrusted
from .schemas import (
    SOURCE_CATEGORY_LABELS,
    VERDICT_COLORS,
    VERDICT_LABELS,
    VERDICT_ORDER,
    VERDICT_SYMBOLS,
    AnalysisResult,
    ClaimAnalysis,
    EvidenceItem,
    OverallAssessment,
    OverallAssessmentLLM,
    Verdict,
)
from .source_assessment import is_http_url

                                                                               
                            
                                                                               
def describe_verdict_profile(counts: Dict[Verdict, int]) -> str:
    """Purely descriptive summary of the distribution (no real/fake percentage)."""
    parts = [f"{n} {VERDICT_LABELS[v].lower()}" for v, n in counts.items() if n]
    return ", ".join(parts) if parts else "no claims were assessed"


def deterministic_assessment(result: AnalysisResult) -> OverallAssessment:
    counts = result.verdict_counts()
    profile = describe_verdict_profile(counts)
    n_err = sum(1 for a in result.claim_analyses if a.status == "error")
    summary = (
        f"The article's claims were assessed individually: {profile}. "
        "This overview simply restates the claim-level findings and does not label the article as entirely real "
        "or fake; read the claim-by-claim analysis for the evidence."
    )
    if n_err:
        summary += f" {n_err} claim(s) could not be verified because a processing stage failed."
    return OverallAssessment(
        headline="Mixed or incomplete findings - see claim-level results",
        summary=summary,
        key_findings=[],
        reader_guidance="Treat unverifiable or contradicted claims with caution and consult the cited sources.",
        verdict_profile=profile,
        generated_by="system",
    )


OVERALL_INSTRUCTIONS = """TASK: Write a balanced overall assessment of a news article from its claim-level verification results.

Rules:
- Base every statement ONLY on the claim results listed below. Do not add facts, sources, numbers or opinions.
- Do NOT label the article simply "real" or "fake". One contradicted claim does not make an article fake, and many
  supported claims do not make it entirely true. Describe the mixture of findings honestly, including uncertainty.
- Do not give a real/fake percentage or a numeric score.
- Refer to claims by their ids (C1, C2 ...). Mention which central assertions are supported, contradicted,
  misleading, unverifiable, etc., and how that should affect how a reader treats the article.
- Return: headline (short neutral descriptor), summary (3-6 sentences), key_findings (3-6 short bullet strings that
  each mention claim ids), reader_guidance (1-2 sentences of practical caution)."""


def generate_overall_assessment(
    result: AnalysisResult, llm: Optional[LLMProvider], settings: Optional[Settings] = None
) -> OverallAssessment:
    """LLM-written narrative based strictly on claim results; deterministic fallback if the LLM fails."""
    fallback = deterministic_assessment(result)
    verified = [a for a in result.claim_analyses if a.verification is not None]
    if llm is None or not verified:
        return fallback

    nonce = make_nonce()
    lines = []
    for a in result.claim_analyses:
        v = a.verification
        if v is None:
            lines.append(f"{a.claim.claim_id}: {a.claim.normalized_claim}\n  status: NOT VERIFIED ({a.error or 'stage failed'})")
            continue
        conf = f"{v.confidence_score}" if v.confidence_score is not None else "n/a"
        lines.append(
            f"{a.claim.claim_id}: {a.claim.normalized_claim}\n  verdict: {VERDICT_LABELS[v.verdict]} "
            f"(confidence {conf}); {v.short_explanation}"
        )
    body = "\n".join(lines)
    prompt = (
        OVERALL_INSTRUCTIONS
        + f"\n\nArticle summary (neutral): {result.article_summary}\n\n"
        + "CLAIM RESULTS (system-generated data derived from untrusted content):\n"
        + wrap_untrusted("RESULTS", body, nonce)
        + "\n"
    )
    valid_ids = {a.claim.claim_id for a in result.claim_analyses}

    def check(o: OverallAssessmentLLM) -> None:
        text = " ".join([o.headline, o.summary, o.reader_guidance] + o.key_findings)
        unknown = {m for m in re.findall(r"\bC\d{1,3}\b", text) if m not in valid_ids}
        if unknown:
            raise SemanticValidationError(f"Mentions unknown claim ids {sorted(unknown)}; use only {sorted(valid_ids)}.")
        if re.search(r"\b\d{1,3}(\.\d+)?\s?%\s*(real|fake|true|false|authentic|fabricated)", text, re.I):
            raise SemanticValidationError("Do not give a real/fake percentage.")

    try:
        o = llm.generate_structured_output(prompt, OverallAssessmentLLM, validator=check)
    except PipelineError:
        return fallback
    return OverallAssessment(
        headline=o.headline,
        summary=o.summary,
        key_findings=o.key_findings,
        reader_guidance=o.reader_guidance,
        verdict_profile=describe_verdict_profile(result.verdict_counts()),
        generated_by="llm",
    )


                                                                               
                   
                                                                               
def verdict_distribution(result: AnalysisResult) -> pd.DataFrame:
    counts = result.verdict_counts()
    return pd.DataFrame(
        [{"Verdict": f"{VERDICT_SYMBOLS[v]} {VERDICT_LABELS[v]}", "Claims": counts[v]} for v in VERDICT_ORDER]
    )


def claim_summary_table(result: AnalysisResult) -> pd.DataFrame:
    rows = []
    for a in result.claim_analyses:
        v = a.verification
        rows.append(
            {
                "Claim": a.claim.claim_id,
                "Statement": a.claim.normalized_claim,
                "Type": a.claim.claim_type,
                "Verdict": f"{VERDICT_SYMBOLS[v.verdict]} {VERDICT_LABELS[v.verdict]}" if v else "NOT VERIFIED",
                "Confidence": (
                    f"{v.confidence_score} ({v.confidence_level})" if v and v.confidence_score is not None else "n/a"
                ),
                "Evidence items": len(a.evidence),
                "Independent groups": v.independent_source_count if v else 0,
            }
        )
    return pd.DataFrame(rows)


def plot_verdict_distribution(result: AnalysisResult):
    """Horizontal bar chart (labels + counts, colour is not the only signal). Returns the figure."""
    import matplotlib.pyplot as plt

    counts = result.verdict_counts()
    labels = [f"{VERDICT_SYMBOLS[v]} {VERDICT_LABELS[v]}" for v in VERDICT_ORDER]
    values = [counts[v] for v in VERDICT_ORDER]
    colors = [VERDICT_COLORS[v] for v in VERDICT_ORDER]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1])
    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9)
    ax.set_xlabel("Number of claims")
    ax.set_title("Verdict distribution (claim level)")
    ax.set_xlim(0, max(values + [1]) + 1)
    ax.xaxis.get_major_locator().set_params(integer=True)
    fig.tight_layout()
    return fig


                                                                               
                
                                                                               
def _e(text: Optional[str]) -> str:
    return html.escape(text or "", quote=True)


def _link(url: str, label: str) -> str:
    if is_http_url(url):
        return f'<a href="{_e(url)}" target="_blank" rel="noopener noreferrer">{_e(label)}</a>'
    return _e(label)


def _badge(v: Verdict) -> str:
    return (
        f'<span style="background:{VERDICT_COLORS[v]};color:#fff;padding:2px 9px;border-radius:10px;'
        f'font-weight:600;font-size:0.9em;white-space:nowrap;">{VERDICT_SYMBOLS[v]} {_e(VERDICT_LABELS[v])}</span>'
    )


def _evidence_html(items: List[EvidenceItem]) -> str:
    if not items:
        return "<p><em>None.</em></p>"
    out = []
    for e in items:
        date_txt = e.publication_date or "Publication date unavailable"
        content_note = "" if e.content_status == "full_text" else " &middot; <em>only the search snippet was inspected</em>"
        flag = " &middot; <strong>⚠ contains instruction-like text (ignored)</strong>" if e.injection_suspected else ""
        extra = []
        if e.confirms:
            extra.append(f"<li><em>Explicitly confirms:</em> {_e(e.confirms)}</li>")
        if e.contradicts:
            extra.append(f"<li><em>Explicitly contradicts:</em> {_e(e.contradicts)}</li>")
        if e.missing_context:
            extra.append(f"<li><em>Missing context:</em> {_e(e.missing_context)}</li>")
        for d in e.discrepancies:
            extra.append(f"<li><em>Discrepancy:</em> {_e(d)}</li>")
        out.append(
            f'<div style="border-left:3px solid #8888;padding:4px 10px;margin:6px 0;">'
            f"<div><strong>[{_e(e.source_id)}]</strong> {_link(e.url, e.source_title)} "
            f"<span style='opacity:.8'>({_e(e.publisher)})</span></div>"
            f"<div style='font-size:.88em;opacity:.85'>{_e(SOURCE_CATEGORY_LABELS[e.effective_category])} &middot; "
            f"{_e(date_txt)} &middot; {_e(e.directness)} evidence &middot; independence group {_e(e.independence_group)} "
            f"&middot; evidence id {_e(e.evidence_id)}{content_note}{flag}</div>"
            f"<blockquote style='margin:6px 0 4px 0;padding-left:8px;border-left:2px solid #8886;'>"
            f"<span style='font-size:.8em;opacity:.7'>Quoted from source:</span><br>“{_e(e.excerpt)}”</blockquote>"
            f"<div><span style='font-size:.8em;opacity:.7'>AI-generated explanation:</span> {_e(e.relevance_explanation)}</div>"
            + (f"<ul style='margin:4px 0'>{''.join(extra)}</ul>" if extra else "")
            + "</div>"
        )
    return "".join(out)


def _claim_html(a: ClaimAnalysis) -> str:
    c, v = a.claim, a.verification
    head = (
        f"<h4 style='margin-bottom:4px'>{_e(c.claim_id)} &nbsp; "
        f"{_badge(v.verdict) if v else '<span>NOT VERIFIED</span>'}</h4>"
    )
    framing = (
        f"<strong>Presented in the article as held or stated by:</strong> {_e(c.attribution)} "
        "<span style='font-size:.85em;opacity:.75'>(the verdict assesses the statement itself)</span><br>"
        if c.attribution else ""
    )
    body = [
        f"<p><strong>Original statement:</strong> “{_e(c.original_text)}”<br>"
        f"<strong>Normalized claim:</strong> {_e(c.normalized_claim)}<br>"
        f"{framing}"
        f"<strong>Context:</strong> {_e(c.context)}</p>"
    ]
    if v is None:
        body.append(f"<p><strong>Verification did not complete:</strong> {_e(a.error or 'a processing stage failed')}. "
                    "No verdict is shown because none was produced.</p>")
    else:
        if v.confidence_score is not None:
            conf = f"{v.confidence_score}/100 ({_e(v.confidence_level)} confidence in the assessment)"
        else:
            conf = "not assigned"
        body.append(
            f"<p><strong>Confidence:</strong> {conf}<br>"
            f"<span style='font-size:.8em;opacity:.7'>AI-generated explanation of confidence:</span> {_e(v.confidence_explanation)}<br>"
            f"<strong>Short explanation:</strong> {_e(v.short_explanation)}</p>"
        )
        by_id = {e.evidence_id: e for e in a.evidence}
        sup = [by_id[i] for i in v.supporting_evidence_ids if i in by_id]
        con = [by_id[i] for i in v.contradicting_evidence_ids if i in by_id]
        ctx = [by_id[i] for i in v.context_evidence_ids if i in by_id]
        cited = set(v.supporting_evidence_ids + v.contradicting_evidence_ids + v.context_evidence_ids)
        other = [e for e in a.evidence if e.evidence_id not in cited]
        body.append("<h5>Supporting evidence</h5>" + _evidence_html(sup))
        body.append("<h5>Contradicting evidence</h5>" + _evidence_html(con))
        if ctx or other:
            body.append("<h5>Contextual / other retrieved evidence</h5>" + _evidence_html(ctx + other))
        if v.missing_information:
            body.append("<h5>Missing information</h5><ul>" + "".join(f"<li>{_e(m)}</li>" for m in v.missing_information) + "</ul>")
        if v.timeline_notes:
            body.append(f"<p><strong>Timeline:</strong> {_e(v.timeline_notes)}</p>")
        body.append(
            f"<h5>Final reasoning</h5><p>{_e(v.final_reasoning)}</p>"
            f"<p><em>Why not another verdict:</em> {_e(v.why_not_other_verdicts)}</p>"
            f"<p style='font-size:.9em'>Independent evidence groups: {v.independent_source_count}.</p>"
        )
        for note in v.policy_notes:
            body.append(f"<p style='font-size:.9em'>⚙ <em>Integrity safeguard:</em> {_e(note)}</p>")
    if a.limitations:
        body.append("<details><summary>Research notes for this claim</summary><ul>"
                    + "".join(f"<li>{_e(x)}</li>" for x in a.limitations) + "</ul></details>")
    return f"<div style='border:1px solid #8884;border-radius:8px;padding:8px 14px;margin:12px 0'>{head}{''.join(body)}</div>"


def render_report_html(result: AnalysisResult) -> str:
    """Full verification report as one HTML string."""
    m = result.metadata
    counts = result.verdict_counts()
    n_factual = sum(1 for c in result.claims if c.is_factual)
    n_other = len(result.claims) - n_factual
    parts: List[str] = ["<div style='max-width:960px;line-height:1.45'>", "<h2>Evidence-First Verification Report</h2>"]

                 
    o = result.overall
    parts.append("<h3>A. Article overview</h3>")
    parts.append(
        f"<p><strong>Summary:</strong> {_e(result.article_summary)}</p>"
        f"<ul><li>Claims extracted: {len(result.claims)} (factual: {n_factual}; opinions / predictions / speculation: {n_other})</li>"
        f"<li>Analysis timestamp: {_e(m.analysis_timestamp)}</li>"
        f"<li>Overall assessment: <strong>{_e(o.headline if o else 'not available')}</strong></li></ul>"
    )
                     
    parts.append("<h3>B. Verdict distribution</h3><table style='border-collapse:collapse'>")
    for v in VERDICT_ORDER:
        parts.append(
            f"<tr><td style='padding:2px 12px 2px 0'>{_badge(v)}</td><td style='padding:2px 8px'><strong>{counts[v]}</strong></td></tr>"
        )
    parts.append("</table><p style='font-size:.9em;opacity:.8'>Claims are judged one by one; no overall real/fake percentage is computed.</p>")

               
    parts.append("<h3>C. Detailed claim-by-claim analysis</h3>")
    parts.extend(_claim_html(a) for a in result.claim_analyses)

                
    parts.append("<h3>D. Overall article assessment</h3>")
    if o:
        parts.append(f"<p>{_e(o.summary)}</p>")
        if o.key_findings:
            parts.append("<ul>" + "".join(f"<li>{_e(k)}</li>" for k in o.key_findings) + "</ul>")
        if o.reader_guidance:
            parts.append(f"<p><strong>Guidance:</strong> {_e(o.reader_guidance)}</p>")
        who = "AI-generated from the claim-level results above" if o.generated_by == "llm" else "system-generated description of the claim-level results"
        parts.append(f"<p style='font-size:.85em;opacity:.7'>({who}.)</p>")

                    
    parts.append("<h3>E. Limitations</h3>")
    lims = list(dict.fromkeys(result.limitations))
    parts.append("<ul>" + "".join(f"<li>{_e(x)}</li>" for x in lims) + "</ul>" if lims else "<p>No specific limitations were recorded beyond the general ones below.</p>")
    parts.append(
        "<p style='font-size:.9em;opacity:.85'>General: this system uses live web search with a small number of sources per claim "
        "(basic research depth). Source categories come from a domain registry and are not trust scores. Confidence reflects the "
        "strength of the evidence-based assessment, not the probability that a claim is true. AI-generated reasoning can contain "
        "mistakes; always open the cited sources.</p>"
    )

                 
    parts.append("<h3>F. Research metadata</h3><ul>")
    for label, val in [
        ("Search provider", m.search_provider),
        ("LLM provider / model", f"{m.llm_provider} / {m.llm_model}"),
        ("Analysis timestamp", m.analysis_timestamp),
        ("Claims analysed", m.claims_analyzed),
        ("Searches performed", m.searches_performed),
        ("Page extraction calls", m.extract_calls),
        ("LLM calls", m.llm_calls),
        ("Unique search results seen", m.unique_search_results_seen),
        ("Unique sources retrieved and inspected", m.unique_sources_retrieved),
        ("Usable evidence items", m.usable_evidence_items),
        ("Excerpts rejected (not found in source)", m.rejected_excerpts),
    ]:
        parts.append(f"<li>{_e(label)}: {_e(str(val))}</li>")
    parts.append("</ul>")

                
    used = {sid for a in result.claim_analyses for sid in a.source_ids}
    refs = [s for s in result.sources if s.source_id in used]
    if refs:
        parts.append("<h3>References</h3><ul>")
        for s in refs:
            date_txt = s.publication_date or "Publication date unavailable"
            note = "" if s.content_status == "full_text" else " - snippet only (full page not inspected)"
            parts.append(
                f"<li><strong>[{_e(s.source_id)}]</strong> {_link(s.url, s.title)} - {_e(s.publisher)} "
                f"({_e(SOURCE_CATEGORY_LABELS[s.source_category])}; {_e(date_txt)}; retrieved {_e(s.retrieval_date)}){_e(note)}</li>"
            )
        parts.append("</ul>")
    parts.append("</div>")
    return "".join(parts)


def render_error_html(result: AnalysisResult) -> str:
    items = "".join(f"<li>{_e(x)}</li>" for x in result.errors)
    return (
        "<div style='border:2px solid #c62828;border-radius:8px;padding:10px 16px;max-width:900px'>"
        f"<h3>Analysis could not be completed</h3><p>Stage: <strong>{_e(result.failed_stage or 'unknown')}</strong></p>"
        f"<ul>{items}</ul><p>No verdicts were invented. Fix the problem above and run the cell again.</p></div>"
    )


                                                                               
                                           
                                                                               
def render_report_markdown(result: AnalysisResult) -> str:
    m = result.metadata
    lines = ["# Evidence-First Verification Report", ""]
    if result.status == "failed":
        lines += [f"**Analysis failed at stage:** {result.failed_stage}", ""] + [f"- {x}" for x in result.errors]
        return "\n".join(lines)
    counts = result.verdict_counts()
    n_factual = sum(1 for c in result.claims if c.is_factual)
    lines += [
        "## A. Article overview", "", f"**Summary:** {result.article_summary}", "",
        f"- Claims extracted: {len(result.claims)} (factual: {n_factual}; other: {len(result.claims) - n_factual})",
        f"- Timestamp: {m.analysis_timestamp}",
        f"- Overall assessment: {result.overall.headline if result.overall else 'n/a'}", "",
        "## B. Verdict distribution", "", "| Verdict | Claims |", "|---|---|",
    ]
    lines += [f"| {VERDICT_SYMBOLS[v]} {VERDICT_LABELS[v]} | {counts[v]} |" for v in VERDICT_ORDER]
    lines += ["", "## C. Claim-by-claim analysis", ""]
    for a in result.claim_analyses:
        v = a.verification
        lines += [f"### {a.claim.claim_id} - {VERDICT_LABELS[v.verdict] if v else 'NOT VERIFIED'}", "",
                  f"- **Original:** \"{a.claim.original_text}\"", f"- **Normalized:** {a.claim.normalized_claim}"]
        if a.claim.attribution:
            lines.append(f"- **Presented in the article as held or stated by:** {a.claim.attribution} "
                         "(the verdict assesses the statement itself)")
        if v:
            conf = f"{v.confidence_score}/100 ({v.confidence_level})" if v.confidence_score is not None else "not assigned"
            lines += [f"- **Confidence:** {conf} - {v.confidence_explanation}", f"- **Explanation:** {v.short_explanation}"]
            by_id = {e.evidence_id: e for e in a.evidence}
            for title, ids in (("Supporting", v.supporting_evidence_ids), ("Contradicting", v.contradicting_evidence_ids),
                               ("Context", v.context_evidence_ids)):
                for i in ids:
                    e = by_id.get(i)
                    if e:
                        lines.append(f"- **{title} [{e.source_id}]** [{e.source_title}]({e.url}) ({e.publisher}; "
                                     f"{e.publication_date or 'Publication date unavailable'}): quoted from source: \"{e.excerpt}\"")
            lines += [f"- **Missing information:** {'; '.join(v.missing_information) or 'none noted'}",
                      f"- **Final reasoning:** {v.final_reasoning}"]
        else:
            lines.append(f"- **Not verified:** {a.error}")
        lines.append("")
    if result.overall:
        lines += ["## D. Overall article assessment", "", result.overall.summary, ""]
        lines += [f"- {k}" for k in result.overall.key_findings]
    lines += ["", "## E. Limitations", ""] + [f"- {x}" for x in dict.fromkeys(result.limitations)]
    lines += ["", "## F. Research metadata", "",
              f"- Search provider: {m.search_provider}", f"- LLM: {m.llm_provider} / {m.llm_model}",
              f"- Claims analysed: {m.claims_analyzed}", f"- Searches performed: {m.searches_performed}",
              f"- Unique sources retrieved: {m.unique_sources_retrieved}", f"- Usable evidence items: {m.usable_evidence_items}"]
    used = {sid for a in result.claim_analyses for sid in a.source_ids}
    lines += ["", "## References", ""]
    lines += [f"- [{s.source_id}] [{s.title}]({s.url}) - {s.publisher}" for s in result.sources if s.source_id in used]
    return "\n".join(lines)


                                                                               
                          
                                                                               
def display_report(result: AnalysisResult, show_chart: bool = True, show_tables: bool = True) -> None:
    """Render the report inside a Jupyter notebook (falls back to plain text elsewhere)."""
    try:
        from IPython.display import HTML, display
    except ImportError:                    
        print(render_report_markdown(result))
        return
    if result.status == "failed":
        display(HTML(render_error_html(result)))
        return
    display(HTML(render_report_html(result)))
    if show_tables and result.claim_analyses:
        display(HTML("<h3>Summary tables</h3>"))
        display(claim_summary_table(result))
    if show_chart and result.claim_analyses:
        import matplotlib.pyplot as plt

        fig = plot_verdict_distribution(result)
        display(fig)
        plt.close(fig)


def save_report(result: AnalysisResult, path: str) -> str:
    """Write the report to ``.html``, ``.md`` or ``.json`` (JSON excludes full source text)."""
    p = str(path).lower()
    if p.endswith(".html"):
        content = "<html><head><meta charset='utf-8'><title>Verification report</title></head><body>" + render_report_html(result) + "</body></html>"
    elif p.endswith(".md"):
        content = render_report_markdown(result)
    elif p.endswith(".json"):
        slim = result.model_copy(deep=True)
        for s in slim.sources:
            s.content = ""
        content = slim.model_dump_json(indent=2)
    else:
        raise ValueError("path must end with .html, .md or .json")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return str(path)
