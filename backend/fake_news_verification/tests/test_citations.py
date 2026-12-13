"""Citation integrity: nothing displayed may refer to a source that was not actually retrieved."""

import pytest

from src.config import CitationValidationError
from src.report_generation import render_report_html, render_report_markdown
from src.schemas import (
    AnalysisResult,
    ClaimAnalysis,
    ClaimVerification,
    OverallAssessment,
    SourceRecord,
    Verdict,
    VerificationLLMOutput,
)
from src.verification import repair_output, validate_citations, verify_claim

from conftest import FakeLLM, make_claim, make_evidence, verdict_json

SUP = make_evidence("E1")
CON = make_evidence("E2", sid="S2", rel="contradicts", category="journalism", domain="reuters.com",
                    excerpt="The launch was postponed.", group="G2")


def out(**kw) -> VerificationLLMOutput:
    return VerificationLLMOutput.model_validate(verdict_json(**kw))


E, S, U = {"E1", "E2"}, {"S1", "S2"}, {"pib.gov.in/s1", "reuters.com/s2"}


def test_valid_citations_pass():
    validate_citations(out(sup=["E1"], con=["E2"], short="See [E1] and [S2]."), E, S, U)


def test_unknown_evidence_id_in_list_is_rejected():
    with pytest.raises(CitationValidationError, match="E9"):
        validate_citations(out(sup=["E9"]), E, S, U)


def test_unknown_ids_in_prose_are_rejected():
    with pytest.raises(CitationValidationError, match="S7"):
        validate_citations(out(sup=["E1"], short="Also confirmed by [S7]."), E, S, U)
    with pytest.raises(CitationValidationError, match="E5"):
        validate_citations(out(sup=["E1"], final_reasoning="Per E5 the claim holds."), E, S, U)


def test_invented_urls_are_rejected_but_retrieved_urls_are_not_needed():
    with pytest.raises(CitationValidationError, match="URL"):
        validate_citations(out(sup=["E1"], short="See https://fake-ministry.example/report"), E, S, U)
    validate_citations(out(sup=["E1"], short="See https://www.pib.gov.in/s1"), E, S, U)                                


def test_model_citing_invalid_id_is_corrected_by_retry(settings):
    llm = FakeLLM({VerificationLLMOutput: [verdict_json(sup=["E1", "E99"]), verdict_json(sup=["E1"])]})
    v = verify_claim(make_claim(), [SUP], [], llm, settings)
    assert v.supporting_evidence_ids == ["E1"] and "Invalid citations" in llm.calls[1]["prompt"]


def test_persistently_invalid_citations_are_removed_and_flagged(settings):
    llm = FakeLLM({VerificationLLMOutput: verdict_json(sup=["E1", "E99"], short="Backed by [E1] and [S42].")})
    v = verify_claim(make_claim(), [SUP], [], llm, settings)
    assert v.verdict == Verdict.SUPPORTED and v.supporting_evidence_ids == ["E1"]
    assert "S42" not in v.short_explanation and "[citation removed]" in v.short_explanation
    assert v.policy_notes and "failed validation" in v.policy_notes[0]


def test_if_repair_leaves_verdict_unjustified_it_is_downgraded(settings):
    llm = FakeLLM({VerificationLLMOutput: verdict_json(verdict="CONTRADICTED", con=["E404"], score=90)})
    v = verify_claim(make_claim(), [SUP], [], llm, settings)
    assert v.verdict == Verdict.UNVERIFIABLE and v.generated_by == "system" and v.supporting_evidence_ids == []
    assert any("withdrawn" in n for n in v.policy_notes)


def test_verification_cannot_create_source_records(settings):
    """Extra fields (e.g. a made-up 'sources' list with URLs) are ignored: output carries ids only."""
    d = verdict_json(sup=["E1"])
    d["new_sources"] = [{"url": "https://made-up.example", "title": "Fake"}]
    v = verify_claim(make_claim(), [SUP], [], FakeLLM({VerificationLLMOutput: d}), settings)
    assert "made-up.example" not in v.model_dump_json()


                                                                              
def build_result(excerpt="Clean excerpt from the source.", url="https://pib.gov.in/s1", title="PIB release") -> AnalysisResult:
    claim = make_claim()
    ev = make_evidence("E1", excerpt=excerpt, url=url, source_title=title)
    ver = ClaimVerification(claim_id="C1", verdict=Verdict.SUPPORTED, confidence_score=85, confidence_level="High",
                            confidence_explanation="Direct primary evidence.", short_explanation="Confirmed [E1].",
                            supporting_evidence_ids=["E1"], final_reasoning="Because [E1].", why_not_other_verdicts="n/a",
                            independent_source_count=1)
    src = SourceRecord(source_id="S1", url=url, title=title, publisher="PIB", domain="pib.gov.in",
                       retrieval_date="2026-11-16 00:00:00 UTC", source_category="primary")
    return AnalysisResult(status="completed", article_summary="Summary.", claims=[claim], sources=[src],
                          claim_analyses=[ClaimAnalysis(claim=claim, status="verified", source_ids=["S1"], evidence=[ev], verification=ver)],
                          overall=OverallAssessment(headline="Supported", summary="All good.", generated_by="llm"))


def test_report_links_only_to_retrieved_urls():
    html = render_report_html(build_result())
    assert 'href="https://pib.gov.in/s1"' in html and "[S1]" in html
    assert "Publication date unavailable" in html


def test_report_escapes_untrusted_web_content():
    evil = "<script>alert('x')</script> & <img src=x onerror=alert(1)>"
    html = render_report_html(build_result(excerpt=evil, title="<b>Bold</b> title"))
    assert "<script>" not in html and "&lt;script&gt;" in html and "<img" not in html and "<b>Bold</b>" not in html


def test_non_http_urls_are_never_rendered_as_links():
    html = render_report_html(build_result(url="javascript:alert(1)"))
    assert 'href="javascript' not in html


def test_markdown_report_uses_stored_sources_only():
    md = render_report_markdown(build_result())
    assert "https://pib.gov.in/s1" in md and "Publication date unavailable" in md
