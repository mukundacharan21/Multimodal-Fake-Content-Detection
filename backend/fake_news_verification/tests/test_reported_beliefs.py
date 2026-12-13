"""Reported beliefs, myths and rumours; re-check of inconsistent verdicts; science source registry.

Regression tests for an article where:
* "Some people believe that summer occurs because Earth moves closer to the Sun" and
  "Another popular claim suggests that the Great Wall of China can be seen from the Moon" were marked
  OPINION / PREDICTION instead of being checked, and
* "The Moon is Earth's only natural satellite" came back UNVERIFIABLE although reliable sources state it.
"""

from src.claim_extraction import EXTRACTION_INSTRUCTIONS, build_extraction_prompt
from src.evidence_extraction import build_classification_prompt
from src.query_generation import build_query_prompt
from src.report_generation import render_report_html, render_report_markdown
from src.schemas import AnalysisResult, ClaimAnalysis, ClaimVerification, SourceRecord, Verdict, VerificationLLMOutput
from src.source_assessment import classify_domain
from src.verification import build_verification_prompt, soft_consistency_issue, verify_claim

from conftest import FakeLLM, make_claim, make_evidence, verdict_json

BELIEF = make_claim(
    "C5",
    "Some people believe that summer occurs because Earth moves closer to the Sun.",
    normalized_claim="Summer occurs because Earth moves closer to the Sun.",
    category="scientific_finding",
    attribution="some people (popular belief)",
    qualifiers=["Some people believe"],
)
MOON = make_claim("C1", "The Moon is Earth's only natural satellite.", category="scientific_finding")

NASA_SUP = make_evidence("E1", cid="C1", domain="science.nasa.gov", url="https://science.nasa.gov/moon",
                         excerpt="The Moon is Earth's only natural satellite.")
NASA_CON = make_evidence("E2", cid="C5", sid="S2", rel="contradicts", domain="science.nasa.gov",
                         url="https://science.nasa.gov/seasons", group="G2",
                         excerpt="Earth's seasons are caused by the tilt of its axis, not by its distance from the Sun.")
BLOG_SUP = make_evidence("E3", cid="C1", sid="S3", category="unclassified", domain="blog.example",
                         url="https://blog.example/moon", group="G3")
CTX = make_evidence("E4", cid="C1", sid="S4", rel="provides_context", category="journalism", domain="reuters.com",
                    url="https://reuters.com/minimoon", group="G4", excerpt="A small asteroid will orbit for two months.")


                                                                               
def test_extraction_prompt_checks_reported_beliefs_instead_of_calling_them_opinions(settings):
    text = EXTRACTION_INSTRUCTIONS
    assert "classify subjective or belief-framed" not in text                                                     
    assert "ATTRIBUTED STATEMENTS, REPORTED BELIEFS AND RUMOURS" in text
    assert "Classify such a statement by the PROPOSITION that is reported" in text
    assert text.count("\nRULES\n") == 1                                                             
    prompt = build_extraction_prompt("Some people believe the Moon is made of cheese.", settings)
    assert "{max_factual}" not in prompt and "at most 10 factual claims" in prompt


                                                                               
def test_query_prompt_targets_the_reported_proposition_and_science_institutions(settings):
    prompt = build_query_prompt([BELIEF], settings)
    assert "REPORTED BELIEFS, MYTHS AND RUMOURS" in prompt and "SCIENTIFIC AND GENERAL-KNOWLEDGE FACTS" in prompt
    assert "attribution: some people (popular belief)" in prompt
    assert "{n}" not in prompt


                                                                               
def test_classification_prompt_does_not_count_belief_existence_as_support(settings):
    rec = SourceRecord(source_id="S1", url="https://science.nasa.gov/seasons", title="Seasons", publisher="NASA",
                       domain="science.nasa.gov", retrieval_date="2026-12-07 00:00:00 UTC", source_category="primary",
                       content="Earth's seasons are caused by the tilt of its axis.", content_status="full_text")
    prompt = build_classification_prompt(BELIEF, [rec], settings)
    assert "only confirms that people hold the belief" in prompt and '"provides_context", not "supports"' in prompt
    assert "attribution: some people (popular belief)" in prompt


                                                                               
def test_verification_prompt_judges_the_reported_proposition():
    prompt = build_verification_prompt(BELIEF, [NASA_CON], [])
    assert "judge the reported PROPOSITION" in prompt
    assert "A popular misconception is still wrong" in prompt
    assert "attribution: some people (popular belief)" in prompt
    assert "Do not assign CONTRADICTED merely because the embedded" not in prompt                     


def test_popular_misconception_can_be_contradicted(settings):
    llm = FakeLLM({VerificationLLMOutput: verdict_json(
        claim_id="C5", verdict="CONTRADICTED", con=["E2"], score=92,
        short="The article reports this as a popular belief; [E2] shows seasons come from axial tilt.")})
    v = verify_claim(BELIEF, [NASA_CON], [], llm, settings)
    assert v.verdict == Verdict.CONTRADICTED and v.generated_by == "llm" and llm.count("VerificationLLMOutput") == 1


def test_unverifiable_despite_direct_reliable_support_is_rechecked_once(settings):
    llm = FakeLLM({VerificationLLMOutput: [
        verdict_json(verdict="UNVERIFIABLE", score=90, short="Cannot establish 'only'."),
        verdict_json(verdict="SUPPORTED", sup=["E1"], score=92, short="NASA [E1] states it directly.")]})
    v = verify_claim(MOON, [NASA_SUP], [], llm, settings)
    assert v.verdict == Verdict.SUPPORTED and not v.policy_notes
    assert llm.count("VerificationLLMOutput") == 2
    assert "Re-check the verdict" in llm.calls[1]["prompt"] and "E1" in llm.calls[1]["prompt"]


def test_model_may_keep_its_verdict_after_one_recheck_and_this_is_noted(settings):
    llm = FakeLLM({VerificationLLMOutput: verdict_json(
        verdict="UNVERIFIABLE", score=60, short="Exclusivity is not established.",
        missing=["No source addresses whether any other natural satellite exists."])})
    v = verify_claim(MOON, [NASA_SUP], [], llm, settings)
    assert v.verdict == Verdict.UNVERIFIABLE and v.generated_by == "llm"
    assert llm.count("VerificationLLMOutput") == 2                                              
    assert any("re-check" in n for n in v.policy_notes)


def test_opinion_verdict_for_factual_claim_with_reliable_evidence_is_rechecked(settings):
    llm = FakeLLM({VerificationLLMOutput: [
        verdict_json(claim_id="C5", verdict="OPINION_PREDICTION", score=70, short="It is a belief."),
        verdict_json(claim_id="C5", verdict="CONTRADICTED", con=["E2"], score=90, short="Refuted by [E2].")]})
    v = verify_claim(BELIEF, [NASA_CON], [], llm, settings)
    assert v.verdict == Verdict.CONTRADICTED and llm.count("VerificationLLMOutput") == 2


def test_no_recheck_when_support_is_weak_or_only_contextual(settings):
    out = VerificationLLMOutput.model_validate(verdict_json(verdict="UNVERIFIABLE", ctx=["E4"], score=70))
    assert soft_consistency_issue(out, MOON, [BLOG_SUP, CTX]) is None
    indirect = make_evidence("E5", cid="C1", sid="S5", directness="indirect", group="G5")
    assert soft_consistency_issue(out, MOON, [indirect]) is None
    llm = FakeLLM({VerificationLLMOutput: verdict_json(verdict="UNVERIFIABLE", ctx=["E4"], score=70, short="Context only.")})
    v = verify_claim(MOON, [BLOG_SUP, CTX], [], llm, settings)
    assert v.verdict == Verdict.UNVERIFIABLE and llm.count("VerificationLLMOutput") == 1 and not v.policy_notes


MINIMOON = make_evidence("E6", cid="C1", sid="S6", rel="contradicts", category="journalism", domain="reuters.com",
                         url="https://reuters.com/x", group="G6",
                         excerpt="Earth will briefly have a second moon, a temporary mini-moon.")


def test_unverifiable_with_conflicting_reliable_sources_is_rechecked(settings):
    out = VerificationLLMOutput.model_validate(verdict_json(verdict="UNVERIFIABLE", score=90))
    msg = soft_consistency_issue(out, MOON, [NASA_SUP, MINIMOON])
    assert msg and "E1" in msg and "E6" in msg and "DISPUTED" in msg and "different category" in msg
    llm = FakeLLM({VerificationLLMOutput: [
        verdict_json(verdict="UNVERIFIABLE", score=90, short="Sources conflict about 'only'."),
        verdict_json(verdict="SUPPORTED", sup=["E1"], con=["E6"], score=88,
                     short="NASA [E1] states it; [E6] concerns a temporary mini-moon.")]})
    v = verify_claim(MOON, [NASA_SUP, MINIMOON], [], llm, settings)
    assert v.verdict == Verdict.SUPPORTED and llm.count("VerificationLLMOutput") == 2


def test_no_recheck_when_only_reliable_contradiction_exists():
    out = VerificationLLMOutput.model_validate(verdict_json(verdict="UNVERIFIABLE", score=60))
    assert soft_consistency_issue(out, MOON, [MINIMOON]) is None                                               


def test_prompts_explain_exclusive_wording(settings):
    assert "EXCLUSIVE AND SUPERLATIVE CLAIMS" in build_verification_prompt(MOON, [NASA_SUP], [])
    assert "EXCLUSIVE AND SUPERLATIVE CLAIMS" in build_query_prompt([MOON], settings)
    rec = SourceRecord(source_id="S1", url="https://science.nasa.gov/moon", title="Moon", publisher="NASA",
                       domain="science.nasa.gov", retrieval_date="2026-12-07 00:00:00 UTC", source_category="primary",
                       content="The Moon is Earth's only natural satellite.", content_status="full_text")
    assert "same exclusive terms" in build_classification_prompt(MOON, [rec], settings)


                                                                               
def test_science_and_reference_sites_are_classified():
    assert classify_domain("https://www.britannica.com/place/Moon")[0] == "institutional"
    assert classify_domain("https://www.space.com/55-earths-moon-formation-composition-and-orbit.html")[0] == "journalism"
    assert classify_domain("https://www.nationalgeographic.com/science/article/moon")[0] == "journalism"
    assert classify_domain("https://www.rmg.co.uk/stories/topics/what-causes-seasons")[0] == "institutional"
    assert classify_domain("https://myspace.com/x")[0] == "unclassified"                                          


                                                                               
def _result_with(claim, ev, verdict=Verdict.CONTRADICTED):
    ver = ClaimVerification(claim_id=claim.claim_id, verdict=verdict, confidence_score=90, confidence_level="High",
                            confidence_explanation="Direct.", short_explanation="Refuted [E2].",
                            contradicting_evidence_ids=[ev.evidence_id], final_reasoning="Because [E2].",
                            why_not_other_verdicts="n/a", independent_source_count=1)
    src = SourceRecord(source_id=ev.source_id, url=ev.url, title="Seasons", publisher="NASA", domain=ev.domain,
                       retrieval_date="2026-12-07 00:00:00 UTC", source_category="primary")
    return AnalysisResult(status="completed", article_summary="Summary.", claims=[claim], sources=[src],
                          claim_analyses=[ClaimAnalysis(claim=claim, status="verified", source_ids=[ev.source_id],
                                                        evidence=[ev], verification=ver)])


def test_report_shows_how_the_article_framed_the_claim():
    r = _result_with(BELIEF, NASA_CON)
    assert "Presented in the article as held or stated by:</strong> some people (popular belief)" in render_report_html(r)
    assert "some people (popular belief)" in render_report_markdown(r)
    plain = _result_with(MOON.model_copy(update={"claim_id": "C5"}), NASA_CON)
    assert "Presented in the article as" not in render_report_html(plain)
