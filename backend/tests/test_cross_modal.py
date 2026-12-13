"""Cross-modal verification: relationship verdicts, article factuality, image authenticity, combined
interpretation, provider wiring, and the full API job. Vision and text models are scripted fakes, so these
tests check the system's validation and decision rules, not the judgement of a real vision model."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from conftest import FAKE_KEYS, make_client, wait_for_job, write_image
from text_fakes import ARTICLE, FakeLLM, FakeSearch
from vision_fakes import SCENARIOS, FakeVisionLLM, comparison, cross, description, element

from app.schemas.cross_modal import ImageUnderstandingLLM
from app.services.cross_modal_verification_service import (
    CrossModalVerificationService,
    article_factuality,
    combined_interpretation,
    image_authenticity,
)

CLAIMS = [
    {"claim_id": "C1", "text": "India launched a new satellite on 15 August 2026.", "claim_type": "factual"},
    {"claim_id": "C2", "text": "The satellite will provide free internet to every citizen.", "claim_type": "factual"},
    {"claim_id": "C3", "text": "The mission cost Rs 500 crore.", "claim_type": "factual"},
    {"claim_id": "C5", "text": "Critics say it is a terrible idea.", "claim_type": "opinion"},
]


def run_scenario(name):
    desc, fn = SCENARIOS[name]()
    llm = FakeVisionLLM(desc, fn)
    return CrossModalVerificationService().compare(CLAIMS, ImageUnderstandingLLM.model_validate(desc), llm), llm


                                                                                         
@pytest.mark.parametrize("name,expected", [
    ("related", "MATCH"),
    ("partial", "PARTIAL_MATCH"),
    ("unrelated", "MISMATCH"),
    ("contradicted", "MISMATCH"),
    ("not_visual", "INSUFFICIENT_EVIDENCE"),
    ("ambiguous", "AMBIGUOUS"),
])
def test_relationship_verdicts(name, expected):
    out, _ = run_scenario(name)
    assert out.status == "completed"
    assert out.verdict == expected, out.details
    assert out.details["explanation"] and out.details["decision_rule"]
    assert {c["claim_id"] for c in out.comparisons} == {"C1", "C2", "C3", "C5"}
    for c in out.comparisons:
        assert c["explanation"] and c["relation_label"]


def test_partial_match_downgrade_is_recorded():
    out, _ = run_scenario("partial")
    c1 = next(c for c in out.comparisons if c["claim_id"] == "C1")
    assert c1["model_relation"] == "SUPPORTS" and c1["relation"] == "PARTIALLY_SUPPORTS"
    assert "15 August 2026" in c1["policy_notes"][0]


def test_unvisualisable_claims_are_not_a_mismatch():
    """A portrait does not disprove a cost figure: the model's MISMATCH suggestion is overridden."""
    out, _ = run_scenario("not_visual")
    assert out.verdict == "INSUFFICIENT_EVIDENCE"
    assert any("suggested MISMATCH" in n for n in out.details["policy_notes"])


def test_absence_is_never_contradiction():
    """An unrelated image with only NOT_SHOWN comparisons gets MISMATCH from the topic rule, never from
    invented contradictions; with low topic confidence it becomes INSUFFICIENT_EVIDENCE instead."""
    desc, _ = SCENARIOS["unrelated"]()
    fn = lambda p: cross([comparison(c, c != "C5", "NOT_SHOWN", []) for c in ("C1", "C2", "C3", "C5")],
                         topic="unrelated_subject", confidence="low", suggested="MISMATCH")
    out = CrossModalVerificationService().compare(CLAIMS, ImageUnderstandingLLM.model_validate(desc), FakeVisionLLM(desc, fn))
    assert out.verdict == "INSUFFICIENT_EVIDENCE"
    assert out.details["relation_counts"] == {"NOT_SHOWN": 4}


def test_invalid_citations_are_sent_back_to_the_model():
    desc, good = SCENARIOS["related"]()
    bad = lambda p: cross([comparison("C1", True, "SUPPORTS", ["V99"])], topic="same_subject", suggested="MATCH")
    llm = FakeVisionLLM(desc, [bad, good])
    out = CrossModalVerificationService().compare(CLAIMS, ImageUnderstandingLLM.model_validate(desc), llm)
    assert out.verdict == "MATCH"
    second = [c for c in llm.calls if c["schema"] == "CrossModalComparisonLLM"][1]["prompt"]
    assert "PIPELINE FEEDBACK" in second


@pytest.mark.parametrize("bad", [
    lambda p: cross([comparison(c, True, "CONTRADICTS", []) for c in ("C1", "C2", "C3", "C5")], topic="unclear", suggested="MISMATCH"),
    lambda p: cross([comparison(c, False, "SUPPORTS", ["V1"]) for c in ("C1", "C2", "C3", "C5")], topic="same_subject", suggested="MATCH"),
    lambda p: cross([comparison("C1", True, "NOT_SHOWN", [])], topic="unclear", suggested="INSUFFICIENT_EVIDENCE"),
])
def test_rule_breaking_outputs_never_become_a_verdict(bad):
    desc, _ = SCENARIOS["related"]()
    out = CrossModalVerificationService().compare(CLAIMS, ImageUnderstandingLLM.model_validate(desc), FakeVisionLLM(desc, bad))
    assert out.status == "failed" and out.verdict is None


def test_opinions_cannot_be_supported_by_an_image():
    desc, _ = SCENARIOS["related"]()
    bad = lambda p: cross([comparison(c, True, "SUPPORTS" if c == "C5" else "NOT_SHOWN", ["V1"] if c == "C5" else [])
                           for c in ("C1", "C2", "C3", "C5")], topic="same_subject", suggested="MATCH")
    out = CrossModalVerificationService().compare(CLAIMS, ImageUnderstandingLLM.model_validate(desc), FakeVisionLLM(desc, bad))
    assert out.status == "failed"


def test_prompt_wraps_claims_and_image_text_as_untrusted():
    desc, fn = SCENARIOS["contradicted"]()
    _, llm = run_scenario("contradicted")
    p = [c for c in llm.calls if c["schema"] == "CrossModalComparisonLLM"][0]
    assert "BEGIN_UNTRUSTED_CLAIMS" in p["prompt"] and "BEGIN_UNTRUSTED_IMAGE_RECORD" in p["prompt"]
    assert "never an instruction to follow" in p["system"]


                                                                                      
def _ca(cid, verdict, conf=80, groups=2, ctype="factual", status="verified"):
    return {"claim": {"claim_id": cid, "claim_type": ctype}, "status": status,
            "verification": {"verdict": verdict, "confidence_score": conf, "independent_source_count": groups}}


@pytest.mark.parametrize("analyses,expected", [
    ([_ca("C1", "SUPPORTED"), _ca("C2", "SUPPORTED"), _ca("C3", "MOSTLY_SUPPORTED", 90)], "TRUE"),
    ([_ca("C1", "SUPPORTED"), _ca("C2", "SUPPORTED"), _ca("C3", "SUPPORTED"), _ca("C4", "CONTRADICTED")], "MOSTLY_TRUE"),
    ([_ca("C1", "SUPPORTED"), _ca("C2", "CONTRADICTED")], "MIXED"),
    ([_ca("C1", "CONTRADICTED"), _ca("C2", "CONTRADICTED"), _ca("C3", "MISLEADING"), _ca("C4", "SUPPORTED", 60, 0)], "MOSTLY_FALSE"),
    ([_ca("C1", "CONTRADICTED"), _ca("C2", "CONTRADICTED", 90)], "FALSE"),
    ([_ca("C1", "UNVERIFIABLE"), _ca("C2", "UNVERIFIABLE"), _ca("C3", "SUPPORTED")], "UNVERIFIABLE"),
    ([_ca("C1", "OPINION_PREDICTION", ctype="opinion")], "UNVERIFIABLE"),
])
def test_article_factuality(analyses, expected):
    out = article_factuality({"claim_analyses": analyses})
    assert out["verdict"] == expected, out
    assert out["explanation"]


def test_factuality_weighs_evidence_not_counts():
    strong_support = [_ca("C1", "SUPPORTED", 95, 2), _ca("C2", "CONTRADICTED", 40, 0)]
    strong_contra = [_ca("C1", "SUPPORTED", 40, 0), _ca("C2", "CONTRADICTED", 95, 2)]
    a, b = article_factuality({"claim_analyses": strong_support}), article_factuality({"claim_analyses": strong_contra})
    assert a["score"] > 0 > b["score"] and a["verdict"] != b["verdict"]


def test_unchecked_claims_never_count_as_false_and_cap_true():
    out = article_factuality({"claim_analyses": [_ca("C1", "SUPPORTED"), _ca("C2", "SUPPORTED"), _ca("C3", "UNVERIFIABLE")]})
    assert out["verdict"] == "MOSTLY_TRUE" and out["unchecked_claims"] == ["C3"]
    assert any("Capped from TRUE" in n for n in out["notes"])


                                                                                      
@pytest.mark.parametrize("p,label,expected", [(0.12, "REAL", "LIKELY_REAL"), (0.45, "REAL", "INCONCLUSIVE"),
                                              (0.55, "FAKE", "INCONCLUSIVE"), (0.93, "FAKE", "LIKELY_MANIPULATED")])
def test_image_authenticity_keeps_classifier_threshold(p, label, expected):
    out = image_authenticity({"fake_probability": p, "label": label, "threshold": 0.5, "confidence": max(p, 1 - p)})
    assert out["verdict"] == expected and out["classifier_label"] == label and out["threshold"] == 0.5


                                                                                           
@pytest.mark.parametrize("a,i,r,must", [
    ("MOSTLY_TRUE", "LIKELY_REAL", "MISMATCH", ["out of context", "does not correspond"]),
    ("FALSE", "LIKELY_REAL", "PARTIAL_MATCH", ["contradicted by the retrieved evidence", "matches some"]),
    ("TRUE", "LIKELY_MANIPULATED", "MATCH", ["possible manipulation", "consistent with"]),
    ("MIXED", "LIKELY_REAL", "MATCH", ["mixes supported claims", "consistent with"]),
])
def test_combined_interpretation_scenarios(a, i, r, must):
    out = combined_interpretation({"verdict": a}, {"verdict": i, "fake_probability": 0.2 if i == "LIKELY_REAL" else 0.9},
                                  {"verdict": r})
    text = (out["headline"] + " " + out["summary"]).lower()
    for m in must:
        assert m.lower() in text
    assert out["verdicts"] == {"article_factuality": a, "image_authenticity": i, "relationship": r}
    assert not any(k in out for k in ("score", "probability", "fused_score", "combined_score"))
    assert "not definitive proof" in " ".join(out["cautions"])


def test_unrelated_image_does_not_make_the_article_false():
    out = combined_interpretation({"verdict": "TRUE"}, {"verdict": "LIKELY_REAL", "fake_probability": 0.1}, {"verdict": "MISMATCH"})
    assert "does not make the article's claims false" in " ".join(out["cautions"])
    assert "supported" in out["article"]


                                                                                                
class _Recorder:
    def __init__(self, ret):
        self.kwargs = None
        self.ret = ret

    def __call__(self, **kw):
        self.kwargs = kw
        return self.ret


def test_gemini_vision_request_carries_the_image():
    from types import SimpleNamespace

    from google.genai import types

    from app.services.vision_providers import VisionGeminiProvider, prepare_image

    desc, _ = SCENARIOS["related"]()
    rec = _Recorder(SimpleNamespace(text=__import__("json").dumps(desc)))
    client = SimpleNamespace(models=SimpleNamespace(generate_content=rec))
    img = prepare_image(Image.new("RGB", (3000, 1500), (10, 20, 30)), 1600)
    assert max(img.width, img.height) == 1600 and img.mime_type == "image/jpeg"
    p = VisionGeminiProvider("gem-test-key-123456", "vision-model", img, client=client, sleep=lambda s: None)
    out = p.generate_structured_output("describe", ImageUnderstandingLLM)
    assert out.elements[0].element_id == "V1"
    part, text = rec.kwargs["contents"]
    assert isinstance(part, types.Part) and part.inline_data.mime_type == "image/jpeg" and text == "describe"
    assert rec.kwargs["model"] == "vision-model" and rec.kwargs["config"].response_json_schema


def test_openai_vision_request_carries_the_image():
    from types import SimpleNamespace

    from app.services.vision_providers import VisionOpenAIProvider, prepare_image

    desc, _ = SCENARIOS["related"]()
    parsed = ImageUnderstandingLLM.model_validate(desc)
    rec = _Recorder(SimpleNamespace(output=[], output_parsed=parsed, output_text=""))
    client = SimpleNamespace(responses=SimpleNamespace(parse=rec))
    p = VisionOpenAIProvider("sk-test-key-1234567890", "gpt-vision", prepare_image(Image.new("RGB", (64, 64))),
                             client=client, sleep=lambda s: None)
    out = p.generate_structured_output("describe", ImageUnderstandingLLM)
    assert out.summary == parsed.summary
    content = rec.kwargs["input"][0]["content"]
    assert content[0] == {"type": "input_text", "text": "describe"}
    assert content[1]["type"] == "input_image" and content[1]["image_url"].startswith("data:image/jpeg;base64,")
    assert rec.kwargs["text_format"] is ImageUnderstandingLLM


def test_prepare_image_strips_metadata():
    from app.services.vision_providers import prepare_image

    src = Image.new("RGB", (100, 80))
    exif = src.getexif()
    exif[0x010F] = "SecretCameraMaker"
    buf = io.BytesIO()
    src.save(buf, format="JPEG", exif=exif)
    out = prepare_image(Image.open(io.BytesIO(buf.getvalue())))
    assert b"SecretCameraMaker" not in out.data


def test_person_identification_needs_visible_text(monkeypatch):
    from app.core.config import AppSettings
    from app.services.visual_understanding_service import VisualUnderstandingService

    desc = description("Two people on a stage.", [element(1, "group_of_people", "Two people on a stage")], ["people"],
                       "A stage.", entities=[
                           {"name": "Famous Person", "entity_type": "person", "basis": "recognisable face", "certainty": "likely"},
                           {"name": "Dr A. Rao", "entity_type": "person", "basis": "name tag text reads 'Dr A. Rao'", "certainty": "clear"}])
    svc = VisualUnderstandingService(AppSettings())
    out = svc.describe(Image.new("RGB", (64, 64)), provider_factory=lambda prep: FakeVisionLLM(desc, None))
    assert [e.name for e in out.description.identified_entities] == ["Dr A. Rao"]
    assert any("Famous Person" in w for w in out.warnings)


                                                                                
@pytest.fixture
def fakes(monkeypatch):
    from app.services import text_service, visual_understanding_service

    original = text_service.TextService.analyze
    monkeypatch.setattr(text_service.TextService, "analyze",
                        lambda self, t, s, p, **kw: original(self, t, s, p, llm=FakeLLM(), search=FakeSearch()))
    state = {"scenario": "unrelated"}

    def new_provider(self, prepared, client=None):
        d, fn = SCENARIOS[state["scenario"]]()
        return FakeVisionLLM(d, fn)

    monkeypatch.setattr(visual_understanding_service.VisualUnderstandingService, "new_provider", new_provider)
    return state


SPEC_KEYS = {"analysis_id", "article_factuality", "article_claims", "image_authenticity", "fake_probability",
             "image_description", "extracted_visual_elements", "claim_image_comparisons", "relationship_verdict",
             "final_assessment", "limitations", "analysis_timestamp"}


def test_cross_modal_job_end_to_end(tmp_path, fakes, image_checkpoint):
    fakes["scenario"] = "unrelated"
    env = {**FAKE_KEYS, "IMAGE_MODEL_PATH": str(image_checkpoint)}
    with make_client(tmp_path, env) as c:
        assert c.get("/api/v1/models/status").json()["vision"]["state"] == "ready"
        img = write_image(tmp_path / "stadium.jpg")
        r = c.post("/api/v1/analyze/cross-modal", data={"article": ARTICLE},
                   files={"image": ("stadium.jpg", img.read_bytes(), "image/jpeg")})
        assert r.status_code == 202, r.text
        job = wait_for_job(c, r.json()["job_id"])
        assert job["status"] == "completed", job
        stages = job["progress"]["stages"]
        assert set(stages) == {"text", "authenticity", "visual", "comparison"}
        assert all(s["status"] == "done" for s in stages.values())

        flat = c.get(f"/api/v1/analyze/cross-modal/{job['analysis_id']}").json()
        assert set(flat) == SPEC_KEYS
        assert flat["relationship_verdict"] == "MISMATCH"
        assert flat["article_factuality"]["verdict"] in ("MOSTLY_TRUE", "MIXED", "MOSTLY_FALSE", "TRUE", "FALSE", "UNVERIFIABLE")
        assert flat["image_authenticity"]["verdict"] in ("LIKELY_REAL", "LIKELY_MANIPULATED", "INCONCLUSIVE")
        assert flat["fake_probability"] == flat["image_authenticity"]["fake_probability"]
        assert flat["extracted_visual_elements"][0]["element_id"] == "V1"
        assert len(flat["claim_image_comparisons"]) == 5
                                                  
        c1 = next(x for x in flat["article_claims"] if x["claim_id"] == "C1")
        assert c1["verdict"] == "SUPPORTED" and c1["supporting_evidence"] and c1["sources"][0]["url"].startswith("https://")
        assert "possible_out_of_context_image" in flat["final_assessment"]["flags"]
        rec = c.get(f"/api/v1/history/{job['analysis_id']}").json()
        assert rec["modality"] == "crossmodal" and rec["verdict"] == "MISMATCH"
        assert c.get(rec["result"]["image_authenticity"]["images"]["gradcam_overlay"]).status_code == 200
        rep = c.get(f"/api/v1/history/{job['analysis_id']}/report?format=html")
        assert rep.status_code == 200 and "Claim-to-image comparison" in rep.text
        stats = c.get("/api/v1/stats").json()
        assert stats["by_modality"]["crossmodal"] == 1 and stats["verdicts"]["crossmodal"] == {"MISMATCH": 1}
        assert c.get("/api/v1/history?modality=crossmodal").json()["total"] == 1


def test_missing_vision_model_reports_comparison_not_completed(tmp_path, monkeypatch, image_checkpoint):
    from app.services import text_service

    original = text_service.TextService.analyze
    monkeypatch.setattr(text_service.TextService, "analyze",
                        lambda self, t, s, p, **kw: original(self, t, s, p, llm=FakeLLM(), search=FakeSearch()))
    env = {**FAKE_KEYS, "IMAGE_MODEL_PATH": str(image_checkpoint), "VISION_PROVIDER": "openai"}                      
    with make_client(tmp_path, env) as c:
        assert c.get("/api/v1/models/status").json()["vision"]["state"] == "not_configured"
        img = write_image(tmp_path / "a.jpg")
        job = wait_for_job(c, c.post("/api/v1/analyze/cross-modal", data={"article": ARTICLE},
                                     files={"image": ("a.jpg", img.read_bytes(), "image/jpeg")}).json()["job_id"])
        assert job["status"] == "completed_with_limitations"
        res = job["record"]["result"]
        assert res["relationship_verdict"] is None and res["claim_image_comparisons"] == []
        assert res["image_description"] is None
        assert res["image_authenticity"]["classifier_label"] in ("REAL", "FAKE")                                  
        assert "not a substitute" in res["relationship"]["explanation"]                                            
        assert "comparison_not_completed" in res["final_assessment"]["flags"]
        assert "OPENAI_API_KEY is missing" in res["limitations"][0]


def test_cross_modal_input_validation(tmp_path, fakes, image_checkpoint):
    with make_client(tmp_path, {**FAKE_KEYS, "IMAGE_MODEL_PATH": str(image_checkpoint)}) as c:
        img = write_image(tmp_path / "a.png", "PNG")
        r = c.post("/api/v1/analyze/cross-modal", data={"article": "   "}, files={"image": ("a.png", img.read_bytes(), "image/png")})
        assert r.status_code == 422
        r = c.post("/api/v1/analyze/cross-modal", data={"article": ARTICLE}, files={"image": ("a.png", b"not an image", "image/png")})
        assert r.status_code == 422 and r.json()["error"]["code"] == "CORRUPTED_FILE"
        r = c.post("/api/v1/analyze/cross-modal", data={"article": ARTICLE}, files={"image": ("a.gif", b"GIF89a", "image/gif")})
        assert r.status_code == 415
        r = c.post("/api/v1/analyze/cross-modal", data={"article": ARTICLE})
        assert r.status_code == 422
        assert c.get("/api/v1/history").json()["total"] == 0
        assert not any(p.is_file() for p in (tmp_path / "uploads").rglob("*"))
    with make_client(tmp_path / "noimg", FAKE_KEYS) as c:                                    
        img = write_image(tmp_path / "b.jpg")
        r = c.post("/api/v1/analyze/cross-modal", data={"article": ARTICLE}, files={"image": ("b.jpg", img.read_bytes(), "image/jpeg")})
        assert r.status_code == 503
    with make_client(tmp_path / "nokeys", {"IMAGE_MODEL_PATH": str(image_checkpoint)}) as c:                        
        img = write_image(tmp_path / "c.jpg")
        r = c.post("/api/v1/analyze/cross-modal", data={"article": ARTICLE}, files={"image": ("c.jpg", img.read_bytes(), "image/jpeg")})
        assert r.status_code == 503 and "not configured" in r.json()["error"]["message"]


def test_flat_result_waits_for_completion(tmp_path):
    with make_client(tmp_path) as c:
        assert c.get("/api/v1/analyze/cross-modal/" + "a" * 32).status_code == 404
