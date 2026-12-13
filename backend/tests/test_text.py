"""Text engine through the API with scripted LLM / search fakes (no keys, no network, no credits)."""

from __future__ import annotations

import re

import pytest

from conftest import FAKE_KEYS, make_client, wait_for_job
from text_fakes import ARTICLE, PAGES, FakeLLM, FakeSearch


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Route the real pipeline through the fakes (everything else, including validation, is real)."""
    from app.services import text_service

    original = text_service.TextService.analyze
    used = {}

    def analyze(self, text, settings, progress, *, llm=None, search=None):
        used["llm"], used["search"] = FakeLLM(), FakeSearch()
        return original(self, text, settings, progress, llm=used["llm"], search=used["search"])

    monkeypatch.setattr(text_service.TextService, "analyze", analyze)
    return used


def test_text_job_produces_claim_level_report(tmp_path, fake_pipeline):
    with make_client(tmp_path, FAKE_KEYS) as c:
        r = c.post("/api/v1/analyze/text", json={"text": ARTICLE})
        assert r.status_code == 202, r.text
        job = wait_for_job(c, r.json()["job_id"])
        assert job["status"] == "completed", job
        rec = job["record"]
        res = rec["result"]
        verdicts = {a["claim"]["claim_id"]: a["verification"]["verdict"] for a in res["claim_analyses"]}
        assert verdicts == {"C1": "SUPPORTED", "C2": "MISLEADING", "C3": "UNVERIFIABLE",
                            "C4": "CONTRADICTED", "C5": "OPINION_PREDICTION"}
                                        
        assert rec["verdict"] is None and "fake" not in (rec["headline"] or "").lower()
        assert rec["summary_counts"] == {"SUPPORTED": 1, "MISLEADING": 1, "CONTRADICTED": 1, "UNVERIFIABLE": 1,
                                         "OPINION_PREDICTION": 1}
                                                              
        c3 = next(a for a in res["claim_analyses"] if a["claim"]["claim_id"] == "C3")
        assert c3["evidence"] == [] and c3["verification"]["contradicting_evidence_ids"] == []
                                                                         
        urls = {s["url"] for s in res["sources"]}
        assert urls <= set(PAGES)
        for a in res["claim_analyses"]:
            for e in a["evidence"]:
                assert e["url"] in urls and e["excerpt"] in " ".join(PAGES.values())
        assert all(s["content"] == "" for s in res["sources"])                                   
        assert res["metadata"]["searches_performed"] == len(fake_pipeline["search"].queries) == 8
        assert rec["progress"]["percent"] == 100 and rec["model"]["id"] == "text-evidence-verification"

        html = c.get(f"/api/v1/history/{rec['analysis_id']}/report?format=html").text
        assert "Evidence-First Verification Report" in html
        for url in re.findall(r'href="([^"]+)"', html):
            assert url in PAGES
        md = c.get(f"/api/v1/history/{rec['analysis_id']}/report?format=md")
        assert md.status_code == 200 and "## C. Claim-by-claim analysis" in md.text
        stats = c.get("/api/v1/stats").json()
        assert stats["by_modality"]["text"] == 1 and stats["verdicts"]["text"]["CONTRADICTED"] == 1


@pytest.mark.parametrize("text,needle", [
    ("Too short.", "too short"),
    ("La Banque centrale a annoncé hier une nouvelle politique monétaire pour la région et les marchés "
     "financiers ont réagi avec prudence selon les analystes de la place parisienne.", "English"),
])
def test_text_validation_runs_before_any_job(tmp_path, fake_pipeline, text, needle):
    with make_client(tmp_path, FAKE_KEYS) as c:
        r = c.post("/api/v1/analyze/text", json={"text": text})
        assert r.status_code == 422 and needle.lower() in r.json()["error"]["message"].lower()
        assert c.get("/api/v1/history").json()["total"] == 0


def test_pipeline_failure_is_stored_without_invented_verdicts(tmp_path, monkeypatch):
    from app.services import text_service
    from fake_news_verification.src.config import AuthenticationFailure

    class BrokenLLM(FakeLLM):
        def _generate_raw(self, system_prompt, prompt, schema):
            raise AuthenticationFailure("Gemini rejected the API key (AuthenticationError). Check your .env file.")

    original = text_service.TextService.analyze
    monkeypatch.setattr(text_service.TextService, "analyze",
                        lambda self, t, s, p, **kw: original(self, t, s, p, llm=BrokenLLM(), search=FakeSearch()))
    with make_client(tmp_path, FAKE_KEYS) as c:
        job = wait_for_job(c, c.post("/api/v1/analyze/text", json={"text": ARTICLE}).json()["job_id"])
        assert job["status"] == "failed" and job["error"]["code"] == "TEXT_PIPELINE_FAILED"
        assert "rejected the API key" in job["error"]["message"]
        assert job["record"]["result"]["claim_analyses"] == []


def test_batch_lists_findings_without_a_fused_score(tmp_path, fake_pipeline, image_checkpoint):
    from conftest import write_image

    env = {**FAKE_KEYS, "IMAGE_MODEL_PATH": str(image_checkpoint)}
    with make_client(tmp_path, env) as c:
        img = write_image(tmp_path / "a.jpg")
        r = c.post("/api/v1/analyze/batch", data={"text": ARTICLE},
                   files=[("files", ("a.jpg", img.read_bytes(), "image/jpeg")),
                          ("files", ("notes.txt", b"hello", "text/plain"))])
        assert r.status_code == 202, r.text
        b = r.json()
        assert {i["modality"] for i in b["items"]} == {"text", "image"} and len(b["rejected"]) == 1
        for i in b["items"]:
            wait_for_job(c, i["analysis_id"])
        s = c.get(f"/api/v1/batches/{b['batch_id']}").json()
        assert s["complete"] and len(s["findings"]) == 2
        assert "no overall score" in s["note"].lower()
        body = str(s)
        assert "fusion score" not in body.lower() and "combined probability" not in body.lower()
