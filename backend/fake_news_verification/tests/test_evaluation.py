"""Evaluation metrics and benchmark handling. Uses tiny hand-made vectors purely to test the arithmetic."""

import pandas as pd
import pytest

from src.evaluation import (
    COARSE_MAPPING,
    compute_classification_metrics,
    compute_coarse_metrics,
    evaluate_results,
    load_benchmark,
    make_human_review_sheet,
    mean_precision_at_k,
    normalize_verdict,
    precision_at_k,
    rate,
    run_benchmark,
    source_diversity,
    summarize_human_review,
    validate_benchmark,
)
from src.schemas import Verdict


def test_precision_recall_f1_by_hand():
    y_true = ["SUPPORTED", "SUPPORTED", "CONTRADICTED", "CONTRADICTED", "UNVERIFIABLE"]
    y_pred = ["SUPPORTED", "CONTRADICTED", "CONTRADICTED", "CONTRADICTED", "SUPPORTED"]
    r = compute_classification_metrics(y_true, y_pred)
    sup, con, unv = r.per_category.loc["SUPPORTED"], r.per_category.loc["CONTRADICTED"], r.per_category.loc["UNVERIFIABLE"]
    assert sup.precision == pytest.approx(0.5) and sup.recall == pytest.approx(0.5) and sup.f1 == pytest.approx(0.5)
    assert con.precision == pytest.approx(2 / 3) and con.recall == pytest.approx(1.0) and con.f1 == pytest.approx(0.8)
    assert unv.precision == 0 and unv.recall == 0 and unv.f1 == 0                                             
    assert r.macro_f1 == pytest.approx((0.5 + 0.8 + 0.0) / 3) and r.accuracy == pytest.approx(0.6)
    assert r.confusion.loc["SUPPORTED", "CONTRADICTED"] == 1 and r.confusion.values.sum() == 5


def test_unverifiable_and_opinion_are_ordinary_labels_not_silently_dropped():
    y = ["UNVERIFIABLE", "OPINION_PREDICTION", "SUPPORTED"]
    r = compute_classification_metrics(y, y)
    assert set(r.labels) == set(y) and r.n_examples == 3 and r.excluded_labels == []


def test_explicit_exclusion_is_recorded():
    y_true = ["UNVERIFIABLE", "SUPPORTED", "SUPPORTED"]
    y_pred = ["SUPPORTED", "SUPPORTED", "SUPPORTED"]
    r = compute_classification_metrics(y_true, y_pred, exclude_labels=["UNVERIFIABLE"])
    assert r.n_examples == 2 and r.excluded_labels == ["UNVERIFIABLE"] and r.accuracy == 1.0


def test_coarse_mapping_covers_all_nine_verdicts():
    assert set(COARSE_MAPPING) == set(Verdict)
    r = compute_coarse_metrics(["SUPPORTED", "MOSTLY_SUPPORTED", "CONTRADICTED"], ["MOSTLY_SUPPORTED", "SUPPORTED", "MISLEADING"])
    assert r.accuracy == 1.0                                              


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError):
        compute_classification_metrics(["SUPPORTED"], [])


def test_precision_at_k_and_helpers():
    assert precision_at_k([True, False, True, True], 3) == pytest.approx(2 / 3)
    assert precision_at_k([True], 3) == 1.0
    assert mean_precision_at_k([[True, False], [False, False]], 2) == pytest.approx(0.25)
    assert source_diversity(["a.com", "b.com", "a.com"]) == pytest.approx(2 / 3)
    assert rate([True, None, False, True]) == pytest.approx(2 / 3) and rate([None]) is None


def test_normalize_verdict_variants_and_errors():
    assert normalize_verdict("Mostly Supported") == Verdict.MOSTLY_SUPPORTED
    assert normalize_verdict("OPINION / PREDICTION") == Verdict.OPINION_PREDICTION
    with pytest.raises(ValueError):
        normalize_verdict("fake")


def test_benchmark_validation(tmp_path):
    with pytest.raises(ValueError, match="missing required columns"):
        validate_benchmark(pd.DataFrame({"claim_text": ["x"]}))
    df = pd.DataFrame([{"article_id": "A1", "article_text": "t", "claim_text": "c", "expected_verdict": "supported",
                        "ground_truth_reference": "ref", "annotator_notes": ""}])
    path = tmp_path / "b.csv"
    df.to_csv(path, index=False)
    loaded = load_benchmark(str(path))
    assert loaded.loc[0, "expected_verdict"] == "SUPPORTED" and loaded.loc[0, "label_status"] == "human_provided"


class _Analysis:
    def __init__(self, verdict):
        from conftest import make_claim
        from src.schemas import ClaimVerification
        self.verification = ClaimVerification(claim_id="C1", verdict=verdict, confidence_score=70)
        self.evidence = []
        self.error = None


def test_run_benchmark_keeps_failures_visible_and_separates_ground_truth_from_system_output():
    bench = validate_benchmark(pd.DataFrame([
        {"article_id": "A1", "article_text": "", "claim_text": "good", "expected_verdict": "SUPPORTED", "ground_truth_reference": "r", "annotator_notes": ""},
        {"article_id": "A2", "article_text": "", "claim_text": "boom", "expected_verdict": "CONTRADICTED", "ground_truth_reference": "r", "annotator_notes": ""}]))

    def fn(claim, ctx):
        if claim == "boom":
            raise RuntimeError("service down")
        return _Analysis(Verdict.SUPPORTED)

    res = run_benchmark(bench, fn)
    assert list(res["system_verdict"]) == ["SUPPORTED", ""] and res.loc[1, "run_status"].startswith("error")
    out = evaluate_results(res)
    assert out["n_failed_runs"] == 1 and out["nine_class"].n_examples == 1
    assert "expected_verdict" in res.columns and "system_verdict" in res.columns               


def test_human_review_sheet_is_never_prefilled():
    sheet = make_human_review_sheet(pd.DataFrame({"claim_text": ["a", "b"]}))
    assert (sheet["verdict_correct"] == "").all()
    assert summarize_human_review(sheet)["n_reviewed"] == 0
    sheet.loc[0, ["verdict_correct", "citation_valid", "evidence_relevance"]] = ["yes", "no", "4"]
    s = summarize_human_review(sheet)
    assert s["verdict_correct_rate"] == 1.0 and s["citation_valid_rate"] == 0.0 and s["evidence_relevance_mean"] == 4.0
