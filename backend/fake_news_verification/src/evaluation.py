"""Evaluation framework for the evidence-first approach.

IMPORTANT HONESTY NOTES
* This module ships NO benchmark data and NO results. Ground-truth labels must
  be provided by human annotators; the code never invents labels or scores.
* Three kinds of verdicts are kept strictly apart in the data:
    - ``expected_verdict``        human-provided ground truth
    - ``system_verdict``          produced by this system
    - ``human_reviewed_verdict``  a human's review of the system's verdict
* Automated metrics measure agreement with the annotators' labels on the chosen
  sample. They do not independently prove that the system is factually reliable.

Benchmark schema (CSV or JSON records)
--------------------------------------
article_id, article_text, claim_text, expected_verdict, ground_truth_reference,
annotator_notes   (+ optional: annotator_id, label_status)

``expected_verdict`` must be one of the nine verdict names (e.g. ``MOSTLY_SUPPORTED``
or ``MOSTLY SUPPORTED``).  UNVERIFIABLE and OPINION_PREDICTION are ordinary
labels in the nine-class metrics; ``exclude_labels`` lets you report a variant
that leaves them out *explicitly* (the exclusion is recorded in the output),
and ``COARSE_MAPPING`` gives a fixed four-group view.
"""

import json
import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from .schemas import VERDICT_LABELS, VERDICT_ORDER, Verdict

BENCHMARK_COLUMNS = [
    "article_id",
    "article_text",
    "claim_text",
    "expected_verdict",
    "ground_truth_reference",
    "annotator_notes",
]
OPTIONAL_COLUMNS = ["annotator_id", "label_status"]

                                                                           
COARSE_MAPPING: Dict[Verdict, str] = {
    Verdict.SUPPORTED: "affirmed",
    Verdict.MOSTLY_SUPPORTED: "affirmed",
    Verdict.PARTIALLY_TRUE: "problematic",
    Verdict.MISLEADING: "problematic",
    Verdict.CONTRADICTED: "problematic",
    Verdict.OUTDATED: "problematic",
    Verdict.DISPUTED: "uncertain",
    Verdict.UNVERIFIABLE: "uncertain",
    Verdict.OPINION_PREDICTION: "non_factual",
}


                                                                               
                      
                                                                               
def normalize_verdict(value: str) -> Verdict:
    """Accept ``MOSTLY_SUPPORTED``, ``Mostly Supported``, ``OPINION / PREDICTION`` ..."""
    key = str(value).strip().upper().replace("/", " ").replace("-", " ")
    key = "_".join(key.split())
    aliases = {"OPINION_PREDICTION": Verdict.OPINION_PREDICTION, "OPINION": Verdict.OPINION_PREDICTION,
               "PREDICTION": Verdict.OPINION_PREDICTION}
    if key in aliases:
        return aliases[key]
    try:
        return Verdict(key)
    except ValueError as exc:
        valid = ", ".join(v.value for v in VERDICT_ORDER)
        raise ValueError(f"Unknown verdict {value!r}. Valid values: {valid}") from exc


def load_benchmark(path: str) -> pd.DataFrame:
    """Load and validate a human-annotated benchmark (.csv or .json)."""
    p = str(path).lower()
    if p.endswith(".csv"):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    elif p.endswith(".json"):
        with open(path, encoding="utf-8") as fh:
            df = pd.DataFrame(json.load(fh)).astype(str)
    else:
        raise ValueError("Benchmark file must be .csv or .json")
    return validate_benchmark(df)


def validate_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in BENCHMARK_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Benchmark is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Benchmark contains no rows.")
    out = df.copy()
    out["expected_verdict"] = out["expected_verdict"].map(lambda v: normalize_verdict(v).value)
    if "label_status" not in out.columns:
        out["label_status"] = "human_provided"
    if out["claim_text"].str.strip().eq("").any():
        raise ValueError("Every row needs a non-empty claim_text.")
    return out


                                                                               
                                                                      
                                                                               
@dataclass
class MetricsReport:
    labels: List[str]
    per_category: pd.DataFrame                                                   
    confusion: pd.DataFrame                                               
    accuracy: float
    macro_f1: float
    weighted_f1: float
    n_examples: int
    excluded_labels: List[str]
    note: str


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def confusion_matrix_df(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> pd.DataFrame:
    cm = pd.DataFrame(0, index=list(labels), columns=list(labels), dtype=int)
    cm.index.name = "expected \\ predicted"
    for t, p in zip(y_true, y_pred):
        if t in cm.index and p in cm.columns:
            cm.loc[t, p] += 1
    return cm


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    exclude_labels: Optional[Iterable[str]] = None,
) -> MetricsReport:
    """Precision, recall, F1 per category, macro-F1, accuracy and a confusion matrix.

    * ``labels`` defaults to every verdict that appears in ``y_true`` or ``y_pred`` (canonical order).
    * Macro-F1 is the unweighted mean of per-label F1 over ``labels``; a label with no true and no
      predicted examples is skipped; zero-division cases score 0.0.
    * ``exclude_labels`` removes examples whose *expected* label is in the set, explicitly and
      recorded in the report (e.g. to report an "evidence-resolvable" variant).
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    excluded = sorted(set(exclude_labels or []))
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t not in excluded]
    if not pairs:
        raise ValueError("No examples left to evaluate.")
    yt, yp = [t for t, _ in pairs], [p for _, p in pairs]
    if labels is None:
        present = set(yt) | set(yp)
        labels = [v.value for v in VERDICT_ORDER if v.value in present]
    labels = list(labels)

    rows = []
    for lab in labels:
        tp = sum(1 for t, p in pairs if t == lab and p == lab)
        fp = sum(1 for t, p in pairs if t != lab and p == lab)
        fn = sum(1 for t, p in pairs if t == lab and p != lab)
        prec, rec = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * prec * rec, prec + rec)
        rows.append({"category": VERDICT_LABELS.get(Verdict(lab), lab) if lab in Verdict.__members__ else lab,
                     "label": lab, "precision": prec, "recall": rec, "f1": f1, "support": tp + fn})
    per = pd.DataFrame(rows).set_index("label")
    scored = per[(per["support"] > 0) | (per.index.isin(set(yp)))]
    macro = float(scored["f1"].mean()) if len(scored) else 0.0
    total_support = per["support"].sum()
    weighted = float((per["f1"] * per["support"]).sum() / total_support) if total_support else 0.0
    accuracy = sum(1 for t, p in pairs if t == p) / len(pairs)
    note = (
        "Metrics measure agreement with human-provided labels on this sample only; they do not prove factual "
        "reliability. Examples are not discarded silently: any excluded label is listed in `excluded_labels`."
    )
    return MetricsReport(labels, per, confusion_matrix_df(yt, yp, labels), accuracy, macro, weighted, len(pairs), excluded, note)


def to_coarse(label: str) -> str:
    return COARSE_MAPPING[Verdict(label)]


def compute_coarse_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> MetricsReport:
    """Same metrics after applying the fixed four-group ``COARSE_MAPPING``."""
    ct = [to_coarse(t) for t in y_true]
    cp = [to_coarse(p) for p in y_pred]
    groups = ["affirmed", "problematic", "uncertain", "non_factual"]
    rep = compute_classification_metrics(ct, cp, labels=[g for g in groups if g in set(ct) | set(cp)])
    rep.per_category["category"] = rep.per_category.index
    return rep


                                                                               
                                                                 
                                                                               
def precision_at_k(relevance: Sequence[bool], k: int) -> float:
    """Precision@K for ONE ranked list of manually judged results (True = relevant)."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(relevance)[:k]
    return _safe_div(sum(1 for r in top if r), len(top))


def mean_precision_at_k(judgements: Sequence[Sequence[bool]], k: int) -> float:
    vals = [precision_at_k(j, k) for j in judgements if len(j)]
    return float(sum(vals) / len(vals)) if vals else 0.0


def source_diversity(domains: Sequence[str]) -> float:
    """Share of distinct domains among retrieved sources (1.0 = all different)."""
    d = [x for x in domains if x]
    return _safe_div(len(set(d)), len(d))


def rate(judgements: Sequence[Optional[bool]]) -> Optional[float]:
    """Share of True among judged (non-None) items; None if nothing was judged."""
    j = [x for x in judgements if x is not None]
    return (sum(1 for x in j if x) / len(j)) if j else None


                                                                               
                                   
                                                                               
def run_benchmark(
    benchmark: pd.DataFrame,
    analyze_fn: Callable[[str, str], object],
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """Run ``analyze_fn(claim_text, context)`` (e.g. ``analyze_single_claim``) on each row.

    Returns the benchmark with added columns ``system_verdict``, ``system_confidence``,
    ``evidence_urls``, ``source_domains`` and ``run_status``.  Rows where the system failed keep
    ``system_verdict = ""`` and are excluded from metrics by ``evaluate_results`` (and counted).
    """
    rows = []
    df = benchmark.head(limit) if limit else benchmark
    for _, r in df.iterrows():
        rec = r.to_dict()
        try:
            analysis = analyze_fn(r["claim_text"], r.get("article_text", ""))
            v = getattr(analysis, "verification", None)
            if v is None:
                rec.update(system_verdict="", system_confidence=None, evidence_urls="", source_domains="",
                           run_status=f"error: {getattr(analysis, 'error', 'unknown')}")
            else:
                rec.update(
                    system_verdict=v.verdict.value,
                    system_confidence=v.confidence_score,
                    evidence_urls=" | ".join(e.url for e in analysis.evidence),
                    source_domains=" | ".join(e.domain for e in analysis.evidence),
                    run_status="ok",
                )
        except Exception as exc:                                                               
            rec.update(system_verdict="", system_confidence=None, evidence_urls="", source_domains="",
                       run_status=f"error: {str(exc)[:150]}")
        rows.append(rec)
    return pd.DataFrame(rows)


def evaluate_results(results: pd.DataFrame, exclude_labels: Optional[Iterable[str]] = None) -> Dict[str, object]:
    ok = results[results["run_status"] == "ok"]
    n_failed = len(results) - len(ok)
    if ok.empty:
        raise ValueError("No successful system runs to evaluate.")
    nine = compute_classification_metrics(ok["expected_verdict"].tolist(), ok["system_verdict"].tolist(),
                                          exclude_labels=exclude_labels)
    coarse = compute_coarse_metrics(ok["expected_verdict"].tolist(), ok["system_verdict"].tolist())
    return {"nine_class": nine, "coarse": coarse, "n_total": len(results), "n_failed_runs": n_failed}


                                                                               
              
                                                                               
HUMAN_REVIEW_COLUMNS = [
    "claim_extraction_accuracy",        
    "human_reviewed_verdict",                                
    "verdict_correct",                       
    "evidence_relevance",               
    "citation_valid",                        
    "explanation_quality",              
    "reviewer_id",
    "review_notes",
]


def make_human_review_sheet(results: pd.DataFrame) -> pd.DataFrame:
    """Add empty review columns for manual completion (never pre-filled)."""
    sheet = results.copy()
    for c in HUMAN_REVIEW_COLUMNS:
        sheet[c] = ""
    return sheet


def summarize_human_review(sheet: pd.DataFrame) -> Dict[str, Optional[float]]:
    """Summarise completed review columns (blank rows are ignored)."""
    def mean_num(col: str) -> Optional[float]:
        vals = pd.to_numeric(sheet[col], errors="coerce").dropna()
        return float(vals.mean()) if len(vals) else None

    def yes_rate(col: str) -> Optional[float]:
        vals = sheet[col].astype(str).str.strip().str.lower()
        vals = vals[vals.isin(["yes", "no"])]
        return float((vals == "yes").mean()) if len(vals) else None

    return {
        "claim_extraction_accuracy_mean": mean_num("claim_extraction_accuracy"),
        "evidence_relevance_mean": mean_num("evidence_relevance"),
        "explanation_quality_mean": mean_num("explanation_quality"),
        "verdict_correct_rate": yes_rate("verdict_correct"),
        "citation_valid_rate": yes_rate("citation_valid"),
        "n_reviewed": int((sheet["verdict_correct"].astype(str).str.strip() != "").sum()),
    }
