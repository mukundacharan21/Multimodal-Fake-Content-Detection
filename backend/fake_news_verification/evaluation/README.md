# Evaluation data

This folder intentionally contains **no benchmark data**. Ground-truth labels must come from human annotators;
nothing here is, or may be presented as, academically validated unless you annotated it yourself.

1. Copy `benchmark_template.csv` to `benchmark.csv` (git-ignore it if it contains private data).
2. Add one row per claim:

| column | meaning |
|---|---|
| `article_id` | your identifier for the article |
| `article_text` | the article (used as context) |
| `claim_text` | the single claim to verify |
| `expected_verdict` | **human** ground truth: SUPPORTED, MOSTLY_SUPPORTED, PARTIALLY_TRUE, MISLEADING, CONTRADICTED, OUTDATED, DISPUTED, UNVERIFIABLE or OPINION_PREDICTION |
| `ground_truth_reference` | URL / citation the annotator used to decide |
| `annotator_notes` | free text |
| `annotator_id` (optional) | who labelled it |
| `label_status` (optional) | defaults to `human_provided` |

3. Run section 6 of the notebook. Output columns are kept apart: `expected_verdict` (human), `system_verdict` (system),
   `human_reviewed_verdict` (human review of the system, filled in on the review sheet).
