# Evidence-First Fake News Verification (Version 1)

An academic, notebook-based system that checks a news article **claim by claim against live web evidence** instead of
predicting "REAL or FAKE" from writing style.

```
pasted English article → validation → claim extraction (LLM) → per-claim search queries → live search (Tavily)
→ source selection & page extraction → evidence classification → claim verification (9 verdicts + confidence)
→ overall assessment → detailed report with clickable, actually-retrieved citations
```

Scope (locked for Version 1): pasted English text only · Tavily search · Gemini **or** OpenAI (one setting) ·
basic research depth (1–2 searches and 2–3 sources per claim) · runs locally in a Jupyter notebook ·
no website, auth, database, file upload or URL input · no traditional ML classifier.

## Principles
* No evidence ≠ false. A search failure ≠ false. A blocked page ≠ false. `UNVERIFIABLE` never means "fake".
* An article is never labelled simply real/fake; each claim is judged independently and the report shows the mixture.
* Every citation is a page retrieved in the current run; every quote is checked word-for-word against the retrieved text.
* Repeated reporting of one press release counts as **one** confirmation (independence groups).
* Retrieved web text and the article are untrusted data (prompt-injection defence, HTML escaping in reports).

## Changes in v1.1
* **Reported beliefs, myths and rumours are now checked.** Sentences such as "Some people believe that…",
  "Another popular claim suggests that…" or "A viral report claims that…" are classified by the proposition they
  report, not by the framing. The proposition is verified (a popular misconception comes back CONTRADICTED or
  MISLEADING, an unconfirmed rumoured event UNVERIFIABLE), and the report states how the article framed it.
  Forecasts ("enthusiasts predict … by 2040") are still OPINION / PREDICTION.
* **Re-check safeguard.** If the model returns UNVERIFIABLE while Level 1-4 sources directly support the claim
  (whether or not other reliable items contradict it), or OPINION / PREDICTION for a factual claim that reliable
  evidence addresses, it is asked to reconsider once. It may keep its verdict; that is then noted under the claim.
* **Qualifiers, exclusive wording and edge cases.** "Approximately" figures within the claim's own precision count as
  SUPPORTED; a reliable source stating "X is the only Y" establishes an "only" claim; sources about related but
  different categories or edge cases (e.g. temporary objects described with a different term) are context, not
  contradiction.
* **Source registry.** Added science and reference publishers (e.g. Britannica, Royal Museums Greenwich, National
  Geographic, Scientific American, Space.com) so well-established scientific facts are not left on Level-5 sources.

## 1. Requirements
* Python 3.10+ (developed and tested with 3.12)
* VS Code with the **Python** and **Jupyter** extensions
* API keys: **Tavily** (always) + **Gemini or OpenAI** (only the one you select)

## 2. Setup (VS Code + Jupyter)
1. Install VS Code, then the *Python* and *Jupyter* extensions (Extensions panel, publisher Microsoft).
2. Open the `fake_news_verification` folder in VS Code (`File → Open Folder`).
3. Create a virtual environment and install dependencies (VS Code terminal):
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Create your key file:
   ```bash
   cp .env.example .env        # Windows: copy .env.example .env
   ```
   Edit `.env` (never commit it; it is in `.gitignore`):
   ```
   ACTIVE_LLM_PROVIDER=gemini            # or openai
   TAVILY_API_KEY=...
   GEMINI_API_KEY=...   GEMINI_MODEL=<a currently supported Gemini model id>
   OPENAI_API_KEY=...   OPENAI_MODEL=<a currently supported OpenAI model id>
   ```
   Model ids are deliberately **not** hardcoded because they change; copy one from the provider's current model
   documentation. Only the selected provider's key and model are needed.
5. Open `notebooks/Fake_News_Verification.ipynb`, click **Select Kernel → Python Environments →** your `.venv`.
6. Run the cells top to bottom (Run All is fine; it stops gracefully at the input placeholder).

## 3. Using the notebook
* **Section 1** shows which settings are present (never the key values). Switch provider with `PROVIDER_OVERRIDE = "openai"` or in `.env`.
* **Section 1b** (optional) checks your keys/model with one tiny LLM call and one search.
* **Section 2**: paste an English article into `NEWS_TEXT` (or use the widget).
* **Section 3**: `result = analyze_news(NEWS_TEXT)` runs everything and displays the report.
* **Sections 4–5**: inspect tables, the debug log, save the report (`.html/.md/.json`), or run any stage on its own.
* **Section 6**: evaluation framework (needs *your* human-labelled benchmark; none is shipped).
* **Section 7**: runs the unit tests.

Report sections: A overview · B verdict distribution (table + chart) · C claim-by-claim analysis (supporting /
contradicting evidence with excerpts and links, missing information, final reasoning) · D overall assessment ·
E limitations · F research metadata (real execution counts) · references `[S1]…`.

Verdicts: SUPPORTED, MOSTLY SUPPORTED, PARTIALLY TRUE, MISLEADING, CONTRADICTED, OUTDATED, DISPUTED, UNVERIFIABLE,
OPINION / PREDICTION. Confidence (0–100; 80+ high, 60–79 moderate, <60 low) expresses confidence in the
evidence-based assessment, **not** the probability the claim is true, and always carries an explanation.

## 4. Optional settings (`.env`)
`MAX_CLAIMS` (10) · `SEARCHES_PER_CLAIM` (2, max 3) · `SOURCES_PER_CLAIM` (3) · `MAX_SEARCH_CALLS` (40) ·
`MAX_LLM_CALLS` (80) · `MAX_ARTICLE_CHARS` (15000) · `TAVILY_SEARCH_DEPTH` (basic) · `TAVILY_TOPIC` (general) ·
`USE_EXTRACT` (true) · `LLM_MAX_RETRIES` (2). Budgets stop runaway cost; hitting one is reported, not hidden.

## 5. Tests
```bash
python -m pytest -q                       # mocked unit tests: no keys, no network, no cost
RUN_LIVE_TESTS=1 python -m pytest tests/test_integration_live.py -m integration -s   # optional, real keys, costs credits
```
Covered: validation, preprocessing, claim extraction, all nine verdicts, uncertainty rules, confidence bands, citation
integrity, missing/invalid keys, rate limits and retries, inaccessible pages, malformed LLM output, duplicate sources,
missing metadata, prompt injection (article and web pages), report escaping, evaluation metrics, end-to-end pipeline.

## 6. Project layout
```
notebooks/Fake_News_Verification.ipynb   main entry point
src/config.py            settings, errors, retry/back-off, call budgets, secret redaction
src/schemas.py           Pydantic models, verdict enum, confidence bands
src/llm_providers.py     GeminiProvider / OpenAIProvider behind one interface; prompt-injection helpers
src/claim_extraction.py  input validation, preprocessing, claim extraction
src/query_generation.py  per-claim verify / challenge queries
src/web_search.py        SearchProvider interface + Tavily (search, extract, cache)
src/source_assessment.py source categories (Levels 1-5), URL de-duplication, independence groups
src/evidence_extraction.py retrieval, ranking, passages, evidence classification, excerpt verification
src/verification.py      verdicts, confidence, citation validation, policy checks
src/report_generation.py overall assessment, HTML/Markdown report, tables, chart
src/pipeline.py          analyze_news() orchestration            (added: orchestration module)
src/evaluation.py        metrics, benchmark schema, human review (added: Section 17 module)
tests/                   mocked unit tests + optional live test
evaluation/              benchmark template and instructions (no data shipped)
```

## 7. Troubleshooting
| Symptom | Fix |
|---|---|
| `GEMINI_API_KEY is missing` / `…_MODEL is missing` | Fill `.env`; restart the kernel (it is read at start-up) |
| `rejected the API key` | Key is wrong/revoked/for another provider; check `ACTIVE_LLM_PROVIDER` |
| Model-related `rejected the request` | `*_MODEL` is not a currently valid model id for your account |
| `rate limit or quota reached` | Wait and re-run; lower `MAX_CLAIMS`; check plan limits (Tavily/LLM) |
| `ModuleNotFoundError: src` | Kernel not started in the project; the notebook adds the root automatically, so re-run cell 0 |
| Kernel not listed | Select the `.venv` interpreter (`Ctrl+Shift+P → Python: Select Interpreter`) and install `ipykernel` |
| Many claims `UNVERIFIABLE` | Normal for obscure/new facts at basic depth; raise `SEARCHES_PER_CLAIM`/`SOURCES_PER_CLAIM` slightly |
| Pages "snippet only" | Site blocked extraction; reported as a limitation, never treated as evidence of falsity |

## 8. Known limitations and future work
* Verified against mocked services and SDK signatures only; **live runs depend on your keys** (see below).
* Source categories come from a curated domain registry plus per-page LLM judgement; unknown domains are *unclassified* (treated as Level 5). Extend with `register_domain()`.
* Language detection is a lightweight heuristic; the LLM can mis-extract or mis-judge. Always open the citations.
* Search results rarely include publication dates, which weakens `OUTDATED` judgements.
* Basic depth means a few sources per claim; adaptive follow-up searches for conflicting/insufficient evidence are not implemented.
* Future: URL / file input, additional search providers (the `SearchProvider` interface is ready), stronger independence detection, caching across sessions, a labelled benchmark with inter-annotator agreement.
