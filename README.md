# Multi-Modal Fake Content Detection and Verification System

One website, three existing detectors:

| Input | Engine (reused from the original project) | Output |
|---|---|---|
| Pasted English news article | Evidence-first verification pipeline (`fake_news_verification`, Text.zip): claim extraction, live Tavily search, evidence classification, nine verdicts | Claim-by-claim verdicts with confidence, quoted supporting and contradicting evidence, verified citations |
| Image | ResNet50 + CBAM + SRM classifier (`deepfake_resnet50.ipynb`), PyTorch | REAL / FAKE, fake probability, confidence, Grad-CAM |
| Video | EfficientNetV2B0 + BiGRU + attention spatio-temporal model (`video.ipynb`), TensorFlow / Keras | REAL / MANIPULATED, suspicion score against the 0.691 threshold, per-frame probabilities, temporal attention, suspicious frames |

The engines are integrated, not re-implemented: the text package is vendored unchanged apart from one
progress hook, and the image and video code is ported line for line from the notebooks. Automated
parity tests execute the original notebook cells and compare their outputs with the web backend
(see [Verifying fidelity](#verifying-fidelity)).

Scores from different engines are never combined. When several items are submitted together, each
goes to its own engine and the results are listed side by side.

---

## Contents

1. [Architecture](#architecture)
2. [Project structure](#project-structure)
3. [Requirements](#requirements)
4. [Installation](#installation)
5. [Configuration](#configuration)
6. [Model checkpoints](#model-checkpoints)
7. [Running the application](#running-the-application)
8. [Using the website](#using-the-website)
9. [API reference](#api-reference)
10. [Testing](#testing)
11. [Verifying fidelity](#verifying-fidelity)
12. [Data handling and security](#data-handling-and-security)
13. [Troubleshooting](#troubleshooting)
14. [Known limitations](#known-limitations)

More detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/MODEL_INTEGRATION.md`](docs/MODEL_INTEGRATION.md).

---

## Architecture

```
React + Vite frontend (TypeScript, Tailwind, shadcn-style components, Recharts)
        |   /api/v1 (same origin; Vite proxy in development, FastAPI static serving in production)
        v
FastAPI backend
        |
        v
Orchestrator (modality router, job manager, records, artifacts, reports)
        |------------- TextService  -> fake_news_verification.src.pipeline.analyze_news   (background job)
        |------------- ImageService -> app.models.image_detector (PyTorch, lazy-loaded)    (synchronous)
        |------------- VideoService -> app.models.video_detector (TensorFlow, lazy-loaded) (background job)
        v
Unified result envelope (per-modality result kept intact) -> SQLite / PostgreSQL + artifact folder
```

* Each engine has its own service class and its own module; PyTorch, TensorFlow and the text pipeline never
  share a file.
* Models load lazily on first use. A process-wide inference slot (`MAX_CONCURRENT_INFERENCE`, default 1)
  stops image and video inference from running at the same time and exhausting GPU memory. TensorFlow
  GPU memory growth is enabled.
* Text and video analyses run as background jobs that return a job ID at once; the website polls
  `/api/v1/jobs/{id}` for progress. Image analysis is synchronous.
* A missing checkpoint or API key makes the engine "unavailable". It is never replaced by random or
  generic pretrained weights.

## Project structure

```
multimodal-fake-detection/
├── backend/
│   ├── app/
│   │   ├── main.py                      FastAPI app, error handlers, SPA serving
│   │   ├── api/                         routes_analyze.py, routes_history.py, routes_system.py
│   │   ├── core/                        config.py, errors.py, concurrency.py, logging.py (secret redaction)
│   │   ├── models/
│   │   │   ├── image_detector/          architecture.py, gradcam.py, detector.py   (from deepfake_resnet50.ipynb)
│   │   │   └── video_detector/          layers.py, architecture.py, run_config.py, sampling.py,
│   │   │                                faces.py, decoding.py, scoring.py, detector.py (from video.ipynb)
│   │   ├── services/                    text_service.py, image_service.py, video_service.py,
│   │   │                                orchestration_service.py, job_manager.py, model_state.py, report_service.py
│   │   ├── schemas/common.py            unified API schemas
│   │   ├── database/                    SQLAlchemy session, model, repository
│   │   └── utils/                       upload handling, artifacts
│   ├── fake_news_verification/          vendored text project (src/, its own tests, notebook, evaluation/)
│   ├── checkpoints/                     put model files here (not included)
│   ├── scripts/verify_models.py         compare real checkpoints with the notebooks' recorded outputs
│   ├── tests/                           backend tests (mocked APIs, random-weight checkpoints, notebook parity)
│   ├── requirements.txt, requirements-dev.txt, .env.example, pytest.ini
├── frontend/
│   ├── src/  pages/ components/ layouts/ hooks/ services/ types/ utils/ lib/
│   └── package.json, vite.config.ts
├── docs/
│   ├── ARCHITECTURE.md, MODEL_INTEGRATION.md
│   └── reference_notebooks/             original notebooks (reference and training documentation only)
└── README.md
```

The `.venv`, datasets, caches and the original `.env` from Text.zip were deliberately not copied.

## Requirements

* **Python 3.10 to 3.12 recommended** (tested here with 3.13). TensorFlow and PyTorch wheels must exist for your Python version.
* **Node.js 20 or newer** (tested with Node 22).
* Optional NVIDIA GPU. CPU works for everything; the first video analysis also loads the model (about 10 s), and each video then takes seconds on a GPU and longer on a CPU, mostly depending on decoding long or high-resolution files.
  * Linux GPU: `pip install "tensorflow[and-cuda]"` and the CUDA build of PyTorch from pytorch.org.
  * Windows: native TensorFlow has no GPU support after 2.10, so the video model runs on CPU unless you use WSL2. PyTorch can still use the GPU for images.
* API keys for text verification: Tavily, plus Gemini **or** OpenAI.

## Installation

```bash
# 1. backend
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt          # requirements.txt alone if you do not need the tests
cp .env.example .env                          # Windows: copy .env.example .env

# 2. frontend
cd ../frontend
npm install
```

## Configuration

All configuration lives in `backend/.env` (see `backend/.env.example` for every option). The most important:

| Variable | Purpose |
|---|---|
| `IMAGE_MODEL_PATH` | `best_model.pth` from the image notebook |
| `VIDEO_MODEL_PATH` | `final.weights.h5` from the video notebook |
| `VIDEO_RUN_CONFIG_PATH` | `E2_bigru_13963eb22982.json` (exact threshold and config; optional, see below) |
| `TAVILY_API_KEY` | live web search for text verification |
| `ACTIVE_LLM_PROVIDER` | `gemini` or `openai` |
| `GEMINI_API_KEY` + `GEMINI_MODEL` or `OPENAI_API_KEY` + `OPENAI_MODEL` | language model (model ids are not hardcoded, copy a current one from the provider) |
| `DATABASE_URL` | empty for SQLite in `backend/data/app.db`; any SQLAlchemy URL for PostgreSQL |
| `MAX_CONCURRENT_INFERENCE` | GPU-heavy inferences allowed at once (default 1) |
| `RETENTION_DAYS` | records and artifacts older than this are purged at start-up (default 30, 0 = keep) |

Keys are read only by the backend. They are never sent to the browser, returned by any endpoint, or written to logs
(a log filter redacts them). The frontend has no environment variables.

## Model checkpoints

The supplied files contain the code and references to trained weights, not the weights themselves. Copy them
from your Kaggle output or local machine into `backend/checkpoints/` (or anywhere) and set the paths:

| File | Where the notebook wrote it | Format |
|---|---|---|
| `best_model.pth` (phase-3 `best_model3.pth` also works) | `cfg.CKPT_DIR / "best_model.pth"` | raw `state_dict` (`torch.save(unwrap(model).state_dict())`); `module.` prefixes and `{"state_dict": ...}` wrappers are also accepted |
| `final.weights.h5` | `/kaggle/working/models/final.weights.h5` | Keras 3 weights file; optimizer state inside it is ignored |
| `E2_bigru_13963eb22982.json` | `/kaggle/working/metrics/` | experiment registry: config + `selection` (`scorer`, `threshold`, `temperature`) |

Without the JSON, the video model uses the recorded run's configuration, rebuilt from the notebook's `Config`
dataclass. It reproduces the recorded config hash `13963eb22982` exactly, so the architecture matches the
weights, but its threshold is the printed value 0.691 (three decimals). The JSON gives the unrounded value.

On load, each model is checked before it serves requests:

* image: `strict=True` state-dict load, output shape `(batch,)`, finite outputs;
* video: build, dummy forward pass, then `load_weights` (the notebook's order; AttentionPooling builds lazily),
  any "weights not loaded" warning from Keras treated as an error, parameter count must equal **9,817,779**,
  output shapes `[B,1] / [B,16] / [B,16]`, attention weights sum to 1.

Check the status at any time on the **Models** page or `GET /api/v1/models/status`.

## Running the application

**Development** (two terminals):

```bash
# terminal 1
cd backend && source .venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# terminal 2
cd frontend
npm run dev            # http://localhost:5173 (proxies /api to port 8000)
```

**Single process** (for a demo or deployment):

```bash
cd frontend && npm run build          # creates frontend/dist
cd ../backend && uvicorn app.main:app --host 0.0.0.0 --port 8000
# open http://localhost:8000 ; API docs at http://localhost:8000/api/v1/docs
```

Use one Uvicorn worker: models, jobs and the inference slot live in the process.

## Using the website

| Page | What it does |
|---|---|
| Home | Project overview, the nine verdicts, engine status, architectures, recorded evaluation |
| Dashboard | Start an analysis; totals, 14-day activity and findings, all from stored records |
| Text | Paste an article (character count, example article, clear). Live stage progress, then the full claim-by-claim report |
| Image | Drag and drop or browse; preview; result with original and Grad-CAM side by side, adjustable heatmap strength, HTML/JSON report |
| Video | Drag and drop; local playback and file info; background job with progress; verdict, score scale, timeline of sampled frames (selecting one seeks the player), per-frame probability chart, separate attention chart, frame gallery, Grad-CAM for the most suspicious frames, warnings |
| Combined | Submit text and several files at once; each item is analysed by its own engine and listed side by side, with no fused score |
| History | Filter by type, search, open, delete, clear |
| Models | Availability of each engine, required files, configuration (without secrets), recorded metrics |

The example article on the Text page is test input that deliberately mixes accurate statements with a wrong
cost figure and an opinion, so several verdicts appear.

## API reference

Base path `/api/v1`. Interactive docs: `/api/v1/docs`. Errors always look like
`{"error": {"code": "...", "message": "...", "details": ...}}`.

| Method and path | Description |
|---|---|
| `POST /analyze/text` | JSON `{"text": "..."}`. Validates synchronously (422 for empty, too short, too long or non-English text; 503 when keys are missing), then returns `202` with a job ID |
| `POST /analyze/image` | multipart `file`. Returns the full analysis record (`200`) |
| `POST /analyze/video` | multipart `file`. Checks the container and decodes the first frame (415/422 for unsupported or corrupted files), then returns `202` with a job ID |
| `POST /analyze` | modality router: send `text` **or** one `file`; it is routed to the right engine |
| `POST /analyze/batch` | multipart `text` and/or several `files`; every item becomes its own job |
| `GET /batches/{id}` | side-by-side summary of a batch (descriptive only) |
| `GET /jobs/{job_id}` | status, progress (`stage`, `percent`, `message`) and, once finished, the record |
| `GET /history` | `modality`, `status`, `q`, `limit`, `offset` |
| `GET /history/{id}` | one analysis record |
| `DELETE /history/{id}` | delete a record and its artifacts |
| `DELETE /history?confirm=true[&modality=]` | clear history |
| `GET /history/{id}/report?format=html|md|json` | downloadable report (text reports use the module's own renderers) |
| `GET /stats` | dashboard figures from stored records |
| `GET /artifacts/{id}/{name}` | generated images (Grad-CAM, sampled frames) |
| `GET /health`, `GET /models/status`, `POST /models/{modality}/load`, `GET /config` | system endpoints |

Every record has the same envelope: `analysis_id`, `modality`, `created_at`, `started_at`, `completed_at`,
`status`, `model` (id, name, version = checkpoint file + SHA-256 prefix, framework), `verdict`, `headline`,
`input`, `progress`, `warnings`, `limitations`, `error`, and a modality-specific `result`. Text records have
`verdict = null` and `summary_counts` with claim-level verdict counts, never a REAL/FAKE label.

## Testing

```bash
cd backend
pytest -q                                   # 31 tests: API, image, video, text (mocked), notebook parity
pytest -q -m "not slow"                     # skip the tests that build the TensorFlow model
cd fake_news_verification && pytest -q      # the original text module's own 184 tests
cd ../../frontend && npm test               # frontend unit tests
```

No test touches the network or uses paid API credits. The text engine runs through scripted LLM and search
fakes; image and video tests generate random-weight checkpoints in the original architectures, which test
loading, shapes and plumbing but not accuracy.

## Verifying fidelity

* `tests/test_parity.py` extracts the original code cells from `docs/reference_notebooks/` and runs them:
  the image notebook's SRM, CBAM, model, transform and Grad-CAM cells, and the video notebook's standalone
  inference cell (unchanged apart from its three path constants). Probabilities, Grad-CAM maps, sampled
  frame indices, per-frame probabilities, attention weights, the final score and the face-crop geometry
  must match the backend.
* With your real checkpoints, compare against the outputs printed in the notebooks:

  ```bash
  python scripts/verify_models.py --image-checkpoint checkpoints/best_model.pth --image path/to/fake_103.jpg
  # notebook: REAL, 88.29 %, raw prob 0.117144
  python scripts/verify_models.py --video-weights checkpoints/final.weights.h5 \
      --video-run-config checkpoints/E2_bigru_13963eb22982.json --video path/to/Vendor_arranges_oranges_at_market_8f962c1a.mp4 \
      --rng-key "C:\Users\kuruv\OneDrive\Desktop\DeepFake Video Detection\Results\Vendor_arranges_oranges_at_market_8f962c1a.mp4"
  # notebook: FAKE, score 0.937, clips 0.92 0.95 0.94
  ```

  `--rng-key` must be the path string the notebook used, because clips 2 and 3 are drawn with a generator
  seeded by it. The website seeds with the file's SHA-256 instead, so repeated uploads of the same video
  always get the same clips (clip 1, the centred clip, never depends on the key).

## Data handling and security

* Uploads are streamed to a fresh temporary folder under a random name, size-limited while streaming, checked
  by content (PIL decode for images, container magic bytes plus a real decode for videos) and deleted after
  inference.
* Kept with each record: a downscaled preview, the 224×224 model input, Grad-CAM images, sampled video frames
  and the report JSON. Original uploads are kept only if `KEEP_ORIGINAL_UPLOADS=true`.
* Retention: records older than `RETENTION_DAYS` (default 30) are purged with their artifacts at start-up;
  users can delete single records or clear the history.
* Artifact paths are validated; path traversal returns 404. Text from articles and web pages is escaped in
  reports and rendered as text in the UI; source links are only rendered for `http(s)` URLs.
* The text module's prompt-injection defences, citation validation and secret redaction are unchanged.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Engine shows **Checkpoint missing** | Set `IMAGE_MODEL_PATH` / `VIDEO_MODEL_PATH` in `backend/.env` (relative paths are resolved from `backend/`) and restart |
| Image model: `does not match the ResNet50+CBAM+SRM architecture` | The file is not a state_dict of this model (for example a different notebook's checkpoint) |
| Video model: `parameter count ... differs` or `weight group(s) were not loaded` | `final.weights.h5` does not belong to the configuration in use; supply the matching run JSON |
| Text shows **Not configured** | Add `TAVILY_API_KEY` and the active provider's key and model id |
| Text job fails with `rejected the API key` / `rate limit` | Check the key and provider; wait for quotas; lower `MAX_CLAIMS` |
| Many claims are `UNVERIFIABLE` | Normal for obscure or very recent facts at basic research depth. It never means false |
| `YuNet face model could not be downloaded` warning | No internet at first video run. Download `face_detection_yunet_2023mar.onnx` from the OpenCV model zoo and set `VIDEO_YUNET_PATH`, or accept the Haar fallback |
| `no attribute 'CascadeClassifier'` | OpenCV 5 is installed; `pip install "opencv-python-headless<5"` |
| `SERVICE_BUSY` (503) on image upload | Another inference held the slot for more than `INFERENCE_WAIT_TIMEOUT_SECONDS`; retry, or raise `MAX_CONCURRENT_INFERENCE` if your GPU has room |
| Frontend says the backend cannot be reached | Start Uvicorn on port 8000, or set `VITE_DEV_API_TARGET` before `npm run dev` |
| Jobs show `INTERRUPTED` after a restart | Jobs run inside the server process; resubmit the item |
| TensorFlow / PyTorch install fails | Use Python 3.10 to 3.12; on Windows install the CPU builds first |

## Known limitations

* The video model is validated only for face manipulation on FaceForensics++ C23 (test ROC-AUC 0.9400, F1 0.8734,
  balanced accuracy 0.8683; Celeb-DF cross-dataset ROC-AUC 0.7464). These figures describe those test sets, not
  arbitrary uploads. The notebook's general AI-generated-video mode is not enabled: it needs its own trained
  checkpoint and validation (`ALLOW_EXPERIMENTAL_VIDEO_DOMAIN` exists for that future case).
* The image notebook contains no held-out evaluation output and the text module ships no labelled benchmark, so no
  accuracy is claimed for them.
* The text module accepts pasted English text only; URL and document upload are not implemented.
* There is no multimodal fusion score, by design: no jointly trained fusion classifier exists.
* Jobs are in-process threads; for multi-server deployments replace `JobManager` with a task queue.
