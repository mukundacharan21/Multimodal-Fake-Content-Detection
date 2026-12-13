"""Shared fixtures. No test uses the network, real API keys or paid credits.

Checkpoints used here are generated on the fly with random weights in the ORIGINAL architectures.
They exercise loading, shapes, plumbing and API behaviour; they say nothing about accuracy.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional

import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

_SECRET_VARS = ("TAVILY_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "GEMINI_MODEL", "OPENAI_MODEL",
                "ACTIVE_LLM_PROVIDER", "IMAGE_MODEL_PATH", "VIDEO_MODEL_PATH", "VIDEO_RUN_CONFIG_PATH")


@pytest.fixture(scope="session")
def image_checkpoint(tmp_path_factory) -> Path:
    import torch

    from app.models.image_detector.architecture import build_inference_model

    torch.manual_seed(1234)
    p = tmp_path_factory.mktemp("ckpt") / "best_model.pth"
    torch.save(build_inference_model().state_dict(), p)                                             
    return p


@pytest.fixture(scope="session")
def video_weights(tmp_path_factory) -> Path:
    """final.weights.h5 with random weights, saved from the notebook architecture (built in a subprocess so
    Keras global state in the test process stays clean)."""
    import subprocess

    p = tmp_path_factory.mktemp("ckpt") / "final.weights.h5"
    code = (
        "import os,sys; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'; sys.path.insert(0, %r)\n"
        "import numpy as np, keras, tensorflow as tf\n"
        "keras.utils.set_random_seed(7)\n"
        "keras.mixed_precision.set_global_policy('float32')\n"
        "from app.models.video_detector.run_config import load_run_config\n"
        "from app.models.video_detector.architecture import build_model\n"
        "tm, inf, _ = build_model(load_run_config(None).build_namespace())\n"
        "inf.predict(np.zeros((1,16,224,224,3),'float32'), verbose=0)\n"
        "tm.save_weights(%r)\n"
    ) % (str(BACKEND), str(p))
    subprocess.run([sys.executable, "-c", code], check=True, timeout=600)
    return p


def write_video(path: Path, n_frames: int = 90, size=(320, 240), fps: float = 25.0, face: bool = True) -> Path:
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n_frames):
        f = np.full((size[1], size[0], 3), 50, np.uint8)
        if face:
            cv2.circle(f, (size[0] // 2 + int(15 * np.sin(i / 4)), size[1] // 2), min(size) // 5, (190, 170, 150), -1)
        cv2.putText(f, str(i), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        w.write(f)
    w.release()
    return path


def write_image(path: Path, fmt: str = "JPEG", size=(300, 240), seed: int = 0) -> Path:
    from PIL import Image

    rng = np.random.default_rng(seed)
    Image.fromarray((rng.random((size[1], size[0], 3)) * 255).astype("uint8")).save(path, format=fmt)
    return path


@contextmanager
def make_client(tmp_path: Path, env: Optional[Dict[str, str]] = None) -> Iterator:
    """A TestClient over a freshly created app with isolated storage and the given environment."""
    from fastapi.testclient import TestClient

    from app.core.config import reset_settings_cache

    saved = {k: os.environ.get(k) for k in set(_SECRET_VARS) | set((env or {}).keys()) |
             {"DATA_DIR", "UPLOAD_DIR", "SERVE_FRONTEND", "VIDEO_FACE_DETECTOR", "VIDEO_YUNET_AUTO_DOWNLOAD"}}
    for k in _SECRET_VARS:
        os.environ.pop(k, None)
    os.environ.update({"DATA_DIR": str(tmp_path / "data"), "UPLOAD_DIR": str(tmp_path / "uploads"),
                       "SERVE_FRONTEND": "false", "VIDEO_FACE_DETECTOR": "haar",
                       "VIDEO_YUNET_AUTO_DOWNLOAD": "false"})
    os.environ.update(env or {})
    reset_settings_cache()
    from app.main import create_app

    try:
        with TestClient(create_app()) as client:
            yield client
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        reset_settings_cache()


def wait_for_job(client, job_id: str, timeout: float = 300.0) -> dict:
    import time

    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(f"/api/v1/jobs/{job_id}")
        assert r.status_code == 200, r.text
        body = r.json()
        if body["status"] in ("completed", "completed_with_limitations", "failed"):
            return body
        time.sleep(0.5)
    raise AssertionError("job did not finish in time")


FAKE_KEYS = {
    "ACTIVE_LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "AIzaFAKEFAKEFAKEFAKEFAKEFAKE1234",
    "GEMINI_MODEL": "test-model", "TAVILY_API_KEY": "tvly-FAKEFAKEFAKE1234",
}
