"""Parity with the ORIGINAL notebooks: code cells are extracted from docs/reference_notebooks and
executed, then compared with the integrated implementation on identical weights and inputs.

* Image: notebook cells 4-7 and 11 (SRM, CBAM, DeepfakeDetector, transforms, Grad-CAM).
* Video: the notebook's standalone inference cell, run unmodified apart from its three path
  constants, in a separate process (its Keras layer registrations would clash with ours).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import BACKEND, write_video

NOTEBOOKS = BACKEND.parent / "docs" / "reference_notebooks"
pytestmark = pytest.mark.parity


def _cells(nb_name: str):
    nb = json.loads((NOTEBOOKS / nb_name).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _image_namespace():
    import io
    import random

    import matplotlib.cm as cm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.transforms as T
    from PIL import Image
    from torch.utils.data import Dataset
    from torchvision import models

    cfg = SimpleNamespace(IMG_SIZE=224, SRM_OUT_FEAT=256, DROPOUT1=0.4, DROPOUT2=0.3,
                          JPEG_PROB=0.5, BLUR_PROB=0.3, GRAY_PROB=0.02)
    ns = dict(torch=torch, nn=nn, F=F, T=T, models=models, np=np, Image=Image, io=io, random=random, cm=cm,
              Path=Path, Dataset=Dataset, cfg=cfg, DEVICE=torch.device("cpu"), USE_MULTI_GPU=False)
    code = _cells("deepfake_resnet50.ipynb")
    wanted = [c for c in code if any(m in c for m in ("CELL 3 : SRM MODULE", "CELL 4 : CBAM MODULE",
                                                      "CELL 5 : FULL MODEL", "CELL 6 : DATASET & TRANSFORMS",
                                                      "CELL 11 : GRAD-CAM"))]
    assert len(wanted) == 5, "expected notebook cells not found"
    for c in wanted:
        exec(compile(c, "<deepfake_resnet50.ipynb>", "exec"), ns)
    return ns


def test_image_matches_notebook_cells(image_checkpoint, tmp_path):
    import torch
    from PIL import Image

    from app.models.image_detector.detector import ImageDeepfakeDetector
    from app.models.image_detector.gradcam import overlay_gradcam

    ns = _image_namespace()
    nb_model = ns["DeepfakeDetector"](pretrained=False, srm_out=256, dropout1=0.4, dropout2=0.3)
    nb_model.load_state_dict(torch.load(image_checkpoint, map_location="cpu"))                                
    nb_model.eval()
    ours = ImageDeepfakeDetector(image_checkpoint, device="cpu", use_amp=False)
    assert set(nb_model.state_dict()) == set(ours.model.state_dict())

    rng = np.random.default_rng(5)
    for size in ((224, 224), (640, 360), (97, 131)):
        raw = Image.fromarray((rng.random((size[1], size[0], 3)) * 255).astype("uint8"))
        tensor = ns["get_val_transform"]()(raw).unsqueeze(0)
        with torch.no_grad():
            prob = torch.sigmoid(nb_model(tensor)).item()
        nb_cam = ns["GradCAM"](nb_model).generate(tensor)
        nb_overlay = ns["overlay_gradcam"](raw.copy().resize((224, 224)), nb_cam)

        pred = ours.predict(raw)
        assert pred.fake_probability == pytest.approx(prob, abs=1e-6)
        assert pred.label == ("FAKE" if prob >= 0.5 else "REAL")
        our_cam = ours.gradcam.generate(tensor, ours.device)
        assert np.allclose(our_cam, nb_cam, atol=1e-5)
        diff = np.abs(np.asarray(overlay_gradcam(pred.display_image, our_cam), dtype=int) - np.asarray(nb_overlay, dtype=int))
        assert diff.max() <= 1


_RUNNER = r'''
import json, os, sys, urllib.request
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import matplotlib; matplotlib.use("Agg")
def _no_download(*a, **k): raise OSError("download disabled for the parity test")
urllib.request.urlretrieve = _no_download          # forces the notebook's Haar fallback, like our side
code = open(sys.argv[1], encoding="utf-8").read()
ns = {"__name__": "__notebook__"}
exec(compile(code, "<video.ipynb standalone cell>", "exec"), ns)
boxes = [[(100, 80, 60, 60), (104, 82, 58, 61), None, (400, 300, 20, 20), (101, 79, 62, 60)], [None, None],
         [(10.5, 20.2, 30.1, 41.7)]]
out = {
    "draws": [list(map(int, d)) for d in ns["draws"]], "score": float(ns["score"]),
    "fprob": ns["fprob"].tolist(), "alpha": ns["alpha"].tolist(), "is_fake": bool(ns["is_fake"]),
    "threshold": float(ns["THRESHOLD"]), "params": int(ns["train_model"].count_params()),
    "face_found": bool(ns["face_found"]),
    "boxes": [ns["clip_face_square"](b, (480, 640), 1.5) for b in boxes],
}
json.dump(out, open(sys.argv[2], "w"))
'''


@pytest.mark.slow
def test_video_matches_notebook_standalone_cell(video_weights, tmp_path):
    from app.models.video_detector.detector import VideoDeepfakeDetector
    from app.models.video_detector.faces import FaceDetector, clip_face_square
    from app.models.video_detector.run_config import RECORDED_CONFIG, RECORDED_SELECTION, load_run_config

    cell = next(c for c in _cells("video.ipynb") if "WEIGHTS_PATH" in c and "RUN_JSON" in c)
    video = write_video(tmp_path / "clip.mp4", 140, size=(400, 300), fps=25)
    run_json = tmp_path / "E2_bigru_13963eb22982.json"
    run_json.write_text(json.dumps({"config": {**RECORDED_CONFIG, "frames_per_video": 16},
                                    "selection": RECORDED_SELECTION, "training": {"precision": "mixed_float16"}}))
    cell = re.sub(r'^VIDEO_PATH = .*$', f"VIDEO_PATH = {str(video)!r}", cell, count=1, flags=re.M)
    cell = re.sub(r'^WEIGHTS_PATH = .*$', f"WEIGHTS_PATH = {str(video_weights)!r}", cell, count=1, flags=re.M)
    cell = re.sub(r'^RUN_JSON = .*$', f"RUN_JSON = {str(run_json)!r}", cell, count=1, flags=re.M)
    (tmp_path / "cell.py").write_text(cell, encoding="utf-8")
    (tmp_path / "runner.py").write_text(_RUNNER, encoding="utf-8")
    env = {**os.environ, "MPLBACKEND": "Agg", "CUDA_VISIBLE_DEVICES": "-1"}
    subprocess.run([sys.executable, str(tmp_path / "runner.py"), str(tmp_path / "cell.py"), str(tmp_path / "nb.json")],
                   check=True, timeout=900, cwd=str(tmp_path), env=env)
    nb = json.loads((tmp_path / "nb.json").read_text())

    det = VideoDeepfakeDetector(video_weights, load_run_config(run_json), precision="float32",
                                face_detector=FaceDetector("haar"), enable_gradcam=False)
    a = det.analyze(video, rng_key=str(video))
    assert nb["params"] == det.parameter_count == 9_817_779
    assert a.clip_draws == nb["draws"]
    assert np.allclose(a.score.frame_probs, np.asarray(nb["fprob"]), atol=1e-5)
    assert np.allclose(a.score.alpha, np.asarray(nb["alpha"]), atol=1e-5)
    assert a.suspicion_score == pytest.approx(nb["score"], abs=1e-5)
    assert (a.label == "MANIPULATED") == nb["is_fake"] and a.threshold == nb["threshold"]
    assert a.face_found == nb["face_found"]
    for b, expected in zip([[(100, 80, 60, 60), (104, 82, 58, 61), None, (400, 300, 20, 20), (101, 79, 62, 60)],
                            [None, None], [(10.5, 20.2, 30.1, 41.7)]], nb["boxes"]):
        got = clip_face_square(b, (480, 640), 1.5)
        assert (list(got) if got else None) == (list(expected) if expected else None)
