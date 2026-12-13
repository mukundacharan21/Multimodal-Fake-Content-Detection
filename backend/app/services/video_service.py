"""Video deepfake detection service (TensorFlow / Keras). Wraps ``app.models.video_detector``."""

from __future__ import annotations

import hashlib
import importlib.util
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ..core.config import AppSettings
from ..core.errors import CorruptedFileError, ModelUnavailableError, UnsupportedMediaError
from ..utils.artifacts import save_image
from ..utils.files import VIDEO_MIME, StoredUpload, sniff_video_container
from .model_state import LazyModel

log = logging.getLogger(__name__)

MODEL_ID = "video-effnetv2b0-bigru-attention"
MODEL_NAME = "EfficientNetV2B0 + BiGRU + attention spatio-temporal video detector"
ARCHITECTURE = ("16 frames (4 segments x 4 consecutive) per clip, 3 clips -> EfficientNetV2B0 per frame "
                "(GAP + spatial std + mid-block GAP -> Dense 512 -> LayerNorm) -> [e, delta e, local temporal "
                "inconsistency] -> BiGRU(256) -> attention pooling -> video logit; auxiliary per-frame head")

ProgressFn = Callable[[str, float, str], None]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class VideoService:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.weights = settings.resolve_path(settings.video_model_path)
        self.run_config_path = settings.resolve_path(settings.video_run_config_path)
        self.weights_sha256: Optional[str] = None
        self._run_config = None
        self._run_config_error: Optional[str] = None
        self.model = LazyModel("Video deepfake detector", self._load, self._precheck)

                                                                          
    def run_config(self):
        if self._run_config is None and self._run_config_error is None:
            from ..models.video_detector.run_config import load_run_config

            try:
                self._run_config = load_run_config(self.run_config_path)
            except Exception as exc:                
                self._run_config_error = f"{type(exc).__name__}: {exc}"
        return self._run_config

    def _precheck(self) -> Optional[Tuple[str, str]]:
        for mod, pip in (("tensorflow", "tensorflow"), ("keras", "keras"), ("cv2", "opencv-python-headless<5")):
            if importlib.util.find_spec(mod) is None:
                return "dependency_missing", f"Python package '{pip}' is not installed (pip install -r requirements.txt)."
        if self.weights is None:
            return "missing_checkpoint", ("VIDEO_MODEL_PATH is not set. Point it to final.weights.h5 saved by "
                                          "video.ipynb (and VIDEO_RUN_CONFIG_PATH to its metrics JSON).")
        if not self.weights.is_file():
            return "missing_checkpoint", f"Weights file not found at {self.weights}."
        rc = self.run_config()
        if rc is None:
            return "not_configured", f"The run configuration could not be read: {self._run_config_error}"
        if rc.domain != "face" and not self.settings.allow_experimental_video_domain:
            return "not_configured", (f"The run config uses domain '{rc.domain}'. Only the validated face-manipulation "
                                      "configuration is enabled; set ALLOW_EXPERIMENTAL_VIDEO_DOMAIN=true to load "
                                      "an unvalidated general-video checkpoint.")
        return None

    def _load(self):
        from ..models.video_detector.detector import VideoDeepfakeDetector
        from ..models.video_detector.faces import FaceDetector

        rc = self.run_config()
        fd = None
        if rc.config.get("use_face_crop", True):
            fd = FaceDetector(self.settings.video_face_detector,
                              self.settings.resolve_path(self.settings.video_yunet_path),
                              self.settings.video_yunet_auto_download, cache_dir=self.settings.data_dir / "models")
            fd.resolve()
        det = VideoDeepfakeDetector(self.weights, rc, precision=self.settings.video_precision,
                                    face_detector=fd, enable_gradcam=self.settings.video_gradcam)
        self.weights_sha256 = _sha256(self.weights)
        return det

    def model_info(self) -> Dict[str, Any]:
        det = self.model.loaded
        rc = self.run_config()
        version = "unloaded"
        if self.weights is not None:
            version = self.weights.name + (f"@sha256:{self.weights_sha256[:12]}" if self.weights_sha256 else "")
        details: Dict[str, Any] = {"architecture": ARCHITECTURE}
        if rc is not None:
            details["run_config"] = rc.public_summary()
        if det is not None:
            details.update(det.describe())
            if det.face_detector is not None:
                details["face_detector"] = det.face_detector.kind
        return {"id": MODEL_ID, "name": MODEL_NAME, "version": version, "framework": "TensorFlow / Keras",
                "details": details}

    def status(self) -> Dict[str, Any]:
        from ..models.video_detector.run_config import RECORDED_METRICS

        info = self.model.info()
        rc = self.run_config()
        return {
            "modality": "video", **info, "model_id": MODEL_ID, "name": MODEL_NAME, "framework": "TensorFlow / Keras",
            "checkpoint_path": str(self.weights) if self.weights else None,
            "checkpoint_exists": bool(self.weights and self.weights.is_file()),
            "run_config_path": str(self.run_config_path) if self.run_config_path else None,
            "run_config_source": rc.source if rc else None,
            "run_config_warnings": (rc.warnings if rc else []) + ([self._run_config_error] if self._run_config_error else []),
            "required_files": ["final.weights.h5 (saved by video.ipynb)",
                               "metrics/E2_bigru_13963eb22982.json (recommended: exact threshold and config)"],
            "env_vars": ["VIDEO_MODEL_PATH", "VIDEO_RUN_CONFIG_PATH", "VIDEO_PRECISION", "VIDEO_FACE_DETECTOR",
                         "VIDEO_YUNET_PATH", "VIDEO_YUNET_AUTO_DOWNLOAD", "VIDEO_GRADCAM"],
            "enabled_domain": "face",
            "experimental_general_mode": ("Not enabled. The notebook's general AI-generated-video mode needs its own "
                                          "trained checkpoint and validation."),
            "recorded_metrics": RECORDED_METRICS,
            "details": self.model_info()["details"],
        }

                                                                          
    def validate(self, upload: StoredUpload) -> Dict[str, Any]:
        """Container magic bytes + a real decode of the first frame and the metadata."""
        kind = sniff_video_container(upload.path)
        if kind is None:
            raise UnsupportedMediaError("The file is not a recognised video container (MP4, MOV, AVI, MKV, WEBM).")
        from ..models.video_detector.decoding import VideoDecodeError, probe_video

        try:
            meta = probe_video(upload.path)
        except VideoDecodeError as exc:
            raise CorruptedFileError(str(exc))
        meta.update({"filename": upload.original_name, "container": kind, "mime_type": VIDEO_MIME.get(kind),
                     "sha256": upload.sha256})
        return meta

    def analyze(self, analysis_id: str, path: Path, sha256: str, progress: ProgressFn) -> Tuple[Dict[str, Any], List[str], List[str]]:
        progress("loading_model", 6, "Loading the video model" if self.model.loaded is None else "Model ready")
        det = self.model.get()

        def p(stage: str, frac: float, msg: str) -> None:
            progress(stage, 8 + frac * 80, msg)

        from ..models.video_detector.decoding import VideoDecodeError

        try:
                                                                                       
                                                                                               
            a = det.analyze(path, rng_key=sha256, progress=p, gradcam_frames=self.settings.video_gradcam_frames)
        except VideoDecodeError as exc:
            raise CorruptedFileError(f"The video could not be decoded: {exc}")

        progress("artifacts", 90, "Saving sampled frames and explanations")
        result = self._build_result(analysis_id, a, det)
        limitations = [
            "This is a suspicion score, not proof of manipulation. A high score means the video is anomalous in ways "
            "correlated with face manipulation in the training data.",
            "Trained on FaceForensics++ (C23) face manipulations. Recorded test ROC-AUC 0.940 in that domain, but "
            "0.746 on Celeb-DF, so accuracy on unrelated videos is lower and not guaranteed.",
            "Only 3 clips of 16 frames (about 2 seconds of footage at 25 fps) are analysed, not the whole video.",
            "Not designed or validated for fully AI-generated (text-to-video) content.",
        ]
        return result, a.warnings, limitations

                                                                          
    def _build_result(self, analysis_id: str, a, det) -> Dict[str, Any]:
        from ..models.video_detector.sampling import FALLBACK_NAMES

        fps = float(a.metadata.get("fps") or 25.0)
        K, T = a.frames.shape[0], a.frames.shape[1]
        sr = a.score

        clips = []
        gallery = []
        for k in range(K):
            frames_k = []
            for t in range(T):
                name = f"clip{k}_frame{t:02d}.jpg"
                url = save_image(Image.fromarray(a.frames[k, t]), analysis_id, name, quality=88)
                idx = int(a.clip_draws[k][t])
                item = {"clip": k, "position": t, "frame_index": idx, "time_seconds": round(idx / fps, 3),
                        "p_fake": round(float(sr.frame_probs[k, t]), 6), "attention": round(float(sr.alpha[k, t]), 6),
                        "segment": t // max(1, det.rc.config.get("frames_per_segment", 4)), "image_url": url}
                frames_k.append(item)
                gallery.append(item)
            clips.append({
                "clip_index": k,
                "role": "centred (deterministic)" if k == 0 else "seeded random offsets",
                "frame_indices": a.clip_draws[k],
                "frame_times": [round(i / fps, 3) for i in a.clip_draws[k]],
                "frame_probabilities": [round(float(x), 6) for x in sr.frame_probs[k]],
                "attention_weights": [round(float(x), 6) for x in sr.alpha[k]],
                "video_logit": round(float(sr.video_logits[k]), 6),
                "scores": {name: round(float(v[k]), 6) for name, v in sr.per_clip.items()},
                "fallback_flag": a.clip_flags[k],
                "fallback": FALLBACK_NAMES.get(a.clip_flags[k], "unknown"),
                "degenerate": a.clip_flags[k] >= 3,
                "frames": frames_k,
            })

                                                                                    
        fprob0, alpha0 = sr.frame_probs[0], sr.alpha[0]
        order = np.argsort(fprob0)[::-1]
        top = []
        for rank, i in enumerate(order[:4]):
            i = int(i)
            entry = {"rank": rank + 1, "position": i, "frame_index": int(a.clip_draws[0][i]),
                     "time_seconds": round(a.clip_draws[0][i] / fps, 3), "p_fake": round(float(fprob0[i]), 6),
                     "attention": round(float(alpha0[i]), 6), "image_url": clips[0]["frames"][i]["image_url"]}
            if i in a.gradcam:
                cam = a.gradcam[i]
                entry["gradcam_url"] = save_image(_overlay(a.frames[0, i], cam), analysis_id, f"gradcam_clip0_frame{i:02d}.png")
            top.append(entry)

        face_preview = None
        if a.context_frame_bgr is not None:
            face_preview = save_image(_context_preview(a.context_frame_bgr, a.face_box), analysis_id, "context_frame.jpg")

        return {
            "label": a.label,
            "suspicion_score": round(a.suspicion_score, 6),
            "threshold": a.threshold,
            "threshold_note": det.rc.threshold_note,
            "decision_rule": f"MANIPULATED if mean over clips of {a.scorer} >= threshold, otherwise REAL",
            "scorer": a.scorer,
            "scorer_description": "sum over the clip's frames of attention weight x per-frame P(fake), averaged over clips"
            if a.scorer == "frame_attn" else a.scorer,
            "temperature": a.temperature,
            "near_threshold": a.near_threshold,
            "margin": round(abs(a.suspicion_score - a.threshold), 6),
            "clips_evaluated": K,
            "frames_per_clip": T,
            "frames_analysed": int(K * T),
            "unique_frames_decoded": int(len({i for d in a.clip_draws for i in d})),
            "tta_flip": bool(det.rc.config.get("tta_flip", True)),
            "per_clip_scores": [round(float(x), 6) for x in sr.per_clip[a.scorer]],
            "all_scorers_per_clip": {k: [round(float(x), 6) for x in v] for k, v in sr.per_clip.items()},
            "primary_clip": {
                "clip_index": 0,
                "sampled_frame_indices": a.clip_draws[0],
                "frame_probabilities": clips[0]["frame_probabilities"],
                "attention_weights": clips[0]["attention_weights"],
                "uniform_attention": round(1.0 / T, 6),
            },
            "most_suspicious_frames": top,
            "clips": clips,
            "degenerate_clip": a.clip_flags[0] >= 3,
            "video": {k: a.metadata.get(k) for k in ("fps", "num_frames", "width", "height", "duration", "codec",
                                                       "fps_reported", "frame_count_estimated")},
            "face": {"crop_used": a.face_found is not None, "found": a.face_found, "box": a.face_box,
                     "detector": a.face_detector, "context_preview_url": face_preview,
                     "crop_scale": det.rc.config.get("face_crop_scale")},
            "explainability": {
                "temporal_attention": ("Attention weights alpha_t come from the attention-pooling layer over the BiGRU "
                                       "outputs. They show how much each sampled frame contributed to the clip "
                                       "embedding (they sum to 1 per clip). They are temporal weights, not a heatmap."),
                "frame_probabilities": "Per-frame P(fake) from the auxiliary frame head that shares the frame encoder.",
                "gradcam": {
                    "available": bool(a.gradcam),
                    "layer": a.gradcam_layer,
                    "target": "auxiliary per-frame head logit",
                    "error": a.gradcam_error,
                    "explanation": ("Grad-CAM heatmaps on the most suspicious frames show spatial regions influential "
                                    "to the frame head of this model. They are separate from temporal attention and "
                                    "are not proof of a specific manipulation."),
                },
            },
            "run_config": det.rc.public_summary(),
            "timings_seconds": a.timings,
        }


def _overlay(frame_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    import matplotlib.cm as cm

    heat = (cm.jet(cam)[:, :, :3] * 255).astype(np.uint8)
    base = Image.fromarray(frame_rgb).convert("RGB")
    return Image.blend(base, Image.fromarray(heat).resize(base.size), alpha)


def _context_preview(frame_bgr: np.ndarray, box) -> Image.Image:
    import cv2

    img = frame_bgr.copy()
    if box:
        x, y, w, h = box
        t = max(2, int(round(min(img.shape[:2]) / 200)))
        cv2.rectangle(img, (x, y), (x + w, y + h), (64, 220, 120), t)
    rgb = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    rgb.thumbnail((960, 960))
    return rgb


def ensure_available(service: VideoService) -> None:
    state, message = service.model.availability()
    if state not in ("ready", "not_loaded", "loading"):
        raise ModelUnavailableError(f"Video deepfake detector is unavailable: {message}", details={"state": state})
