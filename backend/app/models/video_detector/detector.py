"""Loading and end-to-end inference for the spatio-temporal video detector.

The flow is the notebook's standalone inference cell (cell 61), with ``predict_video`` (cell 57)
for the frame-level report and ``explain_video`` (cell 48) for optional Grad-CAM:

1. probe metadata; draw K=3 clips (clip 0 centred, clips 1..K-1 seeded random offsets)
2. decode all requested frames in one sequential pass; ONE face box per video; resize to 224
3. ``INFER.predict`` on [K,16,224,224,3] float32 in [0,255], plus horizontally flipped copies
   (flip-TTA), outputs averaged
4. score = mean over clips of ``frame_attn`` (validation-selected), compared with the threshold
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .decoding import DecodedClipFrames, decode_frames, probe_video
from .faces import FaceDetector
from .run_config import RECORDED_PARAMETER_COUNT, VideoRunConfig
from .sampling import FALLBACK_NAMES, eval_rng, video_clip_draws
from .scoring import ScoreResult, score_outputs, tta_average

log = logging.getLogger(__name__)

MODEL_ID = "video-effnetv2b0-bigru-attention"
MODEL_NAME = "EfficientNetV2B0 + BiGRU + attention spatio-temporal video detector"
NEAR_THRESHOLD_MARGIN = 0.10                                                                       

ProgressFn = Callable[[str, float, str], None]


class VideoModelError(RuntimeError):
    pass


def _configure_tensorflow_gpu() -> List[str]:
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)                                          
        except Exception:                                      
            pass
    return [g.name for g in gpus]


@dataclass
class VideoAnalysis:
    metadata: Dict[str, Any]
    label: str
    suspicion_score: float
    threshold: float
    scorer: str
    temperature: float
    clip_draws: List[List[int]]
    clip_flags: List[int]
    score: ScoreResult
    frames: np.ndarray                                        
    face_found: Optional[bool]
    face_box: Optional[List[int]]
    face_detector: Optional[str]
    missing_indices: List[int]
    context_frame_bgr: Optional[np.ndarray]
    near_threshold: bool
    gradcam: Dict[int, np.ndarray] = field(default_factory=dict)                                        
    gradcam_layer: Optional[str] = None
    gradcam_error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)


class VideoDeepfakeDetector:
    def __init__(self, weights_path: Path, run_config: VideoRunConfig, *, precision: str = "auto",
                 face_detector: Optional[FaceDetector] = None, enable_gradcam: bool = True) -> None:
        self.weights_path = Path(weights_path)
        self.rc = run_config
        self.face_detector = face_detector
        self._lock = threading.Lock()
        if not self.weights_path.is_file():
            raise VideoModelError(f"Weights file not found: {self.weights_path}")
        if self.rc.config.get("temporal_head", "gru") == "gru" and int(self.rc.frames_per_video) < 2:
            raise VideoModelError("temporal modelling needs frames_per_video >= 2")

        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import keras

        self.gpus = _configure_tensorflow_gpu()
        self.precision = self._select_precision(precision)
                                                                                                   
        keras.backend.clear_session()
        keras.mixed_precision.set_global_policy(self.precision)

        from .architecture import build_model, find_mid_block

        cfg = self.rc.build_namespace()
        t0 = time.time()
        self.train_model, self.infer, backbone = build_model(cfg)
        S, T = self.rc.image_size, self.rc.frames_per_video
                                                                                                
                                                                                            
        self.infer.predict(np.zeros((1, T, S, S, 3), "float32"), verbose=0)
        import warnings

        try:
                                                                                                         
                                                                                                        
                                   
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.train_model.load_weights(str(self.weights_path))
            bad = [str(w.message) for w in caught
                   if any(k in str(w.message).lower() for k in ("freshly-initialized", "skipping", "could not be loaded",
                                                                  "mismatch", "not loaded"))]
            if bad:
                raise VideoModelError(f"{len(bad)} weight group(s) were not loaded, e.g.: {bad[0][:240]}")
        except VideoModelError:
            raise
        except Exception as exc:                
            raise VideoModelError(
                f"final.weights.h5 does not match the architecture built from the run config "
                f"({type(exc).__name__}: {str(exc)[:300]})"
            ) from exc
        self.parameter_count = int(self.train_model.count_params())
        mid = find_mid_block(backbone, S)
        self.mid_block = mid.name if mid is not None else None
        self.load_seconds = round(time.time() - t0, 1)
        self.self_check = self._verify(T, S)
        self.gradcam_model = None
        self.gradcam_layer = None
        if enable_gradcam:
            self._build_gradcam()

                                                                          
    def _select_precision(self, pref: str) -> str:
        pref = (pref or "auto").lower()
        if pref != "auto":
            if pref.startswith("mixed") and not self.gpus:
                log.warning("VIDEO_PRECISION=%s requested without a GPU; using float32", pref)
                return "float32"
            return pref
        prec = self.rc.training_precision or "float32"
        if prec.startswith("mixed") and not self.gpus:                         
            prec = "float32"
        return prec

    def _verify(self, T: int, S: int) -> Dict[str, Any]:
        out = self.infer.predict(np.zeros((2, T, S, S, 3), "float32"), verbose=0)
        shapes = [tuple(np.asarray(o).shape) for o in out]
        if shapes != [(2, 1), (2, T), (2, T)]:
            raise VideoModelError(f"unexpected output shapes {shapes}; expected [(2,1),(2,{T}),(2,{T})]")
        alpha = np.asarray(out[2], dtype=np.float64)
        if not np.all(np.isfinite(alpha)) or not np.allclose(alpha.sum(1), 1.0, atol=1e-2):
            raise VideoModelError("attention weights do not form a distribution over frames")
        check = {"output_shapes": "video [B,1], frame [B,T], alpha [B,T]", "alpha_sums_to_one": True,
                 "parameter_count": self.parameter_count}
        if self.rc.matches_recorded_run:
            check["parameter_count_matches_recorded_run"] = self.parameter_count == RECORDED_PARAMETER_COUNT
            if self.parameter_count != RECORDED_PARAMETER_COUNT:
                raise VideoModelError(
                    f"parameter count {self.parameter_count:,} differs from the recorded run "
                    f"({RECORDED_PARAMETER_COUNT:,}); the architecture does not match the checkpoint")
        return check

    def _build_gradcam(self) -> None:
        """Notebook cell 48: Grad-CAM through the shared frame encoder and the auxiliary frame head."""
        try:
            import keras

            enc = self.train_model.get_layer("td_encoder").layer
            dense = self.train_model.get_layer("td_frame_head").layer
            conv_name = None
            for lyr in reversed(enc.layers):
                if lyr.name.startswith("tim_"):
                    continue
                try:
                    if len(lyr.output.shape) == 4 and lyr.output.shape[-1] is not None:
                        conv_name = lyr.name
                        break
                except Exception:                
                    continue
            if conv_name is None:
                return
            emb = enc.outputs[0] if isinstance(enc.outputs, (list, tuple)) else enc.outputs
            self.gradcam_model = keras.Model(enc.inputs, [enc.get_layer(conv_name).output, dense(emb)],
                                             name="gradcam_model")
            self.gradcam_layer = conv_name
        except Exception as exc:                
            log.warning("Grad-CAM model unavailable: %s", exc)
            self.gradcam_model = None

    def grad_cam(self, frame_rgb: np.ndarray) -> Optional[np.ndarray]:
        import cv2
        import tensorflow as tf

        if self.gradcam_model is None:
            return None
        x = tf.convert_to_tensor(frame_rgb[None].astype("float32"))
        with tf.GradientTape() as tape:
            conv, logit = self.gradcam_model(x, training=False)
            score = tf.reduce_sum(logit)
        grads = tape.gradient(score, conv)
        if grads is None:
            return None
        grads = tf.cast(grads, tf.float32)
        conv = tf.cast(conv, tf.float32)
        w = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.reduce_sum(conv * w[:, None, None, :], axis=-1)[0]
        cam = tf.nn.relu(cam).numpy().astype("float32")
        cam = (cam - cam.min()) / (cam.max() - cam.min()) if cam.max() > cam.min() else np.zeros_like(cam)
        return cv2.resize(cam, (frame_rgb.shape[1], frame_rgb.shape[0]))

                                                                          
    def describe(self) -> Dict[str, Any]:
        return {
            "precision": self.precision,
            "gpus": self.gpus,
            "parameter_count": self.parameter_count,
            "mid_block_tap": self.mid_block,
            "load_seconds": self.load_seconds,
            "gradcam_layer": self.gradcam_layer,
            **self.self_check,
        }

    def analyze(self, path: Path, *, rng_key: str, progress: Optional[ProgressFn] = None,
                gradcam_frames: int = 4) -> VideoAnalysis:
        def report(stage: str, pct: float, msg: str) -> None:
            if progress:
                progress(stage, pct, msg)

        cfg = self.rc.config
        S, T = self.rc.image_size, self.rc.frames_per_video
        timings: Dict[str, float] = {}
        warnings: List[str] = []

        t = time.time()
        report("metadata", 0.12, "Reading video metadata")
        meta = probe_video(path)
        timings["probe"] = round(time.time() - t, 2)

        report("sampling", 0.18, f"Sampling {self.rc.clips_per_video} clips x {T} frames")
        draws = video_clip_draws(meta["num_frames"], meta["fps"], cfg, eval_rng(rng_key))
        flat = [i for d, _ in draws for i in d]

        use_face = bool(cfg.get("use_face_crop", True))
        t = time.time()
        report("decoding", 0.25, "Decoding frames" + (" and locating the face" if use_face else ""))
        dec: DecodedClipFrames = decode_frames(
            path, flat, S, use_face_crop=use_face, face_crop_scale=float(cfg.get("face_crop_scale", 1.5)),
            num_segments=int(cfg["num_segments"]), detector=self.face_detector if use_face else None)
        timings["decode"] = round(time.time() - t, 2)
        clips = dec.frames.reshape(len(draws), T, S, S, 3)

        print("VIDEO SAMPLING DEBUG")
        print("Clips requested:", len(draws))
        print("Frames per clip:", T)
        print("Frames requested:", len(flat))
        print("Frames decoded:", len(dec.frames))
        print("Individual clip lengths:", [len(d) for d, _ in draws])

        with self._lock:
            t = time.time()
            report("inference", 0.45, "Running the spatio-temporal model")
            x = clips.astype("float32")
            out = self.infer.predict(x, batch_size=len(x), verbose=0)
            if cfg.get("tta_flip", True):
                report("inference", 0.6, "Running flip test-time augmentation")
                out_f = self.infer.predict(x[:, :, :, ::-1, :], batch_size=len(x), verbose=0)
                out = tta_average(out, out_f)
            timings["inference"] = round(time.time() - t, 2)
            vlog = np.asarray(out[0]).reshape(-1)
            alpha = np.asarray(out[2]) if len(out) > 2 else None
            sr = score_outputs(vlog, out[1], alpha, scorer=self.rc.scorer, temperature=self.rc.temperature,
                               topk_fraction=float(cfg.get("topk_fraction", 0.25)))

            cams: Dict[int, np.ndarray] = {}
            cam_err = None
            if self.gradcam_model is not None and gradcam_frames > 0:
                t = time.time()
                report("explain", 0.78, "Computing Grad-CAM for the most suspicious frames")
                order = np.argsort(sr.frame_probs[0])[::-1][:gradcam_frames]
                try:
                    for pos in order:
                        cam = self.grad_cam(clips[0, int(pos)])
                        if cam is not None:
                            cams[int(pos)] = cam
                except Exception as exc:                
                    log.exception("video Grad-CAM failed")
                    cam_err = f"Grad-CAM could not be generated: {type(exc).__name__}"
                timings["gradcam"] = round(time.time() - t, 2)

        score = sr.score
        label = "MANIPULATED" if score >= self.rc.threshold else "REAL"
        near = abs(score - self.rc.threshold) < NEAR_THRESHOLD_MARGIN
        flags = [int(f) for _, f in draws]

        if use_face and not dec.face_found:
            warnings.append("No face was detected, so the whole frame was used. The model was trained on face "
                            "crops and its accuracy is lower without one.")
        if flags[0] >= 3:
            warnings.append("Clip was padded because the video has too few frames (degenerate clip): low confidence.")
        elif any(f >= 3 for f in flags):
            warnings.append(f"{sum(1 for f in flags if f >= 3)} of {len(flags)} clips had to be padded (too few frames).")
        if any(0 < f < 3 for f in flags):
            warnings.append("The video is short, so the sampling fallback reduced the stride or the number of segments: "
                            + ", ".join(sorted({FALLBACK_NAMES[f] for f in flags if 0 < f < 3})) + ".")
        if dec.missing_indices:
            warnings.append(f"{len(dec.missing_indices)} sampled frame index(es) could not be decoded and were "
                            "replaced by the first decoded frame (notebook behaviour).")
        if near:
            warnings.append(f"The score is within {NEAR_THRESHOLD_MARGIN:.2f} of the threshold: treat this result as uncertain.")
        if use_face and self.face_detector is not None and self.face_detector.kind == "haar":
            warnings.append("The Haar face detector was used; training used YuNet, so face crops can differ slightly.")
        if meta.get("frame_count_estimated"):
            warnings.append("The container did not report a frame count; it was counted by decoding.")

        return VideoAnalysis(
            metadata=meta, label=label, suspicion_score=float(score), threshold=float(self.rc.threshold),
            scorer=self.rc.scorer, temperature=float(self.rc.temperature),
            clip_draws=[list(map(int, d)) for d, _ in draws], clip_flags=flags, score=sr, frames=clips,
            face_found=dec.face_found if use_face else None,
            face_box=list(map(int, dec.face_box)) if dec.face_box else None,
            face_detector=(self.face_detector.kind if (use_face and self.face_detector) else None),
            missing_indices=dec.missing_indices, context_frame_bgr=dec.context_frame_bgr,
            near_threshold=near, gradcam=cams, gradcam_layer=self.gradcam_layer, gradcam_error=cam_err,
            warnings=warnings, timings=timings,
        )
