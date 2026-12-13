"""Run configuration for the video detector.

The notebook's standalone inference cell reads ``<work>/metrics/E2_bigru_13963eb22982.json`` (the
experiment registry entry) to get the model config plus the validation-selected scorer,
threshold and temperature. Supply that file through ``VIDEO_RUN_CONFIG_PATH``.

If it is not supplied, the configuration of the recorded run is used. It was reconstructed from
the notebook's ``Config`` dataclass with ``PRESET="full"``, ``DOMAIN="face"`` on GPU, and it
reproduces the recorded config hash ``13963eb22982`` exactly (see ``config_hash``), so the
architecture built from it matches ``final.weights.h5``. The threshold in that fallback is the
printed value 0.691 (3 decimals); the JSON holds the unrounded value.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

RECORDED_CONFIG_HASH = "13963eb22982"
RECORDED_EXPERIMENT = "E2_bigru"
RECORDED_PARAMETER_COUNT = 9_817_779                                                          

                                                                            
RECORDED_CONFIG: Dict[str, Any] = {
    "aggregation": "mean", "aug_degrade_scale": 0.4, "augment": True, "aux_frame_head_weight": 0.3,
    "backbone": "EfficientNetV2B0", "balanced_sampling": True, "bidirectional": True,
    "bootstrap_resamples": 1000, "calibrate": True, "dataset_root": None, "domain": "face",
    "dropout": 0.3, "early_stopping_patience": 6, "embedding_dim": 512, "epochs_finetune": 25,
    "epochs_frozen": 1, "eval_clips_per_video": 5, "experiment_id": "E2_bigru",
    "face_crop_margin": 1.8, "face_crop_scale": 1.5, "finetune_learning_rate": 0.0001,
    "frame_dropout": 0.1, "frame_stride": 1, "frames_per_segment": 4, "global_batch_size": 16,
    "grad_clipnorm": 1.0, "holdout_generators": [], "image_size": 224, "io_workers": 0,
    "jit_compile": False, "jpeg_quality": 95, "label_smoothing": 0.05, "learning_rate": 0.001,
    "local_temporal_channels": 32, "max_test_videos": 500, "max_train_videos": 4000,
    "max_unreadable_fraction": 0.05, "max_val_videos": 500, "num_segments": 8, "preset": "full",
    "pretrained": True, "residual_channels": 32, "sampling_mode": "segment_snippet",
    "sbi_local_frac": 0.4, "sbi_prob": 0.25, "seed": 42, "shortcut_auc_threshold": 0.75,
    "shuffle_buffer": 256, "snippet_ms": 0.0, "split_salt": "dfdet-v1", "temporal_head": "gru",
    "temporal_units": 256, "tfrecord_dir": None, "topk_fraction": 0.25, "train_clips_per_video": 3,
    "train_pct": 70, "tta_flip": True, "unfreeze_last_n_layers": 10000, "use_attention_pooling": True,
    "use_delta_features": True, "use_face_branch": False, "use_face_crop": True,
    "use_local_temporal": True, "use_mid_block_tap": True, "use_residual_branch": False,
    "use_sbi": True, "use_std_pooling": True, "use_trajectory_geometry": False,
    "val_generators": [], "val_pct": 15, "videos_per_shard": 128, "warmup_epochs": 1,
    "weight_decay": 0.05, "work_dir": "/kaggle/working",
}
RECORDED_SELECTION = {"scorer": "frame_attn", "threshold": 0.691, "temperature": 1.0,
                      "selected_on": "validation"}
RECORDED_TRAINING_PRECISION = "mixed_float16"

                                                                                     
RECORDED_METRICS = {
    "in_domain": {
        "dataset": "FaceForensics++ (C23, Kaggle flat layout), identity-disjoint test split",
        "n": 436, "n_real": 186, "n_fake": 250, "scorer": "frame_attn", "threshold": 0.691,
        "roc_auc": 0.9400, "roc_auc_ci95": [0.9186, 0.9598], "f1": 0.8734, "accuracy": 0.8624,
        "balanced_accuracy": 0.8683, "eer": 0.1285, "log_loss": 0.3157,
    },
    "validation": {"n": 390, "roc_auc": 0.9356, "balanced_accuracy": 0.8656},
    "cross_dataset": {
        "dataset": "Celeb-DF (not seen in training)", "n": 500, "roc_auc": 0.7464,
        "roc_auc_ci95": [0.7043, 0.7886], "f1": 0.5931, "balanced_accuracy": 0.6680,
    },
}

                                                                                     
_STANDALONE_DEFAULTS = dict(pretrained=False, frame_dropout=0.0, gpu_augment=False, augment=False, seed=42,
                            aug_degrade_scale=0.4, use_residual_branch=False, use_trajectory_geometry=False)


def config_hash(cfg: Dict[str, Any]) -> str:
    """Same as the notebook's ``Config.config_hash`` (md5 of the sorted JSON, minus versions)."""
    d = {k: v for k, v in cfg.items() if k not in ("versions", "frames_per_video")}
    return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


@dataclass
class VideoRunConfig:
    config: Dict[str, Any]
    scorer: str
    threshold: float
    temperature: float
    training_precision: str
    source: str                                                           
    source_path: Optional[str] = None
    threshold_note: str = ""
    warnings: list = field(default_factory=list)

    @property
    def image_size(self) -> int:
        return int(self.config["image_size"])

    @property
    def frames_per_video(self) -> int:
        return int(self.config.get("frames_per_video")
                   or int(self.config["num_segments"]) * int(self.config["frames_per_segment"]))

    @property
    def clips_per_video(self) -> int:
        return int(self.config.get("eval_clips_per_video", 1))

    @property
    def domain(self) -> str:
        return str(self.config.get("domain", "face"))

    @property
    def hash(self) -> str:
        return config_hash(self.config)

    @property
    def matches_recorded_run(self) -> bool:
        return self.hash == RECORDED_CONFIG_HASH

    def build_namespace(self) -> SimpleNamespace:
        """``cfg = SimpleNamespace(**{**_DEFAULTS, **CFG, "pretrained": False})`` from the notebook."""
        ns = {**_STANDALONE_DEFAULTS, **self.config, "pretrained": False}
        ns.setdefault("frames_per_video", self.frames_per_video)
        return SimpleNamespace(**ns)

    def public_summary(self) -> Dict[str, Any]:
        c = self.config
        return {
            "source": self.source,
            "experiment_id": c.get("experiment_id"),
            "config_hash": self.hash,
            "matches_recorded_run": self.matches_recorded_run,
            "domain": self.domain,
            "backbone": c.get("backbone"),
            "temporal_head": ("Bi" if c.get("bidirectional") else "") + str(c.get("temporal_head", "")).upper(),
            "frames_per_clip": self.frames_per_video,
            "segments": c.get("num_segments"),
            "frames_per_segment": c.get("frames_per_segment"),
            "image_size": self.image_size,
            "clips_per_video": self.clips_per_video,
            "face_crop": bool(c.get("use_face_crop", True)),
            "tta_flip": bool(c.get("tta_flip", True)),
            "scorer": self.scorer,
            "threshold": self.threshold,
            "threshold_note": self.threshold_note,
            "temperature": self.temperature,
        }


def load_run_config(path: Optional[Path]) -> VideoRunConfig:
    if path is None:
        return VideoRunConfig(
            config=dict(RECORDED_CONFIG), scorer=RECORDED_SELECTION["scorer"],
            threshold=float(RECORDED_SELECTION["threshold"]), temperature=float(RECORDED_SELECTION["temperature"]),
            training_precision=RECORDED_TRAINING_PRECISION, source="embedded_recorded_run",
            threshold_note=("0.691 as printed by the notebook (3 decimals). Set VIDEO_RUN_CONFIG_PATH to the "
                            "run's registry JSON for the exact validation-selected value."),
        )
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"VIDEO_RUN_CONFIG_PATH does not exist: {path}")
    run = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(run, dict) or "config" not in run:
        raise ValueError("Run JSON has no 'config' section (expected the notebook's metrics/<experiment>.json).")
    cfg = dict(run["config"])
    sel = run.get("selection", {}) or {}
                                                                                
    out = VideoRunConfig(
        config=cfg, scorer=str(sel.get("scorer", "frame_median")),
        threshold=float(sel.get("threshold", 0.5)), temperature=float(sel.get("temperature", 1.0)),
        training_precision=str((run.get("training", {}) or {}).get("precision", "float32")),
        source="run_json", source_path=str(path),
        threshold_note="Validation-selected threshold read from the run JSON.",
    )
    if not out.matches_recorded_run:
        out.warnings.append(
            f"Run config hash {out.hash} differs from the recorded run {RECORDED_CONFIG_HASH}; the published "
            "evaluation results do not apply to this configuration."
        )
    return out
