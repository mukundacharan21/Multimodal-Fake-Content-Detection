"""Checkpoint loading and single-image inference for the ResNet50 + CBAM + SRM detector.

Inference reproduces notebook cell 12 ("INDEPENDENT TESTING CELL"):

* ``raw_image = Image.open(src).convert("RGB")``
* ``display_image = raw_image.copy().resize((224, 224))``
* ``tensor = get_val_transform()(raw_image).unsqueeze(0)``  (Resize 224x224, ToTensor, ImageNet norm)
* ``prob = sigmoid(model(tensor))``; ``FAKE if prob >= 0.5 else REAL``;
  ``confidence = prob if FAKE else 1 - prob``  (label convention 0 = REAL, 1 = FAKE)
* Grad-CAM on ``layer4`` blended at alpha 0.45 with the jet colour map.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torchvision.transforms as T
from PIL import Image

from .architecture import IMG_SIZE, DeepfakeDetector, build_inference_model
from .gradcam import GradCAM, colorize, overlay_gradcam

log = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
THRESHOLD = 0.5                                              
GRADCAM_ALPHA = 0.45                                         
MODEL_ID = "image-resnet50-cbam-srm"
MODEL_NAME = "ResNet50 + CBAM + SRM image deepfake detector"


def get_val_transform() -> T.Compose:
    """Notebook ``get_val_transform``."""
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CheckpointError(RuntimeError):
    pass


def extract_state_dict(obj: Any) -> "OrderedDict[str, torch.Tensor]":
    """Accept a raw state_dict (what the notebook saves) or a common wrapper dict, and strip
    ``module.`` prefixes left by ``nn.DataParallel`` (the notebook unwraps before saving, but
    checkpoints saved from a wrapped model would carry them)."""
    if isinstance(obj, torch.nn.Module):
        obj = obj.state_dict()
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict) or not obj:
        raise CheckpointError("Checkpoint does not contain a state_dict.")
    tensors = {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
    if not tensors:
        raise CheckpointError("Checkpoint state_dict contains no tensors.")
    if all(k.startswith("module.") for k in tensors):
        tensors = {k[len("module."):]: v for k, v in tensors.items()}
    return OrderedDict(tensors)


def resolve_device(pref: str) -> torch.device:
    pref = (pref or "auto").lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        log.warning("IMAGE_DEVICE=%s requested but CUDA is unavailable; using CPU", pref)
        return torch.device("cpu")
    return torch.device(pref)


@dataclass
class ImagePrediction:
    label: str
    fake_probability: float
    confidence: float
    logit: float
    threshold: float
    display_image: Image.Image                                               
    gradcam_overlay: Optional[Image.Image]
    gradcam_heatmap: Optional[Image.Image]
    gradcam_error: Optional[str] = None


class ImageDeepfakeDetector:
    """Loaded model + Grad-CAM hooks. Thread-safe: one inference at a time per instance."""

    def __init__(self, checkpoint_path: Path, device: str = "auto", use_amp: bool = True) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = resolve_device(device)
        self.use_amp = bool(use_amp)
        self._lock = threading.Lock()
        self.model: DeepfakeDetector = build_inference_model()
        self.load_report = self._load_checkpoint()
        self.model.to(self.device).eval()
        self.transform = get_val_transform()
        self.gradcam = GradCAM(self.model)
        self.self_check = self._verify_shapes()

                                                                          
    def _load_checkpoint(self) -> Dict[str, Any]:
        if not self.checkpoint_path.is_file():
            raise CheckpointError(f"Checkpoint file not found: {self.checkpoint_path}")
        try:
            obj = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=True)
        except Exception as exc:                                                              
            log.warning("weights_only load failed (%s); retrying with full unpickling of a local, "
                        "user-supplied checkpoint", type(exc).__name__)
            obj = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        state = extract_state_dict(obj)
        expected = self.model.state_dict()
        missing = [k for k in expected if k not in state]
        unexpected = [k for k in state if k not in expected]
        mismatched = [k for k in expected if k in state and tuple(state[k].shape) != tuple(expected[k].shape)]
        if missing or unexpected or mismatched:
            raise CheckpointError(
                "Checkpoint does not match the ResNet50+CBAM+SRM architecture "
                f"(missing {len(missing)}, unexpected {len(unexpected)}, shape mismatches {len(mismatched)}). "
                f"Examples: missing={missing[:3]} unexpected={unexpected[:3]} mismatched={mismatched[:3]}"
            )
        self.model.load_state_dict(state, strict=True)
        n_params = sum(p.numel() for p in self.model.parameters())
        return {"tensors": len(state), "parameters": int(n_params)}

    def _verify_shapes(self) -> Dict[str, Any]:
        """Forward a zero image and check the output contract: one logit per image."""
        with torch.no_grad():
            out = self.model(torch.zeros(2, 3, IMG_SIZE, IMG_SIZE, device=self.device))
        if tuple(out.shape) != (2,):
            raise CheckpointError(f"Unexpected output shape {tuple(out.shape)}; expected (batch,)")
        if not torch.isfinite(out).all():
            raise CheckpointError("Model produced non-finite outputs on a test input.")
        return {"output_shape": "(batch,)", "finite": True}

                                                                          
    def _autocast(self):
        enabled = self.use_amp and self.device.type == "cuda"
        return torch.autocast(device_type="cuda", enabled=enabled) if self.device.type == "cuda" \
            else torch.autocast(device_type="cpu", enabled=False)

    def predict(self, raw_image: Image.Image, with_gradcam: bool = True) -> ImagePrediction:
        raw_image = raw_image.convert("RGB")
        display_image = raw_image.copy().resize((IMG_SIZE, IMG_SIZE))
        tensor = self.transform(raw_image).unsqueeze(0)
        with self._lock:
            with torch.no_grad():
                with self._autocast():
                    logit_t = self.model(tensor.to(self.device))
                    prob = torch.sigmoid(logit_t).item()
            logit = float(logit_t.float().item())
            label = "FAKE" if prob >= THRESHOLD else "REAL"
            confidence = prob if prob >= THRESHOLD else 1.0 - prob

            overlay = heat = None
            cam_error = None
            if with_gradcam:
                try:
                    cam = self.gradcam.generate(tensor, self.device)
                    overlay = overlay_gradcam(display_image, cam, alpha=GRADCAM_ALPHA)
                    heat = colorize(cam)
                except Exception as exc:                                                
                    log.exception("Grad-CAM failed")
                    cam_error = f"Grad-CAM could not be generated: {type(exc).__name__}"
        return ImagePrediction(
            label=label, fake_probability=float(prob), confidence=float(confidence), logit=logit,
            threshold=THRESHOLD, display_image=display_image, gradcam_overlay=overlay,
            gradcam_heatmap=heat, gradcam_error=cam_error,
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "device": str(self.device),
            "amp": bool(self.use_amp and self.device.type == "cuda"),
            **self.load_report,
            **self.self_check,
        }


__all__ = ["ImageDeepfakeDetector", "ImagePrediction", "CheckpointError", "extract_state_dict",
           "get_val_transform", "THRESHOLD", "MODEL_ID", "MODEL_NAME"]
