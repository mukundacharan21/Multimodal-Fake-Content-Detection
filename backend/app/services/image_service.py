"""Image deepfake detection service (PyTorch). Wraps ``app.models.image_detector``."""

from __future__ import annotations

import hashlib
import importlib.util
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from ..core.config import AppSettings
from ..core.errors import CorruptedFileError, InvalidInputError, UnsupportedMediaError
from ..utils.artifacts import save_image
from ..utils.files import IMAGE_FORMATS, StoredUpload
from .model_state import LazyModel

log = logging.getLogger(__name__)

MODEL_ID = "image-resnet50-cbam-srm"
MODEL_NAME = "ResNet50 + CBAM + SRM image deepfake detector"
ARCHITECTURE = ("RGB 224x224 -> ResNet50 -> CBAM -> GAP (2048) || SRM high-pass filters -> SRM CNN (256) "
                "-> concat (2304) -> LayerNorm -> Dropout -> FC 512 -> GELU -> LayerNorm -> Dropout -> FC 1 -> sigmoid")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ImageService:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.checkpoint = settings.resolve_path(settings.image_model_path)
        self.checkpoint_sha256: Optional[str] = None
        self.model = LazyModel("Image deepfake detector", self._load, self._precheck)

                                                                          
    def _precheck(self) -> Optional[Tuple[str, str]]:
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
            return "dependency_missing", "PyTorch / torchvision are not installed (pip install -r requirements.txt)."
        if self.checkpoint is None:
            return "missing_checkpoint", ("IMAGE_MODEL_PATH is not set. Point it to the trained best_model.pth "
                                          "from deepfake_resnet50.ipynb.")
        if not self.checkpoint.is_file():
            return "missing_checkpoint", f"Checkpoint not found at {self.checkpoint}."
        return None

    def _load(self):
        from ..models.image_detector.detector import ImageDeepfakeDetector

        det = ImageDeepfakeDetector(self.checkpoint, device=self.settings.image_device,
                                    use_amp=self.settings.image_use_amp)
        self.checkpoint_sha256 = _file_sha256(self.checkpoint)
        return det

    def model_info(self) -> Dict[str, Any]:
        det = self.model.loaded
        version = "unloaded"
        if self.checkpoint is not None:
            version = self.checkpoint.name + (f"@sha256:{self.checkpoint_sha256[:12]}" if self.checkpoint_sha256 else "")
        return {"id": MODEL_ID, "name": MODEL_NAME, "version": version, "framework": "PyTorch",
                "details": {"architecture": ARCHITECTURE, "label_convention": "0 = REAL, 1 = FAKE",
                            "threshold": 0.5, **(det.describe() if det else {})}}

    def status(self) -> Dict[str, Any]:
        info = self.model.info()
        return {
            "modality": "image", **info, "model_id": MODEL_ID, "name": MODEL_NAME, "framework": "PyTorch",
            "checkpoint_path": str(self.checkpoint) if self.checkpoint else None,
            "checkpoint_exists": bool(self.checkpoint and self.checkpoint.is_file()),
            "required_files": ["best_model.pth (state_dict saved by deepfake_resnet50.ipynb)"],
            "env_vars": ["IMAGE_MODEL_PATH", "IMAGE_DEVICE", "IMAGE_USE_AMP"],
            "details": self.model_info()["details"],
        }

                                                                          
    def validate(self, upload: StoredUpload) -> Tuple[Image.Image, Dict[str, Any], list]:
        """Open the file with PIL (content-based check), enforce formats and pixel limits."""
        warnings = []
        Image.MAX_IMAGE_PIXELS = self.settings.max_image_pixels
        try:
            with Image.open(upload.path) as probe:
                fmt = probe.format
                probe.verify()
            img = Image.open(upload.path)
            img.load()
        except Image.DecompressionBombError:
            raise InvalidInputError("The image has too many pixels to process safely.")
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise CorruptedFileError(f"The file is not a readable image ({type(exc).__name__}).")
        if fmt not in IMAGE_FORMATS:
            raise UnsupportedMediaError(
                f"Unsupported image format '{fmt}'. Supported: JPEG, PNG, WEBP, BMP.")
        if getattr(img, "is_animated", False) and getattr(img, "n_frames", 1) > 1:
            img.seek(0)
            warnings.append("Animated image: only the first frame was analysed.")
        w, h = img.size
        if w < 16 or h < 16:
            raise InvalidInputError("The image is too small to analyse (minimum 16x16 pixels).")
        try:
            orientation = img.getexif().get(0x0112, 1)
        except Exception:                
            orientation = 1
        if orientation not in (None, 1):
            warnings.append("The image carries an EXIF rotation flag. Like the original notebook, the model "
                            "analysed the pixels in their stored orientation.")
        meta = {"filename": upload.original_name, "format": fmt, "mime_type": IMAGE_FORMATS[fmt][1],
                "width": w, "height": h, "mode": img.mode, "size_bytes": upload.size_bytes,
                "sha256": upload.sha256, "exif_orientation": orientation}
        return img, meta, warnings

    def analyze(self, analysis_id: str, img: Image.Image) -> Tuple[Dict[str, Any], List[str]]:
        det = self.model.get()
        pred = det.predict(img, with_gradcam=True)

                                                                                                    
                                                                                            
        preview = img.convert("RGB")
        preview.thumbnail((1280, 1280))
        urls = {
            "original": save_image(preview, analysis_id, "original.jpg"),
            "model_input": save_image(pred.display_image, analysis_id, "model_input.png"),
        }
        if pred.gradcam_overlay is not None:
            urls["gradcam_overlay"] = save_image(pred.gradcam_overlay, analysis_id, "gradcam_overlay.png")
            urls["gradcam_heatmap"] = save_image(pred.gradcam_heatmap, analysis_id, "gradcam_heatmap.png")

        warnings = []
        if pred.gradcam_error:
            warnings.append(pred.gradcam_error)
        margin = abs(pred.fake_probability - pred.threshold)
        if margin < 0.10:
            warnings.append("The fake probability is close to the 0.5 threshold; treat this result as uncertain.")

        result = {
            "label": pred.label,
            "fake_probability": round(pred.fake_probability, 6),
            "real_probability": round(1.0 - pred.fake_probability, 6),
            "confidence": round(pred.confidence, 6),
            "logit": round(pred.logit, 6),
            "threshold": pred.threshold,
            "decision_rule": "FAKE if sigmoid(logit) >= 0.5, otherwise REAL (0 = REAL, 1 = FAKE)",
            "images": urls,
            "preprocessing": {
                "resize": "224x224 (torchvision Resize, bilinear)",
                "normalization": "ImageNet mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]",
                "color": "RGB",
            },
            "gradcam": {
                "available": pred.gradcam_overlay is not None,
                "target_layer": "backbone.layer4 (last ResNet50 stage)",
                "target": "the model's single output logit (FAKE direction)",
                "colormap": "jet", "overlay_alpha": 0.45,
                "explanation": ("Grad-CAM weights the layer4 activation maps by the gradient of the fake logit. "
                                "Warm regions are where the model's features most increased its fake score for "
                                "this image. It shows what influenced this model, not proof of where or how an "
                                "image was manipulated, and it does not cover the separate SRM noise branch."),
            },
        }
        return result, warnings
