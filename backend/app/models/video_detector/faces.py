"""Face detection and the single per-clip face crop used by the face-domain model.

Same logic as the notebook: YuNet (``face_detection_yunet_2023mar.onnx``) when available, the
Haar cascade that ships with OpenCV otherwise. Training used YuNet whenever it could download it,
so a Haar fallback is reported as a warning in each result.
"""

from __future__ import annotations

import logging
import threading
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")

Box = Tuple[float, float, float, float]


class FaceDetector:
    """One detector configuration; per-thread detector instances (YuNet's setInputSize is stateful)."""

    def __init__(self, preference: str = "auto", yunet_path: Optional[Path] = None,
                 auto_download: bool = True, cache_dir: Optional[Path] = None) -> None:
        self.preference = (preference or "auto").lower()
        self.cache_dir = Path(cache_dir) if cache_dir else Path(".")
        self.yunet_path = Path(yunet_path) if yunet_path else self.cache_dir / "yunet_2023mar.onnx"
        self.auto_download = auto_download
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._resolved: Optional[str] = None
        self.note: Optional[str] = None

                                                                          
    def _ensure_yunet(self) -> Optional[str]:
        if not hasattr(cv2, "FaceDetectorYN"):
            self.note = "This OpenCV build has no FaceDetectorYN; using the Haar cascade."
            return None
        p = self.yunet_path
        if p.exists() and p.stat().st_size > 100_000:
            return str(p)
        if not self.auto_download:
            self.note = f"YuNet model not found at {p} and auto-download is disabled; using the Haar cascade."
            return None
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".part")
            urllib.request.urlretrieve(YUNET_URL, str(tmp))
            if tmp.stat().st_size > 100_000:
                tmp.replace(p)
                return str(p)
            tmp.unlink(missing_ok=True)
        except Exception as exc:                
            log.warning("YuNet download failed: %s", type(exc).__name__)
        self.note = "YuNet face model could not be downloaded; using the Haar cascade."
        return None

    def resolve(self) -> str:
        """Decide once which detector kind is used: 'yunet' or 'haar'."""
        with self._lock:
            if self._resolved:
                return self._resolved
            if self.preference == "haar":
                self._resolved = "haar"
            else:
                path = self._ensure_yunet()
                if path is None and self.preference == "yunet":
                    raise RuntimeError(self.note or "YuNet face detector unavailable")
                self._resolved = "yunet" if path else "haar"
            return self._resolved

    def _get(self) -> Dict:
        d = getattr(self._tls, "det", None)
        if d is not None:
            return d
        kind = self.resolve()
        if kind == "yunet":
            d = {"kind": "yunet",
                 "obj": cv2.FaceDetectorYN.create(str(self.yunet_path), "", (320, 320), 0.6, 0.3, 5000)}
        else:
            if not hasattr(cv2, "CascadeClassifier"):
                raise RuntimeError("This OpenCV build has no Haar cascade support (OpenCV 5 moved it out); "
                                   "install opencv-python-headless<5 or provide the YuNet model.")
            d = {"kind": "haar",
                 "obj": cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")}
        self._tls.det = d
        return d

    @property
    def kind(self) -> str:
        return self.resolve()

                                                                          
    def detect_face_box(self, frame_bgr: np.ndarray, det_width: int = 640) -> Optional[Box]:
        """Largest face as (x, y, w, h) in ORIGINAL pixel coordinates, or None."""
        h, w = frame_bgr.shape[:2]
        sc = det_width / float(w) if w > det_width else 1.0
        small = cv2.resize(frame_bgr, (int(round(w * sc)), int(round(h * sc)))) if sc != 1.0 else frame_bgr
        d, boxes = self._get(), []
        if d["kind"] == "yunet":
            d["obj"].setInputSize((small.shape[1], small.shape[0]))
            _, faces = d["obj"].detect(small)
            if faces is not None:
                boxes = [tuple(f[:4]) for f in faces]
        else:
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            boxes = list(d["obj"].detectMultiScale(g, 1.1, 5, minSize=(max(24, small.shape[1] // 24),) * 2))
        if len(boxes) == 0:
            return None
        x, y, bw, bh = max(boxes, key=lambda b: b[2] * b[3])
        return (x / sc, y / sc, bw / sc, bh / sc)


def clip_face_square(boxes: Sequence[Optional[Box]], hw: Tuple[int, int], scale: float):
    """ONE square crop for the whole clip (union of detections, padded by ``scale``) so crop geometry
    is constant over time and cannot itself create inter-frame jitter."""
    H, W = hw
    valid = [b for b in boxes if b is not None]
    if not valid:
        return None
    if len(valid) >= 3:
        mx = float(np.median([b[0] + b[2] / 2 for b in valid]))
        my = float(np.median([b[1] + b[3] / 2 for b in valid]))
        ms = float(np.median([max(b[2], b[3]) for b in valid]))
        valid = [b for b in valid if abs(b[0] + b[2] / 2 - mx) < 1.5 * ms
                 and abs(b[1] + b[3] / 2 - my) < 1.5 * ms] or valid
    x0, y0 = min(b[0] for b in valid), min(b[1] for b in valid)
    x1, y1 = max(b[0] + b[2] for b in valid), max(b[1] + b[3] for b in valid)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = float(min(max(max(x1 - x0, y1 - y0) * scale, 32.0), min(H, W)))
    sx = int(round(min(max(cx - side / 2, 0), W - side)))
    sy = int(round(min(max(cy - side / 2, 0), H - side)))
    return (sx, sy, int(round(side)), int(round(side)))
