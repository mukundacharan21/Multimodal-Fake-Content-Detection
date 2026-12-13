"""Video metadata probing and frame decoding (notebook ``probe_video`` / ``decode_frames``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .faces import FaceDetector, clip_face_square

MAX_MANUAL_FRAME_COUNT = 200_000


class VideoDecodeError(RuntimeError):
    pass


def probe_video(path: Path) -> Dict:
    """Container metadata without decoding the whole file; confirms one frame really decodes."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoDecodeError("The video could not be opened (unsupported codec or corrupted file).")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise VideoDecodeError("No frame could be decoded from the video (corrupted or empty file).")
        if w < 8 or h < 8:
            h, w = frame.shape[:2]
        counted = False
        if n <= 0:                                                                         
            n, counted = 1, True
            while n < MAX_MANUAL_FRAME_COUNT and cap.grab():
                n += 1
    finally:
        cap.release()
    if n < 1 or w < 8 or h < 8:
        raise VideoDecodeError("The video has no usable frames.")
    fourcc = "".join(chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ") if fourcc_int else ""
    eff_fps = fps if fps > 0 else 25.0
    try:
        size = Path(path).stat().st_size
    except OSError:
        size = 0
    return dict(
        fps=eff_fps, fps_reported=fps > 0, num_frames=n, frame_count_estimated=counted,
        width=w, height=h, duration=(n / eff_fps) if eff_fps > 0 else 0.0, size_bytes=size,
        codec=fourcc or None,
    )


@dataclass
class DecodedClipFrames:
    frames: np.ndarray                                                       
    face_found: bool
    face_box: Optional[Tuple[int, int, int, int]]
    frame_hw: Tuple[int, int]
    missing_indices: List[int] = field(default_factory=list)
    context_frame_bgr: Optional[np.ndarray] = None                                        


def decode_frames(path: Path, indices: Sequence[int], size: int, *, use_face_crop: bool,
                  face_crop_scale: float, num_segments: int,
                  detector: Optional[FaceDetector]) -> DecodedClipFrames:
    """Decode the requested indices -> [T,size,size,3] RGB uint8.

    With the face crop every frame is cropped to ONE box (found on ~one frame per segment, retried
    on the other frames if needed) and resized with INTER_AREA. Reads sequentially rather than
    seeking (seeking is unreliable across codecs). Indices that cannot be decoded fall back to the
    first decoded frame, exactly as in the notebook; they are reported in ``missing_indices``.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoDecodeError("cannot open the video for decoding")
    want = sorted(set(int(i) for i in indices))
    grabbed: Dict[int, np.ndarray] = {}
    pos, ti = 0, 0
    try:
        while ti < len(want) and pos <= want[-1]:
            if not cap.grab():
                break
            if pos == want[ti]:
                ok, fr = cap.retrieve()
                if ok and fr is not None:
                    grabbed[pos] = fr
                ti += 1
            pos += 1
    finally:
        cap.release()
    if not grabbed:
        raise VideoDecodeError("no frames could be decoded")

    keys = sorted(grabbed)
    H, W = grabbed[keys[0]].shape[:2]
    box, found = None, False
    if use_face_crop:
        if detector is None:
            raise VideoDecodeError("face crop requested but no face detector is configured")
        probe = keys[:: max(1, len(keys) // max(1, int(num_segments)))]
        dets = [detector.detect_face_box(grabbed[k]) for k in probe]
        if not any(d is not None for d in dets):
            dets = [detector.detect_face_box(grabbed[k]) for k in keys if k not in probe]
        box = clip_face_square(dets, (H, W), float(face_crop_scale))
        found = box is not None

    def prep(fr):
        if box is not None:
            x, y, w, h = box
            fr = fr[y:y + h, x:x + w]
        return cv2.cvtColor(cv2.resize(fr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    prepared = {k: prep(f) for k, f in grabbed.items()}
    fb = prepared[keys[0]]
    missing = sorted({int(i) for i in indices if int(i) not in prepared})
    frames = np.stack([prepared.get(int(i), fb) for i in indices]).astype(np.uint8)
    return DecodedClipFrames(frames=frames, face_found=found, face_box=box, frame_hw=(H, W),
                             missing_indices=missing, context_frame_bgr=grabbed[keys[0]])
