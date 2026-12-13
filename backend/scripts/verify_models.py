"""Check the integrated models against your real checkpoints and the notebooks' recorded outputs.

Usage (from backend/, with the virtual environment active):

    python scripts/verify_models.py --image-checkpoint checkpoints/best_model.pth --image path/to/fake_103.jpg
    python scripts/verify_models.py --video-weights checkpoints/final.weights.h5 \
        --video-run-config checkpoints/E2_bigru_13963eb22982.json --video path/to/video.mp4 \
        --rng-key "C:\\Users\\...\\Results\\Vendor_arranges_oranges_at_market_8f962c1a.mp4"

Reference values printed by the notebooks (same checkpoints and files):

* deepfake_resnet50.ipynb, cell 12, best_model.pth, fake_103.jpg -> REAL, 88.29 %, raw prob 0.117144
* video.ipynb standalone cell, Vendor_arranges_oranges_at_market_8f962c1a.mp4 -> FAKE (MANIPULATED),
  score 0.937, clips 0.92 0.95 0.94; 8177563-hd_1920_1080_30fps.mp4 -> REAL, score 0.224, clips 0.17 0.28 0.22

``--rng-key`` must be the path string the notebook used for the video so that clips 1 and 2 use the same
seeded offsets (clip 0 is always the centred clip). The web app keys on the file's SHA-256 instead.
The notebook downloaded the YuNet face detector; keep ``--face-detector auto`` (default) to do the same.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def check_image(ckpt: Path, images, device: str) -> None:
    from PIL import Image

    from app.models.image_detector.detector import ImageDeepfakeDetector

    det = ImageDeepfakeDetector(ckpt, device=device)
    print(f"image model loaded: {ckpt}  {det.describe()}")
    for p in images:
        pred = det.predict(Image.open(p), with_gradcam=False)
        print(f"  {Path(p).name:<50} {pred.label:<5} confidence {pred.confidence * 100:6.2f}%   "
              f"raw prob {pred.fake_probability:.6f}")


def check_video(weights: Path, run_cfg, videos, rng_key, face: str, yunet) -> None:
    from app.models.video_detector.detector import VideoDeepfakeDetector
    from app.models.video_detector.faces import FaceDetector
    from app.models.video_detector.run_config import load_run_config

    rc = load_run_config(run_cfg)
    print(f"run config: {rc.public_summary()}")
    fd = FaceDetector(face, yunet, True, cache_dir=Path("data/models"))
    det = VideoDeepfakeDetector(weights, rc, face_detector=fd, enable_gradcam=False)
    print(f"video model loaded: {weights}  {det.describe()}  face detector={fd.kind}")
    for v in videos:
        a = det.analyze(Path(v), rng_key=rng_key or str(v))
        clips = "  ".join(f"{s:.2f}" for s in a.score.per_clip[a.scorer])
        print(f"  {Path(v).name:<50} {a.label:<11} score {a.suspicion_score:.3f} (threshold {a.threshold:.3f})  "
              f"clips {clips}  face found {a.face_found}")
        for w in a.warnings:
            print(f"      warning: {w}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-checkpoint", type=Path)
    ap.add_argument("--image", nargs="*", default=[])
    ap.add_argument("--image-device", default="auto")
    ap.add_argument("--video-weights", type=Path)
    ap.add_argument("--video-run-config", type=Path)
    ap.add_argument("--video", nargs="*", default=[])
    ap.add_argument("--rng-key", default=None, help="path string used by the notebook (for clips 1..K-1)")
    ap.add_argument("--face-detector", default="auto", choices=["auto", "yunet", "haar"])
    ap.add_argument("--yunet-path", type=Path, default=None)
    a = ap.parse_args()
    if a.image_checkpoint:
        check_image(a.image_checkpoint, a.image, a.image_device)
    if a.video_weights:
        check_video(a.video_weights, a.video_run_config, a.video, a.rng_key, a.face_detector, a.yunet_path)
    if not a.image_checkpoint and not a.video_weights:
        ap.print_help()


if __name__ == "__main__":
    main()
