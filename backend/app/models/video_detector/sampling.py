"""Segment x snippet frame sampling (notebook section 7) and multi-clip draws.

``sample_frame_indices`` is the training notebook's version, which also returns the fallback
severity flag used for the degenerate-clip warning; its indices are identical to the
standalone cell's version.
"""

from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Optional, Tuple

FALLBACK_SEVERITY: Dict[str, int] = {"": 0, "stride": 1, "segments": 2, "pad": 3}
FALLBACK_NAMES = {0: "none", 1: "stride reduced", 2: "segments reduced", 3: "padded (degenerate)"}


def clip_stride(fps: float, snippet_ms: float = 0.0, frame_stride: int = 1) -> int:
    """Frame stride so a snippet spans ~equal time (only when snippet_ms > 0, i.e. general mode)."""
    if snippet_ms and snippet_ms > 0:
        return max(1, int(round(float(fps) * snippet_ms / 1000.0)))
    return int(frame_stride)


def sample_frame_indices(num_frames: int, num_segments: int, frames_per_segment: int,
                         stride: int = 1, mode: str = "segment_snippet",
                         training: bool = False,
                         rng: Optional[random.Random] = None) -> Tuple[List[int], int]:
    """Return (indices, fallback_flag). len(indices) is always S*L."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    rng = rng or random.Random()
    target = num_segments * frames_per_segment
    fired = set()

    if mode == "uniform":
        if num_frames >= target:
            step = num_frames / target
            idx = [min(int(i * step + step / 2), num_frames - 1) for i in range(target)]
        else:
            idx = [min(i, num_frames - 1) for i in range(target)]
            fired.add("pad")
        return idx, FALLBACK_SEVERITY[max(fired, key=lambda f: FALLBACK_SEVERITY[f])] if fired else 0

    if mode == "contiguous":
        num_segments, frames_per_segment = 1, target

    def span(L, s):
        return (L - 1) * s + 1

    eff_stride = stride
    while eff_stride > 1 and span(frames_per_segment, eff_stride) * num_segments > num_frames:
        eff_stride -= 1
        fired.add("stride")
    eff_segments = num_segments
    while eff_segments > 1 and span(frames_per_segment, eff_stride) * eff_segments > num_frames:
        eff_segments -= 1
        fired.add("segments")

    sp = span(frames_per_segment, eff_stride)
    seg_len = num_frames / eff_segments
    idx: List[int] = []
    for s in range(eff_segments):
        s0, s1 = int(s * seg_len), int((s + 1) * seg_len)
        latest = s1 - sp
        if latest <= s0:
            start = s0
            fired.add("pad")
        elif training:
            start = rng.randint(s0, latest)
        else:
            start = s0 + (latest - s0) // 2
        for j in range(frames_per_segment):
            raw = start + j * eff_stride
            if raw > num_frames - 1:
                fired.add("pad")
            idx.append(min(raw, num_frames - 1))

    while len(idx) < target:
        idx.append(idx[-1])
        fired.add("pad")

    flag = FALLBACK_SEVERITY[max(fired, key=lambda f: FALLBACK_SEVERITY[f])] if fired else 0
    return idx[:target], flag


def eval_rng(key: str) -> random.Random:
    """Stable per-video RNG (md5, not Python's salted hash)."""
    return random.Random(int(hashlib.md5(str(key).encode()).hexdigest()[:8], 16))


def video_clip_draws(num_frames: int, fps: float, cfg: dict, rng: random.Random) -> List[Tuple[List[int], int]]:
    """K evaluation clips: clip 0 is the deterministic centred clip, clips 1.. use seeded random
    offsets (standalone cell: ``training=(j > 0)``)."""
    k = max(1, int(cfg.get("eval_clips_per_video", 1)))
    stride = clip_stride(fps, float(cfg.get("snippet_ms", 0) or 0), int(cfg.get("frame_stride", 1)))
    return [
        sample_frame_indices(int(num_frames), int(cfg["num_segments"]), int(cfg["frames_per_segment"]),
                             stride, cfg.get("sampling_mode", "segment_snippet"), training=(j > 0), rng=rng)
        for j in range(k)
    ]
