"""Video scoring exactly as in the notebook's evaluation and standalone inference cells.

Per clip (after flip-TTA averaging of the raw outputs):
    video_prob   = sigmoid(video_logit / T)
    frame_mean   = mean_t sigmoid(frame_logit_t)
    frame_median = median_t sigmoid(frame_logit_t)
    frame_topk   = mean of the top ceil(topk_fraction * T) frame probabilities
    frame_attn   = sum_t alpha_t * sigmoid(frame_logit_t)
Video score: mean over clips of the selected scorer (``video_prob`` uses the mean logit instead).
The recorded run selected ``frame_attn`` and the threshold 0.691 on validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

SCORERS = ("video_prob", "frame_mean", "frame_median", "frame_topk", "frame_attn")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


@dataclass
class ScoreResult:
    score: float
    per_clip: Dict[str, np.ndarray]
    frame_probs: np.ndarray             
    alpha: np.ndarray                   
    video_logits: np.ndarray         


def score_outputs(vlog, flog, alpha, *, scorer: str, temperature: float, topk_fraction: float) -> ScoreResult:
    vlog = np.asarray(vlog, dtype=np.float64).reshape(-1)
    fprob = sigmoid(np.asarray(flog, dtype=np.float64).reshape(len(vlog), -1))
    al = (np.asarray(alpha, dtype=np.float64).reshape(len(vlog), -1) if alpha is not None
          else np.full_like(fprob, 1.0 / fprob.shape[1]))
    kk = max(1, int(round(float(topk_fraction) * fprob.shape[1])))
    per_clip = {
        "video_prob": sigmoid(vlog / temperature),
        "frame_mean": fprob.mean(1),
        "frame_median": np.median(fprob, 1),
        "frame_topk": np.sort(fprob, 1)[:, -kk:].mean(1),
        "frame_attn": (fprob * al).sum(1),
    }
    if scorer not in per_clip:
        raise ValueError(f"unknown scorer {scorer!r}; expected one of {SCORERS}")
    if scorer == "video_prob":
        score = float(sigmoid(vlog.mean() / temperature))
    else:
        score = float(per_clip[scorer].mean())
    return ScoreResult(score=score, per_clip=per_clip, frame_probs=fprob, alpha=al, video_logits=vlog)


def tta_average(out: List[np.ndarray], out_flip: List[np.ndarray]) -> List[np.ndarray]:
    return [(np.asarray(a) + np.asarray(b)) / 2.0 for a, b in zip(out, out_flip)]
