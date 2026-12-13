"""Video engine: sampling, scoring, architecture parity, multi-clip aggregation, async API."""

from __future__ import annotations

import random

import numpy as np
import pytest

from conftest import make_client, wait_for_job, write_video


                                                                            
def test_segment_snippet_sampling_matches_notebook_output():
    from app.models.video_detector.sampling import sample_frame_indices

                                                                       
    idx, flag = sample_frame_indices(300, 4, 4, 1, "segment_snippet", training=False)
    assert idx == [35, 36, 37, 38, 110, 111, 112, 113, 185, 186, 187, 188, 260, 261, 262, 263] and flag == 0
    idx, _ = sample_frame_indices(300, 4, 4, 1, "uniform")
    assert idx == [9, 28, 46, 65, 84, 103, 121, 140, 159, 178, 196, 215, 234, 253, 271, 290]
    idx, _ = sample_frame_indices(300, 4, 4, 1, "contiguous")
    assert idx == list(range(142, 158))


def test_short_videos_walk_the_fallback_ladder():
    from app.models.video_detector.sampling import sample_frame_indices

    idx, flag = sample_frame_indices(10, 4, 4, 1)
    assert len(idx) == 16 and flag == 3                                                         
    idx, flag = sample_frame_indices(16, 4, 4, 1)
    assert len(idx) == 16 and flag == 3                                                   
    idx, flag = sample_frame_indices(20, 4, 4, 1)
    assert idx == [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18] and flag == 0
    idx, flag = sample_frame_indices(36, 4, 4, 3, "segment_snippet")
    assert flag == 1 and len(idx) == 16                                                               
    with pytest.raises(ValueError):
        sample_frame_indices(0, 4, 4)


def test_clip_draws_are_deterministic_per_key():
    from app.models.video_detector.run_config import RECORDED_CONFIG
    from app.models.video_detector.sampling import eval_rng, video_clip_draws

    a = video_clip_draws(500, 25.0, RECORDED_CONFIG, eval_rng("abc"))
    b = video_clip_draws(500, 25.0, RECORDED_CONFIG, eval_rng("abc"))
    c = video_clip_draws(500, 25.0, RECORDED_CONFIG, eval_rng("xyz"))
    assert a == b and len(a) == 3 and a[0] == c[0] and a[1:] != c[1:]                                      


                                                                           
def test_frame_attn_scoring_and_aggregation():
    from app.models.video_detector.scoring import score_outputs, sigmoid

    rng = np.random.default_rng(0)
    vlog = rng.normal(size=3)
    flog = rng.normal(size=(3, 16))
    alpha = rng.random((3, 16))
    alpha /= alpha.sum(1, keepdims=True)
    r = score_outputs(vlog, flog, alpha, scorer="frame_attn", temperature=1.0, topk_fraction=0.25)
    expected = float(np.mean((sigmoid(flog) * alpha).sum(1)))
    assert r.score == pytest.approx(expected)
    r2 = score_outputs(vlog, flog, alpha, scorer="video_prob", temperature=2.0, topk_fraction=0.25)
    assert r2.score == pytest.approx(float(sigmoid(vlog.mean() / 2.0)))                                
    r3 = score_outputs(vlog, flog, alpha, scorer="frame_topk", temperature=1.0, topk_fraction=0.25)
    assert r3.score == pytest.approx(float(np.mean(np.sort(sigmoid(flog), 1)[:, -4:].mean(1))))
    with pytest.raises(ValueError):
        score_outputs(vlog, flog, alpha, scorer="average_of_everything", temperature=1.0, topk_fraction=0.25)


def test_embedded_config_reproduces_recorded_hash(tmp_path):
    from app.models.video_detector.run_config import RECORDED_CONFIG_HASH, load_run_config

    rc = load_run_config(None)
    assert rc.hash == RECORDED_CONFIG_HASH == "13963eb22982"
    assert (rc.scorer, rc.threshold, rc.clips_per_video, rc.frames_per_video) == ("frame_attn", 0.691, 3, 16)
                                                                                  
    import json

    p = tmp_path / "E2_bigru_13963eb22982.json"
    p.write_text(json.dumps({"config": {**rc.config, "frames_per_video": 16, "versions": {"tensorflow": "2.20.0"}},
                             "selection": {"scorer": "frame_attn", "threshold": 0.69087, "temperature": 1.0},
                             "training": {"precision": "mixed_float16"}}))
    rc2 = load_run_config(p)
    assert rc2.threshold == 0.69087 and rc2.matches_recorded_run and rc2.source == "run_json"


                                                                                
@pytest.mark.slow
def test_architecture_and_weights_match_recorded_run(video_weights, tmp_path):
    from app.models.video_detector.detector import VideoDeepfakeDetector
    from app.models.video_detector.faces import FaceDetector
    from app.models.video_detector.run_config import load_run_config

    det = VideoDeepfakeDetector(video_weights, load_run_config(None), precision="float32",
                                face_detector=FaceDetector("haar"))
    d = det.describe()
    assert d["parameter_count"] == 9_817_779                                                                        
    assert d["mid_block_tap"] == "block4a_expand_activation"                                         
    assert d["parameter_count_matches_recorded_run"] and d["alpha_sums_to_one"]
    assert d["gradcam_layer"] == "top_activation"                                                               

    vid = write_video(tmp_path / "v.mp4", 120)
    a = det.analyze(vid, rng_key="k")
    assert a.frames.shape == (3, 16, 224, 224, 3)
    assert a.score.frame_probs.shape == (3, 16) and np.allclose(a.score.alpha.sum(1), 1, atol=1e-4)
    assert a.label == ("MANIPULATED" if a.suspicion_score >= a.threshold else "REAL")
                                                                                           
    x = a.frames.astype("float32")
    out = det.infer.predict(x, verbose=0)
    out_f = det.infer.predict(x[:, :, :, ::-1, :], verbose=0)
    flog = (np.asarray(out[1]) + np.asarray(out_f[1])) / 2
    al = (np.asarray(out[2]) + np.asarray(out_f[2])) / 2
    expected = float(np.mean((1 / (1 + np.exp(-flog)) * al).sum(1)))
    assert a.suspicion_score == pytest.approx(expected, abs=1e-5)


@pytest.mark.slow
def test_mismatched_weights_are_rejected(tmp_path):
    import h5py

    from app.models.video_detector.detector import VideoDeepfakeDetector, VideoModelError
    from app.models.video_detector.run_config import load_run_config

    p = tmp_path / "bad.weights.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("layers/dense/vars/0", data=np.zeros((3, 3)))
    with pytest.raises(VideoModelError, match="does not match|not loaded"):
        VideoDeepfakeDetector(p, load_run_config(None), precision="float32", enable_gradcam=False)
    with pytest.raises(VideoModelError, match="not found"):
        VideoDeepfakeDetector(tmp_path / "missing.weights.h5", load_run_config(None), precision="float32")


                                                                       
@pytest.mark.slow
def test_video_job_end_to_end(video_weights, tmp_path):
    env = {"VIDEO_MODEL_PATH": str(video_weights), "VIDEO_PRECISION": "float32"}
    with make_client(tmp_path, env) as c:
        st = c.get("/api/v1/models/status").json()["video"]
        assert st["state"] == "not_loaded" and st["run_config_source"] == "embedded_recorded_run"

        vid = write_video(tmp_path / "v.mp4", 150, size=(480, 270), fps=30)
        r = c.post("/api/v1/analyze/video", files={"file": ("v.mp4", vid.read_bytes(), "video/mp4")})
        assert r.status_code == 202, r.text
        job = wait_for_job(c, r.json()["job_id"])
        assert job["status"] == "completed", job
        rec = job["record"]
        res = rec["result"]
        assert rec["verdict"] in ("REAL", "MANIPULATED") and res["threshold"] == 0.691
        assert res["clips_evaluated"] == 3 and res["frames_analysed"] == 48 and res["scorer"] == "frame_attn"
        assert len(res["primary_clip"]["frame_probabilities"]) == 16 == len(res["primary_clip"]["attention_weights"])
        assert len(res["most_suspicious_frames"]) == 4 and res["video"]["fps"] == pytest.approx(30, abs=0.5)
        assert res["per_clip_scores"] and len(res["clips"]) == 3
        assert abs(np.mean(res["per_clip_scores"]) - res["suspicion_score"]) < 1e-5
        assert all(c.get(f["image_url"]).status_code == 200 for f in res["clips"][0]["frames"])
        assert any("gradcam_url" in t for t in res["most_suspicious_frames"])
        assert "temporal weights, not a heatmap" in res["explainability"]["temporal_attention"]
        assert any("suspicion score, not proof" in x for x in rec["limitations"])
        assert c.get(f"/api/v1/history/{rec['analysis_id']}/report?format=html").status_code == 200
        assert c.get("/api/v1/models/status").json()["video"]["state"] == "ready"
        assert not any(p.is_file() for p in (tmp_path / "uploads").rglob("*"))

                                              
        short = write_video(tmp_path / "short.mp4", 8)
        r = c.post("/api/v1/analyze/video", files={"file": ("short.mp4", short.read_bytes(), "video/mp4")})
        job = wait_for_job(c, r.json()["job_id"])
        assert job["status"] == "completed" and job["record"]["result"]["degenerate_clip"] is True
        assert any("degenerate" in w for w in job["record"]["warnings"])


@pytest.mark.slow
def test_corrupted_and_unsupported_videos(video_weights, tmp_path):
    with make_client(tmp_path, {"VIDEO_MODEL_PATH": str(video_weights)}) as c:
        r = c.post("/api/v1/analyze/video", files={"file": ("x.mp4", b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 300, "video/mp4")})
        assert r.status_code == 422 and r.json()["error"]["code"] == "CORRUPTED_FILE"
        r = c.post("/api/v1/analyze/video", files={"file": ("x.mp4", b"plain text, definitely not a video", "video/mp4")})
        assert r.status_code == 415
        r = c.post("/api/v1/analyze/video", files={"file": ("x.exe", b"MZ....", "application/octet-stream")})
        assert r.status_code == 415
        assert c.get("/api/v1/history").json()["total"] == 0
