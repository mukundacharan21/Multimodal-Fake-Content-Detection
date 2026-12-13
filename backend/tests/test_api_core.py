"""Health, model status, missing checkpoints / credentials, error format, secrets, history."""

from __future__ import annotations

import json

from conftest import FAKE_KEYS, make_client, write_image, write_video


def test_health_and_config(tmp_path):
    with make_client(tmp_path) as c:
        assert c.get("/api/v1/health").json()["status"] == "ok"
        cfg = c.get("/api/v1/config").json()
        assert ".mp4" in cfg["video_extensions"] and ".png" in cfg["image_extensions"]
        assert cfg["max_text_chars"] == 15000


def test_missing_checkpoints_and_credentials_are_reported_not_faked(tmp_path):
    with make_client(tmp_path) as c:
        st = c.get("/api/v1/models/status").json()
        assert st["image"]["state"] == "missing_checkpoint" and st["image"]["available"] is False
        assert st["video"]["state"] == "missing_checkpoint" and st["video"]["loaded"] is False
        assert st["text"]["state"] == "not_configured"
                                                                                         
        rm = st["video"]["recorded_metrics"]
        assert rm["in_domain"]["roc_auc"] == 0.94 and "FaceForensics++" in rm["in_domain"]["dataset"]
        assert rm["cross_dataset"]["roc_auc"] == 0.7464 and "Celeb-DF" in rm["cross_dataset"]["dataset"]

        img = write_image(tmp_path / "a.jpg")
        r = c.post("/api/v1/analyze/image", files={"file": ("a.jpg", img.read_bytes(), "image/jpeg")})
        assert r.status_code == 503 and r.json()["error"]["code"] == "MODEL_UNAVAILABLE"

        vid = write_video(tmp_path / "v.mp4", 40)
        r = c.post("/api/v1/analyze/video", files={"file": ("v.mp4", vid.read_bytes(), "video/mp4")})
        assert r.status_code == 503 and r.json()["error"]["code"] == "MODEL_UNAVAILABLE"

        r = c.post("/api/v1/analyze/text", json={"text": "The Reserve Bank of India is headquartered in Mumbai, India."})
        assert r.status_code == 503 and "not configured" in r.json()["error"]["message"]
                                                 
        assert c.get("/api/v1/history").json()["total"] == 0


def test_secrets_never_leave_the_backend(tmp_path):
    with make_client(tmp_path, FAKE_KEYS) as c:
        body = json.dumps(c.get("/api/v1/models/status").json())
        for k in ("GEMINI_API_KEY", "TAVILY_API_KEY"):
            assert FAKE_KEYS[k] not in body
        assert "set" in body                             
        assert c.get("/api/v1/models/status").json()["text"]["state"] == "ready"


def test_structured_errors(tmp_path):
    with make_client(tmp_path) as c:
        r = c.get("/api/v1/history/does-not-exist")
        assert r.status_code == 404 and r.json()["error"]["code"] == "NOT_FOUND"
        r = c.post("/api/v1/analyze/text", json={})
        assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_REQUEST"
        r = c.delete("/api/v1/history")
        assert r.status_code == 422                                             
        r = c.post("/api/v1/analyze", data={"text": "x"}, files={"file": ("a.png", b"123", "image/png")})
        assert r.status_code == 422 and "exactly one" in r.json()["error"]["message"]


def test_artifact_paths_cannot_escape(tmp_path):
    with make_client(tmp_path) as c:
        for name in ("..%2F..%2Fapp.db", "../x.png", "a.exe"):
            assert c.get(f"/api/v1/artifacts/{'a' * 32}/{name}").status_code == 404


def test_empty_stats_are_real_zeroes(tmp_path):
    with make_client(tmp_path) as c:
        s = c.get("/api/v1/stats").json()
        assert s["total"] == 0 and s["by_modality"] == {"text": 0, "image": 0, "video": 0, "crossmodal": 0}
        assert len(s["daily"]) == 14 and s["recent"] == []
