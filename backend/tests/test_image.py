"""Image engine: checkpoint loading, preprocessing parity, Grad-CAM, formats, validation, history."""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import make_client, write_image


def test_detector_matches_plain_notebook_inference(image_checkpoint, tmp_path):
    """Same probability as the notebook's cell-12 recipe applied by hand to the same checkpoint."""
    import torchvision.transforms as T

    from app.models.image_detector.architecture import build_inference_model
    from app.models.image_detector.detector import ImageDeepfakeDetector

    det = ImageDeepfakeDetector(image_checkpoint, device="cpu")
    img = Image.open(write_image(tmp_path / "x.png", "PNG", (333, 250), seed=3)).convert("RGB")
    pred = det.predict(img)

    ref = build_inference_model()
    ref.load_state_dict(torch.load(image_checkpoint, map_location="cpu"))
    ref.eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    with torch.no_grad():
        prob = torch.sigmoid(ref(tf(img).unsqueeze(0))).item()
    assert pred.fake_probability == pytest.approx(prob, abs=1e-6)
    assert pred.label == ("FAKE" if prob >= 0.5 else "REAL")
    assert pred.confidence == pytest.approx(prob if prob >= 0.5 else 1 - prob)
    assert pred.gradcam_overlay.size == (224, 224) and pred.display_image.size == (224, 224)


def test_dataparallel_prefix_and_wrapped_checkpoints(image_checkpoint, tmp_path):
    from app.models.image_detector.detector import ImageDeepfakeDetector

    sd = torch.load(image_checkpoint, map_location="cpu")
    torch.save({"module." + k: v for k, v in sd.items()}, tmp_path / "dp.pth")
    torch.save({"state_dict": sd, "epoch": 3}, tmp_path / "wrapped.pth")
    img = Image.fromarray((np.random.default_rng(0).random((120, 160, 3)) * 255).astype("uint8"))
    probs = [ImageDeepfakeDetector(p, device="cpu").predict(img, with_gradcam=False).fake_probability
             for p in (image_checkpoint, tmp_path / "dp.pth", tmp_path / "wrapped.pth")]
    assert probs[0] == pytest.approx(probs[1]) == pytest.approx(probs[2])


def test_wrong_checkpoint_is_rejected_never_randomly_initialised(tmp_path):
    torch.save({"fc.weight": torch.zeros(2, 2)}, tmp_path / "wrong.pth")
    with make_client(tmp_path, {"IMAGE_MODEL_PATH": str(tmp_path / "wrong.pth")}) as c:
        img = write_image(tmp_path / "a.jpg")
        r = c.post("/api/v1/analyze/image", files={"file": ("a.jpg", img.read_bytes(), "image/jpeg")})
        assert r.status_code == 503 and "does not match" in r.json()["error"]["message"]
        st = c.get("/api/v1/models/status").json()["image"]
        assert st["state"] == "error" and st["loaded"] is False


@pytest.mark.parametrize("fmt,ext,mime", [("JPEG", "jpg", "image/jpeg"), ("PNG", "png", "image/png"),
                                          ("WEBP", "webp", "image/webp"), ("BMP", "bmp", "image/bmp")])
def test_supported_formats_end_to_end(image_checkpoint, tmp_path, fmt, ext, mime):
    with make_client(tmp_path, {"IMAGE_MODEL_PATH": str(image_checkpoint)}) as c:
        p = write_image(tmp_path / f"a.{ext}", fmt)
        r = c.post("/api/v1/analyze/image", files={"file": (f"a.{ext}", p.read_bytes(), mime)})
        assert r.status_code == 200, r.text
        rec = r.json()
        res = rec["result"]
        assert rec["status"] == "completed" and rec["modality"] == "image"
        assert rec["verdict"] in ("REAL", "FAKE") and res["threshold"] == 0.5
        assert 0 <= res["fake_probability"] <= 1
        assert rec["model"]["id"] == "image-resnet50-cbam-srm" and "sha256" in rec["model"]["version"]
        for key in ("original", "model_input", "gradcam_overlay", "gradcam_heatmap"):
            img = c.get(res["images"][key])
            assert img.status_code == 200 and Image.open(io.BytesIO(img.content)).size[0] > 0
        rep = c.get(f"/api/v1/history/{rec['analysis_id']}/report?format=html")
        assert rep.status_code == 200 and "Image deepfake detection report" in rep.text and "data:image" in rep.text


def test_invalid_and_oversized_images(image_checkpoint, tmp_path):
    with make_client(tmp_path, {"IMAGE_MODEL_PATH": str(image_checkpoint), "MAX_IMAGE_UPLOAD_MB": "0.01"}) as c:
        r = c.post("/api/v1/analyze/image", files={"file": ("a.jpg", b"not really a jpeg at all", "image/jpeg")})
        assert r.status_code == 422 and r.json()["error"]["code"] == "CORRUPTED_FILE"
        big = write_image(tmp_path / "big.png", "PNG", (400, 400))
        r = c.post("/api/v1/analyze/image", files={"file": ("big.png", big.read_bytes(), "image/png")})
        assert r.status_code == 413 and r.json()["error"]["code"] == "FILE_TOO_LARGE"
        gif = io.BytesIO()
        Image.new("RGB", (32, 32)).save(gif, format="GIF")
        r = c.post("/api/v1/analyze/image", files={"file": ("a.gif", gif.getvalue(), "image/gif")})
        assert r.status_code == 415
                                                                           
        png = write_image(tmp_path / "small.png", "PNG", (40, 40))
        r = c.post("/api/v1/analyze/image", files={"file": ("renamed.jpg", png.read_bytes(), "image/jpeg")})
        assert r.status_code == 200 and r.json()["input"]["format"] == "PNG"
                                              
        assert not any(p.is_file() for p in (tmp_path / "uploads").rglob("*"))


def test_history_delete_and_clear(image_checkpoint, tmp_path):
    with make_client(tmp_path, {"IMAGE_MODEL_PATH": str(image_checkpoint)}) as c:
        ids = []
        for i in range(3):
            p = write_image(tmp_path / f"h{i}.jpg", seed=i)
            ids.append(c.post("/api/v1/analyze/image", files={"file": (f"h{i}.jpg", p.read_bytes(), "image/jpeg")}).json()["analysis_id"])
        page = c.get("/api/v1/history?modality=image&limit=2").json()
        assert page["total"] == 3 and len(page["items"]) == 2
        assert c.get("/api/v1/stats").json()["by_modality"]["image"] == 3
        assert c.delete(f"/api/v1/history/{ids[0]}").status_code == 200
        assert c.get(f"/api/v1/history/{ids[0]}").status_code == 404
        art = tmp_path / "data" / "artifacts" / ids[0]
        assert not art.exists()
        assert c.delete("/api/v1/history?confirm=true").json()["deleted"] == 2
        assert c.get("/api/v1/stats").json()["total"] == 0
