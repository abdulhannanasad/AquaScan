import base64
import json

import cv2
import numpy as np

from serving.drift import build_reference
from tests.conftest import png_bytes


def _file(name: str, data: bytes):
    return (name, data, "image/png")


# ------------------------------------------------------------------ health
def test_health_reports_untrained_models_in_smoke_mode(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "untrained"
    assert set(body["models"]) == {"segmentation", "classifier"}


def test_health_is_503_when_models_are_missing(make_client):
    client = make_client(ALLOW_UNTRAINED="0")
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "unavailable"


# ----------------------------------------------------------------- predict
def test_predict_single_image(client):
    r = client.post("/predict", files={"image": _file("a.png", png_bytes())})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "single"
    assert 0.0 <= body["flood_probability"] <= 1.0
    assert body["label"] in {"flood_likely", "flood_unlikely"}
    assert 0.0 <= body["water_percent"] <= 100.0
    assert r.headers["X-Request-ID"] == body["request_id"]
    mask = cv2.imdecode(np.frombuffer(base64.b64decode(body["water_mask_png"]), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == tuple(body["mask_size"][::-1])


def test_predict_pair_returns_change_masks(client):
    r = client.post(
        "/predict",
        files={"pre": _file("pre.png", png_bytes(seed=1)), "post": _file("post.png", png_bytes(100, 200, seed=2))},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "change"
    assert body["flood_percent"] >= 0 and body["permanent_water_percent"] >= 0
    assert body["flood_percent"] + body["permanent_water_percent"] <= 100.0
    assert body["flood_mask_png"] and body["permanent_mask_png"]


def test_include_masks_false_omits_payload(client):
    r = client.post("/predict?include_masks=false", files={"image": _file("a.png", png_bytes())})
    assert r.status_code == 200
    assert r.json()["water_mask_png"] is None


def test_predict_rejects_bad_input(client):
    assert client.post("/predict").status_code == 400  # nothing sent
    only_pre = client.post("/predict", files={"pre": _file("pre.png", png_bytes())})
    assert only_pre.status_code == 400
    both = client.post("/predict", files={"image": _file("a.png", png_bytes()), "pre": _file("b.png", png_bytes())})
    assert both.status_code == 400
    garbage = client.post("/predict", files={"image": _file("x.png", b"definitely not an image")})
    assert garbage.status_code == 400
    tiny = client.post("/predict", files={"image": _file("tiny.png", png_bytes(8, 8))})
    assert tiny.status_code == 400


def test_upload_size_limit(make_client):
    client = make_client(MAX_UPLOAD_MB="0")  # any non-empty upload is too large
    r = client.post("/predict", files={"image": _file("a.png", png_bytes())})
    assert r.status_code == 413


def test_predict_is_503_when_models_are_missing(make_client):
    client = make_client(ALLOW_UNTRAINED="0")
    r = client.post("/predict", files={"image": _file("a.png", png_bytes())})
    assert r.status_code == 503


# ----------------------------------------------------------------- metrics
def test_metrics_endpoint_exposes_service_and_model_metrics(client):
    client.post("/predict", files={"image": _file("a.png", png_bytes())})
    client.post("/predict", files={"image": _file("bad.png", b"nope")})
    text = client.get("/metrics").text
    assert 'floodsight_requests_total{endpoint="/predict",method="POST",status="200"}' in text
    assert 'floodsight_requests_total{endpoint="/predict",method="POST",status="400"}' in text
    assert 'floodsight_request_latency_seconds_bucket{endpoint="/predict"' in text
    assert 'floodsight_inference_seconds_count{model="classifier"}' in text
    assert "floodsight_flood_probability_bucket" in text
    assert 'floodsight_model_ready{model="segmentation"} 1.0' in text


def test_unknown_paths_do_not_create_new_label_values(client):
    client.get("/this/does/not/exist/123")
    assert 'endpoint="/this/does/not/exist/123"' not in client.get("/metrics").text


# ------------------------------------------------------------------- drift
def test_drift_without_reference_says_so(client):
    body = client.get("/drift").json()
    assert body["status"] == "no_reference"
    assert body["retraining"]["hook_configured"] is False


def test_end_to_end_drift_detection_flags_retraining(make_client, tmp_dir):
    # Reference describes "normal" imagery (mid brightness, low contrast, bluish); we then send high-contrast noise.
    rng = np.random.default_rng(0)
    n = 300
    reference = build_reference(
        {
            "brightness": rng.normal(0.45, 0.03, n),
            "contrast": rng.normal(0.10, 0.01, n),
            "blue_red_ratio": rng.normal(0.30, 0.03, n),
            "green_red_ratio": rng.normal(0.10, 0.03, n),
            "flood_probability": rng.uniform(0, 1, n),
            "water_coverage": rng.uniform(0, 60, n),
        }
    )
    ref_path = tmp_dir / "reference.json"
    ref_path.write_text(json.dumps(reference))
    client = make_client(
        REFERENCE_PATH=str(ref_path), DRIFT_MIN_SAMPLES="5", DRIFT_EVAL_EVERY="2", DRIFT_CONSECUTIVE="2"
    )
    for i in range(8):
        r = client.post("/predict", files={"image": _file("n.png", png_bytes(seed=i))})
        assert r.status_code == 200

    body = client.get("/drift").json()
    assert body["status"] == "drift"
    assert body["drift_detected"] is True
    assert {"contrast", "blue_red_ratio"} <= set(body["drifted_features"])
    assert body["retraining"]["recommended"] is True
    text = client.get("/metrics").text
    assert "floodsight_drift_detected 1.0" in text
    assert "floodsight_retrain_recommended 1.0" in text
    assert 'floodsight_drift_psi{feature="contrast"}' in text


# ------------------------------------------------------------- admin hooks
def test_admin_endpoints_require_the_token(client):
    assert client.post("/retrain").status_code == 403
    assert client.post("/retrain", headers={"X-Admin-Token": "wrong"}).status_code == 403
    assert client.post("/reload-model").status_code == 403


def test_admin_endpoints_are_disabled_without_a_configured_token(make_client):
    client = make_client(ADMIN_TOKEN="")
    assert client.post("/retrain", headers={"X-Admin-Token": "anything"}).status_code == 503


def test_retrain_returns_501_when_hook_is_not_configured(client):
    r = client.post("/retrain", headers={"X-Admin-Token": "test-token"})
    assert r.status_code == 501


def test_reload_model_with_token(client):
    r = client.post("/reload-model", headers={"X-Admin-Token": "test-token"})
    assert r.status_code == 200
    assert r.json()["status"] == "reloaded"


def test_health_does_not_leak_error_details(client):
    body = client.get("/health").json()
    for item in body["models"].values():
        assert "errors" not in item and "reload_errors" not in item
