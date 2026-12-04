"""AquaScan / FloodSight dashboard (Streamlit). Talks to the FastAPI service over HTTP only."""

import base64
import io
import os

import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageOps

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
GRAFANA_URL = os.getenv("GRAFANA_URL", "").rstrip("/")
FLOOD_RGB, WATER_RGB = (255, 50, 50), (40, 120, 255)
IMAGE_TYPES = ["png", "jpg", "jpeg", "tif", "tiff"]

st.set_page_config(page_title="AquaScan", page_icon="🌊", layout="wide")


# ----------------------------------------------------------------- helpers
def load_image(uploaded) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(uploaded.getvalue()))).convert("RGB")
    img.thumbnail((1024, 1024))  # keep overlays light; masks are upsampled to this size
    return img


def decode_mask(b64: str, size: tuple[int, int]) -> np.ndarray:
    mask = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L").resize(size, Image.NEAREST)
    return np.array(mask) > 127


def overlay(base: Image.Image, layers, alpha: float) -> np.ndarray:
    out = np.array(base).astype(np.float32)
    for mask, color in layers:
        out[mask] = (1 - alpha) * out[mask] + alpha * np.array(color, dtype=np.float32)
    return out.astype(np.uint8)


def post_predict(files: dict):
    try:
        r = requests.post(f"{API_URL}/predict", files=files, timeout=180)
    except requests.RequestException as exc:
        st.error(f"Could not reach the API at {API_URL}: {exc}")
        return None
    if r.status_code != 200:
        try:
            st.error(r.json().get("detail", r.text))
        except ValueError:
            st.error(f"API error {r.status_code}: {r.text[:300]}")
        return None
    return r.json()


def as_file(uploaded):
    return (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")


def get_json(path: str):
    try:
        r = requests.get(f"{API_URL}{path}", timeout=5)
        return r.status_code, r.json()
    except (requests.RequestException, ValueError):
        return None, None


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🌊 AquaScan")
    st.caption("Satellite flood detection and prediction")
    code, health = get_json("/health")
    if health is None:
        st.error("API unreachable")
    else:
        {"ok": st.success, "untrained": st.warning, "unavailable": st.error}.get(health["status"], st.info)(
            f"API status: {health['status']}"
        )
        for name, info in health["models"].items():
            st.write(f"**{name}** — {info['status']}, {info['source']} v{info['version']}")
        if health["status"] == "untrained":
            st.caption("Random weights (smoke-test mode): predictions are meaningless.")
    st.markdown(f"[API docs]({API_URL.replace('http://api:8000', 'http://localhost:8000')}/docs)")
    if GRAFANA_URL:
        st.markdown(f"[Grafana dashboard]({GRAFANA_URL})")

tab_single, tab_pair, tab_monitor = st.tabs(["Single image", "Before / after", "Monitoring"])

# ------------------------------------------------------------ single image
with tab_single:
    st.subheader("Is this area flooded?")
    single = st.file_uploader("Satellite or aerial image", type=IMAGE_TYPES, key="single")
    if st.button("Predict", type="primary", disabled=single is None, key="go_single"):
        with st.spinner("Running the models..."):
            st.session_state["single_result"] = post_predict({"image": as_file(single)})

    result = st.session_state.get("single_result")
    if result and single:
        img = load_image(single)
        left, right = st.columns(2)
        left.image(img, caption="Input", use_container_width=True)
        with right:
            prob = result["flood_probability"]
            (st.error if result["label"] == "flood_likely" else st.success)(
                f"{'Flood likely' if result['label'] == 'flood_likely' else 'Flood unlikely'} ({prob:.0%})"
            )
            st.progress(min(max(prob, 0.0), 1.0))
            if result.get("water_mask_png"):
                alpha = st.slider("Water overlay opacity", 0.0, 1.0, 0.5, 0.05, key="alpha_single")
                water = decode_mask(result["water_mask_png"], img.size)
                st.image(
                    overlay(img, [(water, WATER_RGB)], alpha),
                    use_container_width=True,
                    caption=f"Detected surface water: {result['water_percent']:.1f}% of the image",
                )
            st.caption(f"Latency {result['latency_ms']:.0f} ms · request {result['request_id']}")

# ----------------------------------------------------------- before / after
with tab_pair:
    st.subheader("What changed after the event?")
    c1, c2 = st.columns(2)
    pre = c1.file_uploader("Pre-flood image", type=IMAGE_TYPES, key="pre")
    post = c2.file_uploader("Post-flood image", type=IMAGE_TYPES, key="post")
    if st.button("Detect flooded area", type="primary", disabled=not (pre and post), key="go_pair"):
        with st.spinner("Segmenting both images..."):
            st.session_state["pair_result"] = post_predict({"pre": as_file(pre), "post": as_file(post)})

    result = st.session_state.get("pair_result")
    if result and pre and post:
        pre_img, post_img = load_image(pre), load_image(post)
        flood = decode_mask(result["flood_mask_png"], post_img.size)
        permanent = decode_mask(result["permanent_mask_png"], post_img.size)
        m1, m2, m3 = st.columns(3)
        m1.metric("Newly flooded", f"{result['flood_percent']:.2f}% of image")
        m2.metric("Permanent water", f"{result['permanent_water_percent']:.2f}% of image")
        m3.metric("Latency", f"{result['latency_ms']:.0f} ms")
        alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.6, 0.05, key="alpha_pair")
        a, b, c = st.columns(3)
        a.image(pre_img, caption="Pre-flood", use_container_width=True)
        b.image(post_img, caption="Post-flood", use_container_width=True)
        c.image(
            overlay(post_img, [(permanent, WATER_RGB), (flood, FLOOD_RGB)], alpha),
            use_container_width=True,
            caption="Red = newly flooded, blue = permanent water",
        )
        st.download_button(
            "Download flood mask (PNG)",
            base64.b64decode(result["flood_mask_png"]),
            file_name="flood_mask.png",
            mime="image/png",
        )

# --------------------------------------------------------------- monitoring
with tab_monitor:
    st.subheader("Model and data health")
    code, drift = get_json("/drift")
    if drift is None:
        st.warning("Drift report unavailable (API unreachable).")
    else:
        status = drift["status"]
        {"ok": st.success, "warn": st.warning, "drift": st.error}.get(status, st.info)(
            {
                "no_reference": "No reference statistics loaded: run `dvc repro reference` and rebuild the image.",
                "collecting": "Collecting samples: not enough live requests yet to compare with training data.",
                "ok": "Live data matches the training distribution.",
                "warn": "Moderate shift in at least one feature.",
                "drift": "Drift detected: live data differs from the training distribution.",
            }.get(status, status)
        )
        rows = [
            {
                "feature": name,
                "samples": d["n"],
                "PSI": d["psi"],
                "level": d["level"],
                "training mean": d.get("ref_mean"),
                "live mean": d.get("live_mean"),
            }
            for name, d in drift["features"].items()
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        t = drift["thresholds"]
        st.caption(
            f"PSI < {t['warn']} stable · {t['warn']}–{t['alert']} moderate · ≥ {t['alert']} drift. "
            f"Drift is flagged when ≥ {t['min_features']} features drift; window = last {drift['window']} requests."
        )
        rt = drift["retraining"]
        st.write(
            f"**Retraining:** {'recommended' if rt['recommended'] else 'not needed'} "
            f"({rt['consecutive_drift_reports']}/{rt['needed_for_recommendation']} consecutive drifted checks) · "
            f"hook {'configured' if rt['hook_configured'] else 'not configured'} · "
            f"auto-retrain {'on' if rt['auto_retrain'] else 'off'}"
        )
    if GRAFANA_URL:
        st.link_button("Open Grafana dashboard", GRAFANA_URL)
