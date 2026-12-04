"""FastAPI inference service for AquaScan / FloodSight.

Endpoints
  GET  /health        liveness + which model versions are loaded (503 until models are ready)
  POST /predict       single image  -> flood probability + visible water mask
                      pre + post    -> newly flooded vs permanent water masks
  GET  /metrics       Prometheus exposition
  GET  /drift         current drift report + retraining state
  POST /retrain       (admin) dispatch the GitHub Actions retraining workflow
  POST /reload-model  (admin) reload models from disk / MLflow registry without a restart
"""

from __future__ import annotations

import base64
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager

import cv2
import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from floodsight.change import coverage_percent, flood_change
from floodsight.config import FLOOD_THRESHOLD
from serving import __version__
from serving import metrics as m
from serving.drift import DriftMonitor, image_features, load_reference
from serving.inference import ModelNotReady, ModelStore, flood_label
from serving.logging_setup import log_event, setup_logging
from serving.retrain import RetrainNotConfigured, RetrainPolicy
from serving.settings import Settings, load_settings

log = logging.getLogger("aquascan.api")

KNOWN_PATHS = {"/health", "/predict", "/metrics", "/drift", "/retrain", "/reload-model", "/docs", "/openapi.json"}
QUIET_PATHS = {"/health", "/metrics"}  # scraped/probed constantly; keep them out of the request log


# ---------------------------------------------------------------- helpers
def _read_image(upload: UploadFile, settings: Settings) -> np.ndarray:
    data = upload.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            413, f"'{upload.filename}' exceeds the {settings.max_upload_bytes // 2**20} MB upload limit."
        )
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, f"Could not decode '{upload.filename}' as an image (use PNG, JPEG or TIFF).")
    h, w = bgr.shape[:2]
    if min(h, w) < settings.min_image_dim:
        raise HTTPException(400, f"'{upload.filename}' is {w}x{h}; the minimum side is {settings.min_image_dim}px.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _png_b64(mask01: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", (mask01 * 255).astype(np.uint8))
    return base64.b64encode(buf.tobytes()).decode()


def require_admin(request: Request, x_admin_token: str | None = Header(default=None)) -> None:
    expected = request.app.state.settings.admin_token
    if not expected:
        raise HTTPException(503, "Admin endpoints are disabled (ADMIN_TOKEN is not set).")
    if not x_admin_token or not secrets.compare_digest(x_admin_token.encode(), expected.encode()):
        raise HTTPException(403, "Invalid admin token.")


def _observe(state, values: dict[str, float]) -> None:
    """Feed the drift monitor; when it produced a fresh report, publish it and update the retrain policy."""
    report = state.drift.add(values)
    if report is not None:
        m.publish_drift(report)
        state.policy.observe(report)


# -------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    setup_logging(settings.log_dir, settings.log_level)
    torch.set_num_threads(settings.torch_threads)

    store = ModelStore(settings)
    try:
        store.load()
    except Exception:  # noqa: BLE001 - the service should still start and report 'unavailable'
        log.exception("model loading crashed")
    reference = load_reference(settings.reference_path)
    app.state.settings = settings
    app.state.store = store
    app.state.drift = DriftMonitor(
        reference,
        window=settings.drift_window,
        min_samples=settings.drift_min_samples,
        eval_every=settings.drift_eval_every,
        warn=settings.psi_warn,
        alert=settings.psi_alert,
        min_features=settings.drift_min_features,
    )
    app.state.policy = RetrainPolicy(settings)
    m.publish_model_state(store.status())
    m.DRIFT_DETECTED.set(0)  # so dashboards show "OK" rather than "No data" before the first evaluation
    m.RETRAIN_RECOMMENDED.set(0)
    log_event(
        log,
        "startup",
        version=__version__,
        models=store.status(),
        drift_reference_loaded=app.state.drift.has_reference,
        model_source=settings.model_source,
    )
    yield
    log_event(log, "shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="AquaScan / FloodSight API",
        version=__version__,
        description="Satellite flood detection: single-image flood prediction and before/after change detection.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        path = request.url.path
        endpoint = path if path in KNOWN_PATHS else "other"  # bounded label cardinality
        request_id = uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        start, status = time.perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed = time.perf_counter() - start
            if path != "/metrics":
                m.REQUESTS.labels(endpoint, request.method, str(status)).inc()
                m.REQUEST_LATENCY.labels(endpoint).observe(elapsed)
            if path not in QUIET_PATHS:
                log_event(
                    log,
                    "request",
                    logging.ERROR if status >= 500 else logging.INFO,
                    request_id=request_id,
                    method=request.method,
                    path=path,
                    status=status,
                    latency_ms=round(elapsed * 1000, 1),
                )

    # ---------------------------------------------------------------- health
    @app.get("/health", summary="Liveness and model status")
    def health(request: Request, response: Response):
        store: ModelStore = request.app.state.store
        info = store.status()
        if not store.ready:
            response.status_code = 503
            status = "unavailable"
        elif any(v["status"] == "untrained" for v in info.values()):
            status = "untrained"
        else:
            status = "ok"
        # Error details (paths, URLs) stay in the logs; this endpoint is public.
        hidden = ("errors", "reload_errors")
        public = {k: {f: v for f, v in item.items() if f not in hidden} for k, item in info.items()}
        return {"status": status, "version": __version__, "models": public}

    # --------------------------------------------------------------- predict
    @app.post("/predict", summary="Predict flooding from one image or a before/after pair")
    def predict(
        request: Request,
        image: UploadFile | None = File(None, description="Single satellite/aerial image"),
        pre: UploadFile | None = File(None, description="Pre-flood image (use with `post`)"),
        post: UploadFile | None = File(None, description="Post-flood image (use with `pre`)"),
        include_masks: bool = True,
    ):
        state = request.app.state
        t0 = time.perf_counter()
        if image is not None and (pre is not None or post is not None):
            raise HTTPException(400, "Send either 'image' or the pair 'pre' + 'post', not both.")
        try:
            if image is not None:
                result = _predict_single(state, _read_image(image, state.settings), include_masks)
            elif pre is not None and post is not None:
                result = _predict_pair(
                    state, _read_image(pre, state.settings), _read_image(post, state.settings), include_masks
                )
            else:
                raise HTTPException(
                    400, "Send either 'image' (single-image mode) or both 'pre' and 'post' (before/after mode)."
                )
        except ModelNotReady as exc:
            raise HTTPException(503, str(exc)) from exc

        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        result["request_id"] = request.state.request_id
        result["models"] = {
            k: {"version": v["version"], "source": v["source"]} for k, v in state.store.status().items()
        }
        log_event(
            log,
            "predict",
            **{k: v for k, v in result.items() if not k.endswith("_png") and k != "models"},
        )
        return result

    # --------------------------------------------------------------- metrics
    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(m.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    # ----------------------------------------------------------------- drift
    @app.get("/drift", summary="Current drift report and retraining state")
    def drift(request: Request):
        state = request.app.state
        report = state.drift.report()
        m.publish_drift(report)
        return {**report, "retraining": state.policy.state()}

    # ----------------------------------------------------------- admin hooks
    @app.post("/retrain", dependencies=[Depends(require_admin)], summary="(admin) trigger the retraining workflow")
    def retrain(request: Request, reason: str = "manual request"):
        try:
            result = request.app.state.policy.trigger(reason, source="manual")
        except RetrainNotConfigured as exc:
            raise HTTPException(501, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Could not dispatch the workflow: {exc}") from exc
        return {"status": "dispatched", **result}

    @app.post("/reload-model", dependencies=[Depends(require_admin)], summary="(admin) reload models without a restart")
    def reload_model(request: Request):
        store: ModelStore = request.app.state.store
        store.load()
        m.publish_model_state(store.status())
        log_event(log, "models_reloaded", models=store.status())
        return {"status": "reloaded", "models": store.status()}

    return app


# --------------------------------------------------------------- prediction
def _predict_single(state, rgb: np.ndarray, include_masks: bool) -> dict:
    store: ModelStore = state.store
    with m.INFERENCE_SECONDS.labels("classifier").time():
        prob = store.classify(rgb)
    with m.INFERENCE_SECONDS.labels("segmentation").time():
        water = store.segment(rgb)
    label, water_pct = flood_label(prob), coverage_percent(water)

    m.PREDICTIONS.labels("single", label).inc()
    m.FLOOD_PROBABILITY.observe(prob)
    m.WATER_COVERAGE.observe(water_pct)
    _observe(state, {**image_features(rgb), "flood_probability": prob, "water_coverage": water_pct})

    return {
        "mode": "single",
        "flood_probability": round(prob, 4),
        "label": label,
        "threshold": FLOOD_THRESHOLD,
        "water_percent": round(water_pct, 3),
        "mask_size": list(water.shape[::-1]),
        "water_mask_png": _png_b64(water) if include_masks else None,
    }


def _predict_pair(state, pre_rgb: np.ndarray, post_rgb: np.ndarray, include_masks: bool) -> dict:
    store: ModelStore = state.store
    with m.INFERENCE_SECONDS.labels("segmentation").time():
        pre_mask = store.segment(pre_rgb)
        post_mask = store.segment(post_rgb)
    flood, permanent = flood_change(pre_mask, post_mask)
    flood_pct, perm_pct = coverage_percent(flood), coverage_percent(permanent)

    m.PREDICTIONS.labels("change", "flood_detected" if flood_pct >= 1.0 else "no_significant_flooding").inc()
    for rgb, mask in ((pre_rgb, pre_mask), (post_rgb, post_mask)):
        water_pct = coverage_percent(mask)
        m.WATER_COVERAGE.observe(water_pct)
        _observe(state, {**image_features(rgb), "water_coverage": water_pct})

    return {
        "mode": "change",
        "flood_percent": round(flood_pct, 3),
        "permanent_water_percent": round(perm_pct, 3),
        "mask_size": list(flood.shape[::-1]),
        "flood_mask_png": _png_b64(flood) if include_masks else None,
        "permanent_mask_png": _png_b64(permanent) if include_masks else None,
    }


app = create_app()
