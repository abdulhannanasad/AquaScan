"""Prometheus metrics for the inference service (own registry, no global state leaks)."""

from __future__ import annotations

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    GCCollector,
    Histogram,
    PlatformCollector,
    ProcessCollector,
)

REGISTRY = CollectorRegistry()
ProcessCollector(registry=REGISTRY)
PlatformCollector(registry=REGISTRY)
GCCollector(registry=REGISTRY)

# --- service health -------------------------------------------------------
REQUESTS = Counter(
    "floodsight_requests_total", "HTTP requests handled.", ["endpoint", "method", "status"], registry=REGISTRY
)
REQUEST_LATENCY = Histogram(
    "floodsight_request_latency_seconds",
    "End-to-end HTTP request latency.",
    ["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
    registry=REGISTRY,
)
INFERENCE_SECONDS = Histogram(
    "floodsight_inference_seconds",
    "Model forward-pass time.",
    ["model"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2),
    registry=REGISTRY,
)

# --- model behaviour ------------------------------------------------------
PREDICTIONS = Counter("floodsight_predictions_total", "Predictions served.", ["mode", "label"], registry=REGISTRY)
FLOOD_PROBABILITY = Histogram(
    "floodsight_flood_probability",
    "Distribution of single-image flood probabilities.",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    registry=REGISTRY,
)
WATER_COVERAGE = Histogram(
    "floodsight_water_coverage_percent",
    "Distribution of predicted water coverage per image (%).",
    buckets=(1, 2.5, 5, 10, 20, 30, 40, 50, 60, 80, 100),
    registry=REGISTRY,
)

# --- model registry state -------------------------------------------------
MODEL_READY = Gauge("floodsight_model_ready", "1 if the model can serve requests.", ["model"], registry=REGISTRY)
MODEL_INFO = Gauge(
    "floodsight_model_info",
    "Which model version is being served (value is always 1).",
    ["model", "source", "version", "stage", "status"],
    registry=REGISTRY,
)

# --- drift + retraining ---------------------------------------------------
DRIFT_PSI = Gauge(
    "floodsight_drift_psi",
    "Population Stability Index of live data vs training reference.",
    ["feature"],
    registry=REGISTRY,
)
DRIFT_DETECTED = Gauge(
    "floodsight_drift_detected", "1 if data/prediction drift is currently flagged.", registry=REGISTRY
)
RETRAIN_RECOMMENDED = Gauge(
    "floodsight_retrain_recommended", "1 if drift persisted long enough to recommend retraining.", registry=REGISTRY
)
RETRAIN_TRIGGERS = Counter(
    "floodsight_retrain_triggers_total", "Retraining pipeline triggers sent.", ["source"], registry=REGISTRY
)


def publish_model_state(info: dict[str, dict]) -> None:
    """Mirror the model store's state into Prometheus gauges (called at start-up and on reload)."""
    MODEL_INFO.clear()
    for name, item in info.items():
        MODEL_READY.labels(name).set(1 if item["status"] in ("ready", "untrained") else 0)
        MODEL_INFO.labels(
            name, str(item.get("source")), str(item.get("version")), str(item.get("stage")), item["status"]
        ).set(1)


def publish_drift(report: dict) -> None:
    """Mirror a drift report into Prometheus gauges."""
    for feature, detail in report["features"].items():
        if detail["psi"] is not None:
            DRIFT_PSI.labels(feature).set(detail["psi"])
    DRIFT_DETECTED.set(1 if report["drift_detected"] else 0)
