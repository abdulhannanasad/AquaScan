"""Data and prediction drift detection using the Population Stability Index (PSI).

Reference statistics are computed once from the training data by
``pipeline/make_reference.py`` (a DVC stage) and stored in
``metrics/reference_stats.json``. At serving time every request adds one
sample per feature to a rolling window, and the window is compared with the
reference:

    PSI = sum_i (actual_i - expected_i) * ln(actual_i / expected_i)

Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.
PSI is noisy on small samples (expected value under *no* drift is roughly
(bins - 1) / n), which is why this module uses 5 bins and waits for a minimum
number of samples before reporting anything.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

DATA_FEATURES = ("brightness", "contrast", "blue_red_ratio", "green_red_ratio")
PRED_FEATURES = ("flood_probability", "water_coverage")
ALL_FEATURES = DATA_FEATURES + PRED_FEATURES

_EPS = 1e-4  # floor for bin fractions so ln() stays finite


def image_features(rgb: np.ndarray) -> dict[str, float]:
    """Cheap, resolution-independent image statistics (same code for reference and serving)."""
    small = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    eps = 1e-5
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "blue_red_ratio": float(((b - r) / (b + r + eps)).mean()),
        "green_red_ratio": float(((g - r) / (g + r + eps)).mean()),
    }


def _bin_counts(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.bincount(np.digitize(values, edges), minlength=len(edges) + 1)


def build_reference(samples: Mapping[str, Sequence[float]], bins: int = 5) -> dict:
    """Quantile-bin each feature's reference samples and store the bin fractions."""
    features: dict[str, dict] = {}
    for name, values in samples.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size < 20:  # too few samples to say anything useful
            continue
        edges = np.unique(np.quantile(arr, np.linspace(0, 1, bins + 1)[1:-1]))
        counts = _bin_counts(arr, edges)
        features[name] = {
            "n": int(arr.size),
            "edges": [float(e) for e in edges],
            "fractions": [float(c) / arr.size for c in counts],
            "mean": float(arr.mean()),
            "std": float(arr.std()),
        }
    return {"bins": bins, "features": features}


def load_reference(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def psi(expected: Sequence[float], counts: Sequence[int]) -> float:
    e = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    counts = np.asarray(counts, dtype=float)
    a = np.clip(counts / max(counts.sum(), 1.0), _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


class DriftMonitor:
    """Rolling-window drift tracker. Thread-safe; one instance per API process."""

    def __init__(
        self,
        reference: dict | None,
        *,
        window: int = 200,
        min_samples: int = 50,
        eval_every: int = 10,
        warn: float = 0.1,
        alert: float = 0.25,
        min_features: int = 2,
    ):
        self.reference = reference
        self.min_samples = min_samples
        self.eval_every = eval_every
        self.warn, self.alert, self.min_features = warn, alert, min_features
        self._window = window
        self._values: dict[str, deque] = {f: deque(maxlen=window) for f in ALL_FEATURES}
        self._since_eval = 0
        self._lock = threading.Lock()

    @property
    def has_reference(self) -> bool:
        return bool(self.reference and self.reference.get("features"))

    def add(self, values: Mapping[str, float]) -> dict | None:
        """Record one observation. Returns a fresh report when an evaluation is due, else None."""
        with self._lock:
            for name, value in values.items():
                if name in self._values and np.isfinite(value):
                    self._values[name].append(float(value))
            self._since_eval += 1
            if self._since_eval < self.eval_every:
                return None
            self._since_eval = 0
            return self._report_locked()

    def report(self) -> dict:
        with self._lock:
            return self._report_locked()

    def _report_locked(self) -> dict:
        features: dict[str, dict] = {}
        ref_features = (self.reference or {}).get("features", {})
        for name in ALL_FEATURES:
            live = np.asarray(self._values[name], dtype=float)
            ref = ref_features.get(name)
            entry: dict = {"n": int(live.size), "psi": None, "level": "insufficient_data"}
            if ref:
                entry["ref_mean"] = round(ref["mean"], 4)
            if live.size:
                entry["live_mean"] = round(float(live.mean()), 4)
            if ref and live.size >= self.min_samples:
                value = psi(ref["fractions"], _bin_counts(live, np.asarray(ref["edges"])))
                entry["psi"] = round(value, 4)
                entry["level"] = "drift" if value >= self.alert else "warn" if value >= self.warn else "ok"
            features[name] = entry

        drifted = [n for n, d in features.items() if d["level"] == "drift"]
        measured = [d for d in features.values() if d["psi"] is not None]
        detected = len(drifted) >= self.min_features
        if not self.has_reference:
            status = "no_reference"
        elif not measured:
            status = "collecting"
        elif detected:
            status = "drift"
        elif any(d["level"] in ("warn", "drift") for d in measured):
            status = "warn"
        else:
            status = "ok"
        return {
            "status": status,
            "drift_detected": detected,
            "drifted_features": drifted,
            "features": features,
            "thresholds": {"warn": self.warn, "alert": self.alert, "min_features": self.min_features},
            "window": self._window,
            "min_samples": self.min_samples,
        }
