"""Serving-layer settings, read from environment variables (12-factor style).

Everything is read at application start-up (not import time) so tests and
containers can change behaviour purely through the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SOURCES = {"auto", "local", "registry"}


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _flag(name: str, default: bool = False) -> bool:
    return _env(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- model loading -------------------------------------------------
    model_source: str  # auto: local weights first, then MLflow registry | local | registry
    model_stage: str  # registry stage to serve (Phase 1 registers into "Staging")
    seg_model_name: str
    cls_model_name: str
    model_cache_dir: Path  # where registry downloads are cached
    allow_untrained: bool  # smoke tests only: serve random weights if nothing else is available
    # --- request limits ------------------------------------------------
    max_upload_bytes: int
    min_image_dim: int
    # --- admin endpoints + retraining hook -------------------------------
    admin_token: str
    github_repo: str  # "owner/name" that hosts .github/workflows/retrain.yml
    github_token: str  # fine-grained PAT with "Actions: write"
    github_workflow: str
    github_ref: str
    auto_retrain: bool
    retrain_cooldown_s: int
    # --- drift monitoring ----------------------------------------------
    reference_path: Path
    drift_window: int
    drift_min_samples: int
    drift_eval_every: int
    drift_min_features: int
    psi_warn: float
    psi_alert: float
    drift_consecutive: int
    # --- logging / runtime ---------------------------------------------
    log_dir: str
    log_level: str
    torch_threads: int


def load_settings() -> Settings:
    source = _env("MODEL_SOURCE", "auto").lower()
    if source not in _SOURCES:
        raise ValueError(f"MODEL_SOURCE must be one of {sorted(_SOURCES)}, got {source!r}")

    return Settings(
        model_source=source,
        model_stage=_env("MODEL_STAGE", "Staging"),
        seg_model_name=_env("SEG_MODEL_NAME", "AquaScan-mseg-resnet34"),
        cls_model_name=_env("CLS_MODEL_NAME", "AquaScan-mcls-resnet18"),
        model_cache_dir=Path(_env("MODEL_CACHE_DIR", "/tmp/aquascan-models")),
        allow_untrained=_flag("ALLOW_UNTRAINED"),
        max_upload_bytes=int(_env("MAX_UPLOAD_MB", "20")) * 1024 * 1024,
        min_image_dim=int(_env("MIN_IMAGE_DIM", "32")),
        admin_token=_env("ADMIN_TOKEN"),
        github_repo=_env("GITHUB_REPO"),
        github_token=_env("GITHUB_DISPATCH_TOKEN"),
        github_workflow=_env("RETRAIN_WORKFLOW", "retrain.yml"),
        github_ref=_env("GITHUB_REF_TO_RUN", "main"),
        auto_retrain=_flag("AUTO_RETRAIN"),
        retrain_cooldown_s=int(_env("RETRAIN_COOLDOWN_S", "86400")),
        reference_path=Path(_env("REFERENCE_PATH", str(ROOT / "metrics" / "reference_stats.json"))),
        drift_window=int(_env("DRIFT_WINDOW", "200")),
        drift_min_samples=int(_env("DRIFT_MIN_SAMPLES", "50")),
        drift_eval_every=int(_env("DRIFT_EVAL_EVERY", "10")),
        drift_min_features=int(_env("DRIFT_MIN_FEATURES", "2")),
        psi_warn=float(_env("PSI_WARN", "0.1")),
        psi_alert=float(_env("PSI_ALERT", "0.25")),
        drift_consecutive=int(_env("DRIFT_CONSECUTIVE", "3")),
        log_dir=_env("LOG_DIR"),
        log_level=_env("LOG_LEVEL", "INFO").upper(),
        torch_threads=int(_env("TORCH_THREADS", "0")) or min(4, os.cpu_count() or 1),
    )
