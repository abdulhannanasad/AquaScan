"""Model loading (local weights or MLflow Model Registry) and inference helpers.

Loading order with ``MODEL_SOURCE=auto`` (default):
  1. ``models/<weights>.pt`` on disk (e.g. after ``dvc pull``),
  2. the newest version registered in the MLflow Model Registry under the
     configured stage (Phase 1 registers into ``Staging``); the state-dict
     artifact logged next to that version is downloaded and loaded with
     ``weights_only=True``,
  3. random weights, only if ``ALLOW_UNTRAINED=1`` (CI smoke tests).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path

import numpy as np
import torch

from floodsight.config import CLS_MAIN_WEIGHTS, FLOOD_THRESHOLD, SEG_MAIN_WEIGHTS, WATER_THRESHOLD, load_params
from floodsight.models import build_classifier, build_unet, load_model_weights
from floodsight.preprocess import preprocess_np
from serving.settings import Settings

log = logging.getLogger("aquascan.inference")

READY_STATES = ("ready", "untrained")


class ModelNotReady(RuntimeError):
    """Raised when a request needs a model that is not loaded."""


# ---------------------------------------------------------------- pure helpers
@torch.inference_mode()
def segment_with(
    model: torch.nn.Module, rgb: np.ndarray, img_size: int, threshold: float = WATER_THRESHOLD
) -> np.ndarray:
    """Binary water mask (uint8, img_size x img_size) - the same space Phase 1 evaluated in."""
    x = torch.from_numpy(preprocess_np(rgb, img_size)).unsqueeze(0)
    prob = torch.sigmoid(model(x))[0, 0].numpy()
    return (prob >= threshold).astype(np.uint8)


@torch.inference_mode()
def classify_with(model: torch.nn.Module, rgb: np.ndarray, img_size: int) -> float:
    """Probability that the scene shows flooding."""
    x = torch.from_numpy(preprocess_np(rgb, img_size)).unsqueeze(0)
    return float(torch.sigmoid(model(x))[0, 0])


def flood_label(probability: float) -> str:
    return "flood_likely" if probability >= FLOOD_THRESHOLD else "flood_unlikely"


# ------------------------------------------------------------------- registry
def mlflow_tracking_uri() -> str | None:
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if uri:
        return uri
    owner, repo = os.getenv("DAGSHUB_REPO_OWNER", "").strip(), os.getenv("DAGSHUB_REPO_NAME", "").strip()
    return f"https://dagshub.com/{owner}/{repo}.mlflow" if owner and repo else None


def fetch_from_registry(settings: Settings, model_name: str, artifact: str, client=None) -> tuple[Path, str, str]:
    """Download the weights artifact of the newest ``model_name`` version in the configured stage.

    Returns (local_path, version, stage). Falls back to the newest version of any
    stage (with a warning) if nothing is in the configured stage.
    """
    if client is None:
        uri = mlflow_tracking_uri()
        if not uri:
            raise RuntimeError("no MLflow server configured (set DAGSHUB_REPO_OWNER/NAME or MLFLOW_TRACKING_URI)")
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(uri)
        client = MlflowClient()

    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise RuntimeError(f"no versions of '{model_name}' in the registry")
    in_stage = [v for v in versions if getattr(v, "current_stage", None) == settings.model_stage]
    if not in_stage:
        log.warning("no '%s' version of %s; using the newest version of any stage", settings.model_stage, model_name)
    chosen = max(in_stage or versions, key=lambda v: int(v.version))

    dest = settings.model_cache_dir / model_name / f"v{chosen.version}"
    target = dest / artifact
    if not target.exists():
        dest.mkdir(parents=True, exist_ok=True)
        client.download_artifacts(chosen.run_id, artifact, str(dest))
    return target, str(chosen.version), str(getattr(chosen, "current_stage", None))


def _file_tag(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------------- store
class ModelStore:
    """Holds the segmentation U-Net and the flood classifier; supports hot reload."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.img_size = int(load_params()["img_size"])
        self._lock = threading.RLock()
        self._seg: torch.nn.Module | None = None
        self._cls: torch.nn.Module | None = None
        blank = {"status": "missing", "source": None, "version": None, "stage": None, "errors": ["not loaded yet"]}
        self.info: dict[str, dict] = {"segmentation": dict(blank), "classifier": dict(blank)}

    def load(self) -> None:
        """(Re)load both models. A model that fails to load keeps its previous version."""
        seg, seg_info = self._load_one(build_unet, SEG_MAIN_WEIGHTS, self.settings.seg_model_name)
        cls, cls_info = self._load_one(build_classifier, CLS_MAIN_WEIGHTS, self.settings.cls_model_name)
        with self._lock:
            for key, model, info in (("segmentation", seg, seg_info), ("classifier", cls, cls_info)):
                if model is not None:
                    setattr(self, "_seg" if key == "segmentation" else "_cls", model)
                    self.info[key] = info
                elif getattr(self, "_seg" if key == "segmentation" else "_cls") is None:
                    self.info[key] = info
                else:  # keep serving the old model, but record why the reload failed
                    self.info[key] = {**self.info[key], "reload_errors": info["errors"]}

    def _load_one(self, builder, local_path: Path, registry_name: str):
        s, errors = self.settings, []
        if s.model_source in ("auto", "local"):
            if Path(local_path).exists():
                try:
                    model = load_model_weights(builder(pretrained=False), Path(local_path))
                    return model, {
                        "status": "ready",
                        "source": "local",
                        "version": _file_tag(local_path),
                        "stage": None,
                    }
                except Exception as exc:  # noqa: BLE001 - report and fall through
                    errors.append(f"local: {exc}"[:300])
            else:
                errors.append(f"local: {local_path} not found")
        if s.model_source in ("auto", "registry"):
            try:
                path, version, stage = fetch_from_registry(s, registry_name, Path(local_path).name)
                model = load_model_weights(builder(pretrained=False), path)
                return model, {"status": "ready", "source": "registry", "version": version, "stage": stage}
            except Exception as exc:  # noqa: BLE001
                errors.append(f"registry: {exc}"[:300])
        if s.allow_untrained:
            log.warning(
                "serving RANDOM weights for %s (ALLOW_UNTRAINED=1), predictions are meaningless; load errors: %s",
                registry_name,
                errors,
            )
            model = builder(pretrained=False).eval()
            return model, {
                "status": "untrained",
                "source": "random-init",
                "version": "none",
                "stage": None,
                "errors": errors,
            }
        log.error("could not load %s: %s", registry_name, errors)
        return None, {"status": "missing", "source": None, "version": None, "stage": None, "errors": errors}

    # ------------------------------------------------------------------ state
    def status(self) -> dict[str, dict]:
        with self._lock:
            return {k: dict(v) for k, v in self.info.items()}

    @property
    def ready(self) -> bool:
        return all(v["status"] in READY_STATES for v in self.status().values())

    # -------------------------------------------------------------- inference
    def segment(self, rgb: np.ndarray) -> np.ndarray:
        with self._lock:
            model = self._seg
        if model is None:
            raise ModelNotReady("segmentation model is not loaded")
        return segment_with(model, rgb, self.img_size)

    def classify(self, rgb: np.ndarray) -> float:
        with self._lock:
            model = self._cls
        if model is None:
            raise ModelNotReady("classifier model is not loaded")
        return classify_with(model, rgb, self.img_size)
