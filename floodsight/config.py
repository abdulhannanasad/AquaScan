"""Central paths, thresholds, and parameter loading for FloodSight."""
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.getenv("FLOODSIGHT_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = Path(os.getenv("FLOODSIGHT_MODELS_DIR", ROOT / "models"))
METRICS_DIR = Path(os.getenv("FLOODSIGHT_METRICS_DIR", ROOT / "metrics"))

SEG_BASELINE_WEIGHTS = MODELS_DIR / "seg_baseline.pt"
SEG_MAIN_WEIGHTS = MODELS_DIR / "unet_resnet34.pt"
CLS_BASELINE_WEIGHTS = MODELS_DIR / "cls_baseline.joblib"
CLS_MAIN_WEIGHTS = MODELS_DIR / "flood_classifier.pt"

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
WATER_THRESHOLD = float(os.getenv("WATER_THRESHOLD", "0.5"))
FLOOD_THRESHOLD = float(os.getenv("FLOOD_THRESHOLD", "0.5"))


def load_params(path: Path = ROOT / "params.yaml") -> dict[str, Any]:
    """Load pipeline parameters from YAML."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
