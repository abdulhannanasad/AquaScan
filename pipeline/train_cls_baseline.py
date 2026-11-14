"""Stage 4c: Train baseline flood classifier (Color Histograms + LogisticRegression)."""
import json
import time
from pathlib import Path

import cv2
import joblib
import mlflow
import numpy as np

from floodsight.config import CLS_BASELINE_WEIGHTS, IMG_EXT, METRICS_DIR, PROCESSED_DIR, load_params
from floodsight.models import build_cls_baseline
from floodsight.preprocess import extract_color_features
from floodsight.tracking import setup_mlflow
from pipeline._train_utils import compute_cls_metrics, set_seed


def load_feature_split(split_dir: Path, img_size: int, bins: int) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for label, folder in enumerate(("0_no_flood", "1_flood")):
        cls_dir = split_dir / folder
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXT:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"Failed to read image: {p}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                xs.append(extract_color_features(rgb, size=min(img_size, 128), bins=bins))
                ys.append(label)
    if not xs:
        raise RuntimeError(f"No classification images found in {split_dir}")
    return np.vstack(xs), np.array(ys, dtype=np.int64)


def main() -> None:
    params = load_params()
    seed = int(params["seed"])
    img_size = int(params["img_size"])
    cfg = params["cls_baseline"]
    set_seed(seed)

    bins = int(cfg.get("hist_bins", 16))
    cls_dir = PROCESSED_DIR / "classification"
    x_train, y_train = load_feature_split(cls_dir / "train", img_size, bins)
    x_val, y_val = load_feature_split(cls_dir / "val", img_size, bins)

    model = build_cls_baseline(max_iter=int(cfg.get("max_iter", 500)), seed=seed)

    setup_mlflow("floodsight-classification")
    with mlflow.start_run(run_name="baseline-logreg-color"):
        mlflow.log_params(
            {
                "model_name": "LogisticRegression-ColorHist",
                "role": "baseline",
                "seed": seed,
                "img_size": img_size,
                **cfg,
                "n_features": int(x_train.shape[1]),
            }
        )
        model.fit(x_train, y_train)
        val_prob = model.predict_proba(x_val)[:, 1]
        val_metrics = compute_cls_metrics(y_val, val_prob)

        # Single-sample CPU feature + inference latency
        sample = x_val[:1]
        t0 = time.perf_counter()
        for _ in range(50):
            model.predict_proba(sample)
        latency_ms = round((time.perf_counter() - t0) / 50 * 1000.0, 3)

        CLS_BASELINE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, CLS_BASELINE_WEIGHTS)

        result = {
            "model": "LogisticRegression-ColorHist",
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "cpu_latency_ms": latency_ms,
        }
        mlflow.log_metrics({k: v for k, v in result.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(CLS_BASELINE_WEIGHTS))
        mlflow.sklearn.log_model(model, artifact_path="model")

        out_metrics = METRICS_DIR / "train_cls_baseline.json"
        out_metrics.parent.mkdir(parents=True, exist_ok=True)
        out_metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[cls_baseline] Saved {CLS_BASELINE_WEIGHTS} -> {result}")


if __name__ == "__main__":
    main()

