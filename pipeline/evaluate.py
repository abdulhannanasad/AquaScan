"""Stage 5: Evaluate baseline vs main models on held-out test split + change detection check."""
import json

import joblib
import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from floodsight.change import coverage_percent, flood_change
from floodsight.config import (
    CLS_BASELINE_WEIGHTS,
    CLS_MAIN_WEIGHTS,
    METRICS_DIR,
    PROCESSED_DIR,
    SEG_BASELINE_WEIGHTS,
    SEG_MAIN_WEIGHTS,
    WATER_THRESHOLD,
    load_params,
)
from floodsight.models import build_classifier, build_seg_baseline, build_unet, load_model_weights
from floodsight.tracking import setup_mlflow
from pipeline._train_utils import (
    ClsProcessedDataset,
    SegProcessedDataset,
    compute_cls_metrics,
    evaluate_seg_loader,
    measure_cpu_latency_ms,
)
from pipeline.train_cls_baseline import load_feature_split


def _verify_change_detection(seg_model: torch.nn.Module, seg_test_ds: SegProcessedDataset, device: torch.device) -> dict:
    """Exercise change detection across adjacent held-out test predictions."""
    seg_model.eval()
    masks: list[np.ndarray] = []
    limit = min(len(seg_test_ds), 10)
    with torch.inference_mode():
        for i in range(limit):
            x, _ = seg_test_ds[i]
            prob = torch.sigmoid(seg_model(x.unsqueeze(0).to(device)))[0, 0].cpu().numpy()
            masks.append((prob >= WATER_THRESHOLD).astype(np.uint8))

    if len(masks) < 2:
        return {"pairs_checked": 0, "mean_new_flood_pct": 0.0, "mean_permanent_water_pct": 0.0}

    flood_pcts, perm_pcts = [], []
    for i in range(len(masks) - 1):
        flood, perm = flood_change(masks[i], masks[i + 1])
        flood_pcts.append(coverage_percent(flood))
        perm_pcts.append(coverage_percent(perm))

    return {
        "pairs_checked": len(flood_pcts),
        "mean_new_flood_pct": round(float(np.mean(flood_pcts)), 3),
        "mean_permanent_water_pct": round(float(np.mean(perm_pcts)), 3),
    }


def main() -> None:
    params = load_params()
    img_size = int(params["img_size"])
    device = torch.device("cpu")

    seg_test_ds = SegProcessedDataset(PROCESSED_DIR / "segmentation" / "test", img_size, augment=False)
    seg_test_dl = DataLoader(seg_test_ds, batch_size=int(params["seg_unet"]["batch_size"]), shuffle=False, num_workers=0)

    seg_base = load_model_weights(build_seg_baseline(), SEG_BASELINE_WEIGHTS, device=device)
    seg_main = load_model_weights(build_unet(), SEG_MAIN_WEIGHTS, device=device)

    seg_base_metrics = evaluate_seg_loader(seg_base, seg_test_dl, device)
    seg_base_metrics["cpu_latency_ms"] = measure_cpu_latency_ms(seg_base, img_size)

    seg_main_metrics = evaluate_seg_loader(seg_main, seg_test_dl, device)
    seg_main_metrics["cpu_latency_ms"] = measure_cpu_latency_ms(seg_main, img_size)
    change_check = _verify_change_detection(seg_main, seg_test_ds, device)

    # Classification test evaluation
    bins = int(params.get("cls_baseline", {}).get("hist_bins", 16))
    x_test_feat, y_test_feat = load_feature_split(PROCESSED_DIR / "classification" / "test", img_size, bins)
    cls_base = joblib.load(CLS_BASELINE_WEIGHTS)
    cls_base_prob = cls_base.predict_proba(x_test_feat)[:, 1]
    cls_base_metrics = compute_cls_metrics(y_test_feat, cls_base_prob)

    cls_test_ds = ClsProcessedDataset(PROCESSED_DIR / "classification" / "test", img_size, augment=False)
    cls_test_dl = DataLoader(cls_test_ds, batch_size=int(params["cls_resnet"]["batch_size"]), shuffle=False, num_workers=0)
    cls_main = load_model_weights(build_classifier(), CLS_MAIN_WEIGHTS, device=device)

    cls_main.eval()
    probs, labels = [], []
    with torch.inference_mode():
        for x, y in cls_test_dl:
            probs.append(torch.sigmoid(cls_main(x.to(device))).cpu().numpy().flatten())
            labels.append(y.numpy().flatten())
    cls_main_metrics = compute_cls_metrics(np.concatenate(labels), np.concatenate(probs))
    cls_main_metrics["cpu_latency_ms"] = measure_cpu_latency_ms(cls_main, img_size)

    summary = {
        "segmentation": {
            "test_samples": len(seg_test_ds),
            "baseline_seg_cnn": seg_base_metrics,
            "main_unet_resnet34": seg_main_metrics,
            "delta_main_minus_baseline": {
                "miou": round(seg_main_metrics["miou"] - seg_base_metrics["miou"], 4),
                "dice": round(seg_main_metrics["dice"] - seg_base_metrics["dice"], 4),
                "water_iou": round(seg_main_metrics["water_iou"] - seg_base_metrics["water_iou"], 4),
            },
            "change_detection_check": change_check,
        },
        "classification": {
            "test_samples": len(cls_test_ds),
            "baseline_logreg_color": cls_base_metrics,
            "main_resnet18": cls_main_metrics,
            "delta_main_minus_baseline": {
                "accuracy": round(cls_main_metrics["accuracy"] - cls_base_metrics["accuracy"], 4),
                "f1": round(cls_main_metrics["f1"] - cls_base_metrics["f1"], 4),
                "roc_auc": round(cls_main_metrics["roc_auc"] - cls_base_metrics["roc_auc"], 4),
            },
        },
    }

    out_path = METRICS_DIR / "eval_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    setup_mlflow("floodsight-evaluation")
    with mlflow.start_run(run_name="evaluate-test-comparison"):
        mlflow.log_metrics(
            {
                "seg_baseline_test_miou": seg_base_metrics["miou"],
                "seg_baseline_test_dice": seg_base_metrics["dice"],
                "seg_main_test_miou": seg_main_metrics["miou"],
                "seg_main_test_dice": seg_main_metrics["dice"],
                "seg_delta_miou": summary["segmentation"]["delta_main_minus_baseline"]["miou"],
                "cls_baseline_test_acc": cls_base_metrics["accuracy"],
                "cls_baseline_test_f1": cls_base_metrics["f1"],
                "cls_main_test_acc": cls_main_metrics["accuracy"],
                "cls_main_test_f1": cls_main_metrics["f1"],
                "cls_main_test_roc_auc": cls_main_metrics["roc_auc"],
                "cls_delta_f1": summary["classification"]["delta_main_minus_baseline"]["f1"],
            }
        )
        mlflow.log_artifact(str(out_path))

    print("[evaluate] Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

