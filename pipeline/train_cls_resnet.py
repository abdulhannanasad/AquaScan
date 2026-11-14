"""Stage 4d: Train main ResNet-18 flood classifier & register in Staging."""
import json

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from floodsight.config import CLS_MAIN_WEIGHTS, METRICS_DIR, PROCESSED_DIR, load_params
from floodsight.models import build_classifier
from floodsight.tracking import register_pytorch_model, setup_mlflow
from pipeline._train_utils import (
    ClsProcessedDataset,
    compute_cls_metrics,
    measure_cpu_latency_ms,
    set_seed,
)


def evaluate_cls_loader(model: torch.nn.Module, dl: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    probs, labels = [], []
    with torch.inference_mode():
        for x, y in dl:
            p = torch.sigmoid(model(x.to(device))).cpu().numpy().flatten()
            probs.append(p)
            labels.append(y.numpy().flatten())
    return compute_cls_metrics(np.concatenate(labels), np.concatenate(probs))


def main() -> None:
    params = load_params()
    seed = int(params["seed"])
    img_size = int(params["img_size"])
    cfg = params["cls_resnet"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cls_dir = PROCESSED_DIR / "classification"
    train_dl = DataLoader(ClsProcessedDataset(cls_dir / "train", img_size, augment=True), batch_size=int(cfg["batch_size"]), shuffle=True, num_workers=0)
    val_dl = DataLoader(ClsProcessedDataset(cls_dir / "val", img_size, augment=False), batch_size=int(cfg["batch_size"]), shuffle=False, num_workers=0)

    model = build_classifier(pretrained=True).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))

    setup_mlflow("floodsight-classification")
    with mlflow.start_run(run_name="main-resnet18"):
        mlflow.log_params(
            {
                "model_name": "ResNet-18",
                "role": "main",
                "backbone": "resnet18",
                "pretrained": True,
                "img_size": img_size,
                "seed": seed,
                "device": str(device),
                **cfg,
            }
        )

        best_f1 = -1.0
        best_metrics: dict[str, float] = {}
        CLS_MAIN_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        epochs = int(cfg["epochs"])

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                loss = loss_fn(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                running_loss += float(loss.item()) * x.size(0)

            train_loss = running_loss / len(train_dl.dataset)
            m = evaluate_cls_loader(model, val_dl, device)
            mlflow.log_metrics(
                {
                    "train_loss": round(train_loss, 4),
                    "val_accuracy": m["accuracy"],
                    "val_f1": m["f1"],
                    "val_roc_auc": m["roc_auc"],
                },
                step=epoch,
            )
            print(f"[ResNet-18] epoch {epoch:02d}/{epochs} loss={train_loss:.4f} acc={m['accuracy']:.4f} F1={m['f1']:.4f}")

            if m["f1"] >= best_f1:
                best_f1 = m["f1"]
                best_metrics = m
                torch.save(model.state_dict(), CLS_MAIN_WEIGHTS)

        model.load_state_dict(torch.load(CLS_MAIN_WEIGHTS, map_location="cpu", weights_only=True))
        latency_ms = measure_cpu_latency_ms(model, img_size)

        result = {
            "model": "ResNet-18",
            "val_accuracy": best_metrics["accuracy"],
            "val_precision": best_metrics["precision"],
            "val_recall": best_metrics["recall"],
            "val_f1": best_metrics["f1"],
            "val_roc_auc": best_metrics["roc_auc"],
            "cpu_latency_ms": latency_ms,
        }
        mlflow.log_metrics(
            {
                "best_val_accuracy": result["val_accuracy"],
                "best_val_f1": result["val_f1"],
                "best_val_roc_auc": result["val_roc_auc"],
                "cpu_latency_ms": latency_ms,
            }
        )
        mlflow.log_artifact(str(CLS_MAIN_WEIGHTS))

        register_pytorch_model(
            model=model.cpu().eval(),
            registered_name="floodsight-resnet18-classifier",
            stage="Staging",
        )

        out_metrics = METRICS_DIR / "train_cls_resnet.json"
        out_metrics.parent.mkdir(parents=True, exist_ok=True)
        out_metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[ResNet-18] Saved {CLS_MAIN_WEIGHTS} -> {result}")


if __name__ == "__main__":
    main()

