"""Shared datasets, metrics, latency helpers, and PyTorch training loops."""
import json
import random
import time
from pathlib import Path

import cv2
import mlflow
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from floodsight.config import IMG_EXT
from floodsight.preprocess import preprocess_mask_np, preprocess_np
from floodsight.tracking import register_pytorch_model, setup_mlflow


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SegProcessedDataset(Dataset):
    """Segmentation dataset loading preprocessed images and binary masks from a split."""

    def __init__(self, split_dir: Path, img_size: int, augment: bool = False):
        self.img_size = img_size
        self.augment = augment
        masks = {
            p.stem: p
            for p in sorted((split_dir / "masks").iterdir())
            if p.is_file() and p.suffix.lower() in IMG_EXT
        }
        self.pairs = [
            (p, masks[p.stem])
            for p in sorted((split_dir / "images").iterdir())
            if p.is_file() and p.suffix.lower() in IMG_EXT and p.stem in masks
        ]
        if not self.pairs:
            raise RuntimeError(f"No segmentation pairs found in {split_dir}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.pairs[idx]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if bgr is None or mask_gray is None:
            raise RuntimeError(f"Failed to read pair: {img_path}, {mask_path}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = preprocess_np(rgb, self.img_size)
        mask = preprocess_mask_np(mask_gray, self.img_size)

        if self.augment:
            if random.random() < 0.5:
                x, mask = x[:, :, ::-1], mask[:, ::-1]
            if random.random() < 0.5:
                x, mask = x[:, ::-1, :], mask[::-1, :]

        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(mask))[None]


class ClsProcessedDataset(Dataset):
    """Classification dataset loading preprocessed images from 0_no_flood / 1_flood."""

    def __init__(self, split_dir: Path, img_size: int, augment: bool = False):
        self.img_size = img_size
        self.augment = augment
        self.samples: list[tuple[Path, int]] = []
        for label, folder in enumerate(("0_no_flood", "1_flood")):
            cls_dir = split_dir / folder
            if cls_dir.is_dir():
                for p in sorted(cls_dir.iterdir()):
                    if p.is_file() and p.suffix.lower() in IMG_EXT:
                        self.samples.append((p, label))
        if not self.samples:
            raise RuntimeError(f"No classification samples found in {split_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = preprocess_np(rgb, self.img_size)
        if self.augment:
            if random.random() < 0.5:
                x = x[:, :, ::-1]
            if random.random() < 0.5:
                x = x[:, ::-1, :]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor([float(label)], dtype=torch.float32)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def seg_confusion_counts(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> tuple[int, int, int, int]:
    pred = torch.sigmoid(logits) >= threshold
    y = targets > 0.5
    tp = int((pred & y).sum().item())
    fp = int((pred & ~y).sum().item())
    fn = int((~pred & y).sum().item())
    tn = int((~pred & ~y).sum().item())
    return tp, fp, fn, tn


def compute_seg_metrics(tp: int, fp: int, fn: int, tn: int, eps: float = 1e-7) -> dict[str, float]:
    iou_water = tp / (tp + fp + fn + eps)
    iou_bg = tn / (tn + fp + fn + eps)
    total = max(1, tp + fp + fn + tn)
    return {
        "miou": round(float((iou_water + iou_bg) / 2.0), 4),
        "water_iou": round(float(iou_water), 4),
        "dice": round(float(2 * tp / (2 * tp + fp + fn + eps)), 4),
        "pixel_accuracy": round(float((tp + tn) / total), 4),
        "precision": round(float(tp / (tp + fp + eps)), 4),
        "recall": round(float(tp / (tp + fn + eps)), 4),
    }


def compute_cls_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(auc, 4),
    }


def measure_cpu_latency_ms(model: torch.nn.Module, img_size: int, runs: int = 15) -> float:
    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    with torch.inference_mode():
        model_cpu(dummy)
        t0 = time.perf_counter()
        for _ in range(runs):
            model_cpu(dummy)
    return round((time.perf_counter() - t0) / runs * 1000.0, 2)


def evaluate_seg_loader(model: torch.nn.Module, dl: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    tp = fp = fn = tn = 0
    with torch.inference_mode():
        for x, y in dl:
            c = seg_confusion_counts(model(x.to(device)), y.to(device))
            tp += c[0]
            fp += c[1]
            fn += c[2]
            tn += c[3]
    return compute_seg_metrics(tp, fp, fn, tn)


def train_segmentation_model(
    model: torch.nn.Module,
    model_name: str,
    run_name: str,
    seg_dir: Path,
    out_weights: Path,
    out_metrics: Path,
    img_size: int,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    extra_params: dict | None = None,
    registered_name: str | None = None,
) -> dict:
    """Shared training loop for both baseline and main segmentation models."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    train_dl = DataLoader(SegProcessedDataset(seg_dir / "train", img_size, augment=True), batch_size=batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(SegProcessedDataset(seg_dir / "val", img_size, augment=False), batch_size=batch_size, shuffle=False, num_workers=0)

    bce = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    setup_mlflow("floodsight-segmentation")
    with mlflow.start_run(run_name=run_name):
        log_cfg = {
            "model_name": model_name,
            "img_size": img_size,
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "device": str(device),
            **(extra_params or {}),
        }
        mlflow.log_params(log_cfg)

        best_miou = -1.0
        best_scores: dict[str, float] = {}
        out_weights.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = bce(logits, y) + soft_dice_loss(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                running_loss += float(loss.item()) * x.size(0)

            train_loss = running_loss / len(train_dl.dataset)
            val_scores = evaluate_seg_loader(model, val_dl, device)
            mlflow.log_metrics(
                {
                    "train_loss": round(train_loss, 4),
                    "val_miou": val_scores["miou"],
                    "val_dice": val_scores["dice"],
                    "val_water_iou": val_scores["water_iou"],
                },
                step=epoch,
            )
            print(f"[{model_name}] epoch {epoch:02d}/{epochs} loss={train_loss:.4f} val_mIoU={val_scores['miou']:.4f} val_Dice={val_scores['dice']:.4f}")

            if val_scores["miou"] >= best_miou:
                best_miou = val_scores["miou"]
                best_scores = val_scores
                torch.save(model.state_dict(), out_weights)

        model.load_state_dict(torch.load(out_weights, map_location="cpu", weights_only=True))
        latency_ms = measure_cpu_latency_ms(model, img_size)

        result = {
            "model": model_name,
            "val_miou": best_scores["miou"],
            "val_dice": best_scores["dice"],
            "val_water_iou": best_scores["water_iou"],
            "val_pixel_accuracy": best_scores["pixel_accuracy"],
            "cpu_latency_ms": latency_ms,
        }
        mlflow.log_metrics(
            {
                "best_val_miou": result["val_miou"],
                "best_val_dice": result["val_dice"],
                "best_val_water_iou": result["val_water_iou"],
                "cpu_latency_ms": latency_ms,
            }
        )
        mlflow.log_artifact(str(out_weights))

        if registered_name:
            register_pytorch_model(
                model=model.cpu().eval(),
                registered_name=registered_name,
                stage="Staging",
            )
        else:
            mlflow.pytorch.log_model(
                pytorch_model=model.cpu().eval(),
                artifact_path="model",
                serialization_format="pickle",
            )

        out_metrics.parent.mkdir(parents=True, exist_ok=True)
        out_metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[{model_name}] Saved {out_weights} -> {result}")
        return result

