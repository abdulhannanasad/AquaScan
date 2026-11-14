"""Model definitions for FloodSight using standard libraries."""
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from torchvision import models


def build_seg_baseline(pretrained: bool = True) -> nn.Module:
    """Lightweight baseline segmentation model (MobileNetV2 U-Net)."""
    return smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=1,
    )


def build_unet(pretrained: bool = True) -> nn.Module:
    """Main U-Net segmentation model with ResNet-34 backbone."""
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=1,
    )


def build_cls_baseline(max_iter: int = 500, seed: int = 42) -> LogisticRegression:
    """Baseline flood classifier (Logistic Regression)."""
    return LogisticRegression(max_iter=max_iter, random_state=seed)


def build_classifier(pretrained: bool = True) -> nn.Module:
    """Main single-image flood classifier (ResNet-18)."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def load_model_weights(model: nn.Module, weights_path: Path, device: str = "cpu") -> nn.Module:
    """Load weights into a PyTorch model and set to eval mode."""
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    return model.eval().to(device)
