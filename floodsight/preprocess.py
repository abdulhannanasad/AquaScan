"""Shared deterministic preprocessing and feature extraction."""
import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_np(rgb: np.ndarray, size: int) -> np.ndarray:
    """Convert RGB uint8 (H, W, 3) image to ImageNet-normalized float32 (3, size, size)."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {None if rgb is None else rgb.shape}")
    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = x.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def preprocess_mask_np(mask_gray: np.ndarray, size: int) -> np.ndarray:
    """Resize grayscale mask to (size, size) float32 binary values in {0.0, 1.0}."""
    if mask_gray is None or mask_gray.ndim != 2:
        raise ValueError(f"Expected 2D grayscale mask, got shape {None if mask_gray is None else mask_gray.shape}")
    resized = cv2.resize(mask_gray, (size, size), interpolation=cv2.INTER_NEAREST)
    return (resized > 127).astype(np.float32)


def extract_color_features(rgb: np.ndarray, size: int = 128, bins: int = 16) -> np.ndarray:
    """Extract deterministic RGB/HSV histograms and water-index stats for the baseline classifier."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {None if rgb is None else rgb.shape}")
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)

    features: list[np.ndarray] = []
    # Normalized RGB and HSV channel histograms
    for img in (resized, hsv):
        for ch in range(3):
            hist = cv2.calcHist([img], [ch], None, [bins], [0, 256]).flatten()
            total = hist.sum()
            features.append((hist / total if total > 0 else hist).astype(np.float32))

    # Channel means/stds + simple water/vegetation color ratios
    rgb_f = resized.astype(np.float32) / 255.0
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    eps = 1e-5
    blue_red_ratio = (b - r) / (b + r + eps)
    green_red_ratio = (g - r) / (g + r + eps)

    stats = np.array(
        [
            r.mean(), g.mean(), b.mean(),
            r.std(), g.std(), b.std(),
            blue_red_ratio.mean(), blue_red_ratio.std(),
            green_red_ratio.mean(), green_red_ratio.std(),
        ],
        dtype=np.float32,
    )
    features.append(stats)
    return np.concatenate(features).astype(np.float32)
