"""Change detection on binary water masks (pure NumPy, no torch needed)."""
import numpy as np


def flood_change(pre_mask: np.ndarray, post_mask: np.ndarray):
    """Return (flood, permanent) uint8 masks.

    flood     = max(0, post - pre): water that appeared after the event
    permanent = water present both before and after (rivers, lakes, ...)
    """
    if pre_mask.shape != post_mask.shape:
        raise ValueError(f"Mask shapes differ: {pre_mask.shape} vs {post_mask.shape}")
    pre = pre_mask > 0
    post = post_mask > 0
    flood = (post & ~pre).astype(np.uint8)
    permanent = (post & pre).astype(np.uint8)
    return flood, permanent


def coverage_percent(mask: np.ndarray) -> float:
    """Share of pixels set in a binary mask, in percent."""
    return float(100.0 * (mask > 0).mean())
