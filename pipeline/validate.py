"""Stage 2: Validate raw dataset schema, nulls/corruption, and pixel ranges."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from floodsight.config import IMG_EXT, METRICS_DIR, RAW_DIR, load_params


def validate_image_file(path: Path, min_dim: int) -> bool:
    if path.stat().st_size == 0:
        return False
    arr = cv2.imread(str(path))
    if arr is None or arr.size == 0 or not np.isfinite(arr).all():
        return False
    if arr.shape[0] < min_dim or arr.shape[1] < min_dim:
        return False
    if arr.min() < 0 or arr.max() > 255:
        return False
    return True


def main() -> None:
    params = load_params()
    min_dim = int(params["validate"]["min_image_dim"])

    seg_imgs = sorted((RAW_DIR / "segmentation" / "images").glob("*"))
    seg_masks = sorted((RAW_DIR / "segmentation" / "masks").glob("*"))
    cls_neg = sorted((RAW_DIR / "classification" / "0_no_flood").glob("*"))
    cls_pos = sorted((RAW_DIR / "classification" / "1_flood").glob("*"))

    # Schema checks: files must exist and match
    if not seg_imgs or not seg_masks or len(seg_imgs) != len(seg_masks):
        raise ValueError(f"Segmentation pair count mismatch: {len(seg_imgs)} images vs {len(seg_masks)} masks.")
    if not cls_neg or not cls_pos:
        raise ValueError(f"Classification classes missing: {len(cls_neg)} no-flood vs {len(cls_pos)} flood images.")

    # Nulls / corruption and range checks
    for p in seg_imgs + seg_masks + cls_neg + cls_pos:
        if p.suffix.lower() in IMG_EXT:
            if not validate_image_file(p, min_dim=min_dim):
                raise ValueError(f"Corrupt or invalid range image found: {p}")

    report = {
        "status": "passed",
        "segmentation_pairs": len(seg_imgs),
        "classification_no_flood": len(cls_neg),
        "classification_flood": len(cls_pos),
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[validate] All checks passed: {report}")


if __name__ == "__main__":
    main()
