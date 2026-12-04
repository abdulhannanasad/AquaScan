"""Stage 6: build drift-detection reference statistics from training data + trained models.

Output: metrics/reference_stats.json (committed to Git, baked into the API image).

Data features use every train/val image of both tasks (never test). Prediction
features use validation images only, so the reference is not inflated by the
models having seen those images during training.
"""

import json
from pathlib import Path

import cv2

from floodsight.change import coverage_percent
from floodsight.config import CLS_MAIN_WEIGHTS, IMG_EXT, METRICS_DIR, PROCESSED_DIR, SEG_MAIN_WEIGHTS, load_params
from floodsight.models import build_classifier, build_unet, load_model_weights
from serving.drift import ALL_FEATURES, DATA_FEATURES, build_reference, image_features
from serving.inference import classify_with, segment_with


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXT]


def _read_rgb(path: Path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    img_size = int(load_params()["img_size"])
    seg = load_model_weights(build_unet(pretrained=False), SEG_MAIN_WEIGHTS)
    cls = load_model_weights(build_classifier(pretrained=False), CLS_MAIN_WEIGHTS)

    seg_root, cls_root = PROCESSED_DIR / "segmentation", PROCESSED_DIR / "classification"
    data_folders = [seg_root / s / "images" for s in ("train", "val")] + [cls_root / s for s in ("train", "val")]
    val_folders = [seg_root / "val" / "images", cls_root / "val"]

    samples: dict[str, list[float]] = {name: [] for name in ALL_FEATURES}
    for folder in data_folders:
        for path in _images(folder):
            rgb = _read_rgb(path)
            if rgb is not None:
                feats = image_features(rgb)
                for name in DATA_FEATURES:
                    samples[name].append(feats[name])

    # The API runs the segmenter on every upload, so water coverage is measured on both tasks' val images.
    for folder in val_folders:
        for path in _images(folder):
            rgb = _read_rgb(path)
            if rgb is not None:
                samples["water_coverage"].append(coverage_percent(segment_with(seg, rgb, img_size)))
    for path in _images(cls_root / "val"):
        rgb = _read_rgb(path)
        if rgb is not None:
            samples["flood_probability"].append(classify_with(cls, rgb, img_size))

    reference = build_reference(samples)
    reference["img_size"] = img_size
    reference["sample_counts"] = {name: len(values) for name, values in samples.items()}

    out = METRICS_DIR / "reference_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    print(f"[reference] wrote {out}: {reference['sample_counts']}")


if __name__ == "__main__":
    main()
