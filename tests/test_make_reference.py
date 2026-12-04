import json

import cv2
import numpy as np
import torch

from floodsight.models import build_classifier, build_unet
from pipeline import make_reference
from serving.drift import ALL_FEATURES, DriftMonitor


def _write_images(folder, n, seed):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        cv2.imwrite(str(folder / f"{i}.png"), rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))


def test_reference_stage_builds_a_usable_reference(tmp_dir, monkeypatch):
    processed, metrics = tmp_dir / "processed", tmp_dir / "metrics"
    for split, n in (("train", 30), ("val", 24), ("test", 6)):
        _write_images(processed / "segmentation" / split / "images", n, 1)
        _write_images(processed / "classification" / split / "0_no_flood", n // 2, 2)
        _write_images(processed / "classification" / split / "1_flood", n // 2, 3)
    seg_w, cls_w = tmp_dir / "unet.pt", tmp_dir / "cls.pt"
    torch.save(build_unet(pretrained=False).state_dict(), seg_w)
    torch.save(build_classifier(pretrained=False).state_dict(), cls_w)
    for name, value in (
        ("PROCESSED_DIR", processed),
        ("METRICS_DIR", metrics),
        ("SEG_MAIN_WEIGHTS", seg_w),
        ("CLS_MAIN_WEIGHTS", cls_w),
    ):
        monkeypatch.setattr(make_reference, name, value)

    make_reference.main()

    reference = json.loads((metrics / "reference_stats.json").read_text())
    assert set(reference["features"]) == set(ALL_FEATURES)
    counts = reference["sample_counts"]
    # data features: seg train+val (30+24) and cls train+val (30+24); the 6-image test splits are never read
    assert counts["brightness"] == 108
    assert counts["water_coverage"] == 48  # seg val (24) + cls val (24)
    assert counts["flood_probability"] == 24  # cls val only
    assert DriftMonitor(reference).has_reference
