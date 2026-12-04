"""Quality gate for retrained models: exit 1 if the new metrics fall below the thresholds.

Reads metrics/eval_summary.json (written by `pipeline/evaluate.py`). Defaults sit a little below
the Phase 1 results (classifier F1 0.954, U-Net mIoU 0.818) so ordinary run-to-run noise passes
but a broken retrain does not.
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=Path("metrics/eval_summary.json"))
    ap.add_argument("--min-cls-f1", type=float, default=0.90)
    ap.add_argument("--min-seg-miou", type=float, default=0.78)
    args = ap.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    try:
        cls_f1 = summary["classification"]["main_resnet18"]["f1"]
        seg_miou = summary["segmentation"]["main_unet_resnet34"]["miou"]
    except KeyError as exc:
        print(f"Unexpected summary layout, missing key {exc}. Keys: {list(summary)}", file=sys.stderr)
        return 2

    checks = [("classifier F1", cls_f1, args.min_cls_f1), ("U-Net mIoU", seg_miou, args.min_seg_miou)]
    failed = False
    for name, value, minimum in checks:
        ok = value >= minimum
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.4f} (minimum {minimum})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
