"""Stage 3: Resize and create deterministic train/val/test splits."""
import json
import random
from pathlib import Path

import cv2
import numpy as np

from floodsight.config import IMG_EXT, PROCESSED_DIR, RAW_DIR, load_params


def split_items(items: list, train_r: float, val_r: float):
    n = len(items)
    n_val = max(1, int(round(n * val_r)))
    n_test = max(1, int(round(n * (1.0 - train_r - val_r))))
    n_train = n - n_val - n_test
    return {"train": items[:n_train], "val": items[n_train:n_train + n_val], "test": items[n_train + n_val:]}


def prepare_segmentation(raw_dir: Path, out_dir: Path, size: int, train_r: float, val_r: float, seed: int):
    imgs = sorted((raw_dir / "images").glob("*"))
    masks = {p.stem: p for p in (raw_dir / "masks").glob("*")}
    pairs = [(p, masks[p.stem]) for p in imgs if p.stem in masks]

    random.Random(seed).shuffle(pairs)
    splits = split_items(pairs, train_r, val_r)

    for split_name, item_list in splits.items():
        (out_dir / split_name / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split_name / "masks").mkdir(parents=True, exist_ok=True)
        for ip, mp in item_list:
            img = cv2.resize(cv2.imread(str(ip)), (size, size))
            mask = cv2.resize(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE), (size, size), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out_dir / split_name / "images" / f"{ip.stem}.png"), img)
            cv2.imwrite(str(out_dir / split_name / "masks" / f"{ip.stem}.png"), ((mask > 127).astype(np.uint8)) * 255)


def prepare_classification(raw_dir: Path, out_dir: Path, size: int, train_r: float, val_r: float, seed: int):
    for cls_name in ("0_no_flood", "1_flood"):
        files = sorted((raw_dir / cls_name).glob("*"))
        random.Random(seed).shuffle(files)
        splits = split_items(files, train_r, val_r)
        for split_name, item_list in splits.items():
            (out_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)
            for p in item_list:
                img = cv2.resize(cv2.imread(str(p)), (size, size))
                cv2.imwrite(str(out_dir / split_name / cls_name / f"{p.stem}.png"), img)


def main() -> None:
    params = load_params()
    size = int(params["img_size"])
    seed = int(params["seed"])
    p = params["prepare"]
    tr, va = float(p["train_split"]), float(p["val_split"])

    prepare_segmentation(RAW_DIR / "segmentation", PROCESSED_DIR / "segmentation", size, tr, va, seed)
    prepare_classification(RAW_DIR / "classification", PROCESSED_DIR / "classification", size, tr, va, seed)

    report = {"status": "prepared", "img_size": size, "seed": seed}
    (PROCESSED_DIR / "splits.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[prepare] Data preparation complete: {report}")


if __name__ == "__main__":
    main()