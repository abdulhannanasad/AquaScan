"""Stage 1: Ingest segmentation & classification datasets into data/raw/."""
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

import kagglehub

from floodsight.config import IMG_EXT, RAW_DIR, load_params


def ingest_segmentation(slug: str, out_dir: Path) -> dict:
    source_dir = Path(kagglehub.dataset_download(slug))
    img_out = out_dir / "images"
    mask_out = out_dir / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)

    img_src = next(d for d in source_dir.rglob("*") if d.is_dir() and d.name.lower() in ("images", "image"))
    mask_src = next(d for d in source_dir.rglob("*") if d.is_dir() and d.name.lower() in ("masks", "mask"))

    masks = {p.stem.replace("_mask", ""): p for p in mask_src.iterdir() if p.suffix.lower() in IMG_EXT}
    pairs = [(p, masks[p.stem]) for p in sorted(img_src.iterdir()) if p.suffix.lower() in IMG_EXT and p.stem in masks]

    for ip, mp in pairs:
        shutil.copy2(ip, img_out / f"{ip.stem}{ip.suffix.lower()}")
        shutil.copy2(mp, mask_out / f"{ip.stem}{mp.suffix.lower()}")

    return {"dataset": slug, "pairs_ingested": len(pairs)}


def ingest_classification(slug: str, out_dir: Path, max_per_class: int, seed: int) -> dict:
    source_dir = Path(kagglehub.dataset_download(slug))
    neg_out = out_dir / "0_no_flood"
    pos_out = out_dir / "1_flood"
    neg_out.mkdir(parents=True, exist_ok=True)
    pos_out.mkdir(parents=True, exist_ok=True)

    neg_files = [p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT and p.parent.name.lower() in ("no_damage", "0_no_flood", "non_flooded")]
    pos_files = [p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT and p.parent.name.lower() in ("damage", "1_flood", "flooded")]

    rng = random.Random(seed)
    rng.shuffle(neg_files)
    rng.shuffle(pos_files)

    neg_files = neg_files[:max_per_class]
    pos_files = pos_files[:max_per_class]

    for idx, p in enumerate(neg_files):
        shutil.copy2(p, neg_out / f"no_flood_{idx:05d}{p.suffix.lower()}")
    for idx, p in enumerate(pos_files):
        shutil.copy2(p, pos_out / f"flood_{idx:05d}{p.suffix.lower()}")

    return {"dataset": slug, "no_flood_count": len(neg_files), "flood_count": len(pos_files)}


def main() -> None:
    params = load_params()
    cfg = params["ingest"]
    seed = int(params["seed"])

    seg_info = ingest_segmentation(cfg["segmentation_dataset"], RAW_DIR / "segmentation")
    cls_info = ingest_classification(cfg["classification_dataset"], RAW_DIR / "classification", int(cfg["max_cls_per_class"]), seed)

    manifest = {
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "segmentation": seg_info,
        "classification": cls_info,
    }
    (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[ingest] Ingestion complete: {manifest}")


if __name__ == "__main__":
    main()
