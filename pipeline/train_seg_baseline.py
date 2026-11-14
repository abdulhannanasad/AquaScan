"""Stage 4a: Train MobileNetV2 U-Net baseline for water segmentation."""
from floodsight.config import METRICS_DIR, PROCESSED_DIR, SEG_BASELINE_WEIGHTS, load_params
from floodsight.models import build_seg_baseline
from pipeline._train_utils import train_segmentation_model


def main() -> None:
    params = load_params()
    cfg = params["seg_baseline"]
    model = build_seg_baseline()
    train_segmentation_model(
        model=model,
        model_name="MobileNetV2-UNet",
        run_name="baseline-seg-mobilenet",
        seg_dir=PROCESSED_DIR / "segmentation",
        out_weights=SEG_BASELINE_WEIGHTS,
        out_metrics=METRICS_DIR / "train_seg_baseline.json",
        img_size=int(params["img_size"]),
        seed=int(params["seed"]),
        epochs=int(cfg["epochs"]),
        batch_size=int(cfg["batch_size"]),
        lr=float(cfg["lr"]),
    )


if __name__ == "__main__":
    main()
