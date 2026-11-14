"""Stage 4b: Train main U-Net (ResNet-34) water segmentation & register in Staging."""
from floodsight.config import METRICS_DIR, PROCESSED_DIR, SEG_MAIN_WEIGHTS, load_params
from floodsight.models import build_unet
from pipeline._train_utils import train_segmentation_model


def main() -> None:
    params = load_params()
    cfg = params["seg_unet"]
    model = build_unet()
    train_segmentation_model(
        model=model,
        model_name="UNet-ResNet34",
        run_name="main-unet-resnet34",
        seg_dir=PROCESSED_DIR / "segmentation",
        out_weights=SEG_MAIN_WEIGHTS,
        out_metrics=METRICS_DIR / "train_seg_unet.json",
        img_size=int(params["img_size"]),
        seed=int(params["seed"]),
        epochs=int(cfg["epochs"]),
        batch_size=int(cfg["batch_size"]),
        lr=float(cfg["lr"]),
        registered_name="floodsight-unet-resnet34",
    )


if __name__ == "__main__":
    main()
