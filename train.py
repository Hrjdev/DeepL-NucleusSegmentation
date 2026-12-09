"""Day 3 training script: trains ONE model per run.

Scratch models  : simple_encoder_decoder, basic_unet
Pretrained (Stage 1, frozen encoder): ResNet50, MobileNetV2, DenseNet121

Each run saves:
- weights/<run_name>.keras            best checkpoint by val Dice
- experiments/curves/<run_name>.csv   per-epoch loss / Dice / IoU
- experiments/curves/<run_name>.png   training curves
- one new row in experiments/experiment_log.csv

Example:
    python train.py --model basic_unet
    python train.py --model ResNet50 --data_dir /content/processed
"""

import argparse
import csv
from datetime import date
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.dataset import build_tf_dataset
from src.losses import get_loss
from src.metrics import dice_metric, iou_metric
from src.models_pretrained import build_pretrained_unet
from src.models_scratch import build_basic_unet, build_simple_encoder_decoder
from src.utils import get_project_root, load_config, set_global_seed

SCRATCH_MODELS = {
    "simple_encoder_decoder": build_simple_encoder_decoder,
    "basic_unet": build_basic_unet,
}
PRETRAINED_MODELS = ("ResNet50", "MobileNetV2", "DenseNet121")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one segmentation model (Day 3).")
    parser.add_argument("--model", required=True, choices=[*SCRATCH_MODELS, *PRETRAINED_MODELS])
    parser.add_argument("--epochs", type=int, default=None, help="Default: 60 scratch, 35 pretrained.")
    parser.add_argument("--loss", default="bce_dice")
    parser.add_argument("--aug", default="geometric")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_dir", type=Path, default=None, help="Folder with images/ and masks/.")
    parser.add_argument("--owner", default="")
    parser.add_argument("--limit", type=int, default=None, help="Use only N images (quick test).")
    args = parser.parse_args()

    root = get_project_root()
    cfg = load_config(root)
    seed, batch_size, img_size = cfg["seed"], cfg["batch_size"], cfg["img_size"]
    set_global_seed(seed)

    # 1) Model + the normalization mode that matches it
    is_scratch = args.model in SCRATCH_MODELS
    if is_scratch:
        model = SCRATCH_MODELS[args.model]()
        norm_mode, stage, epochs = "scratch", "scratch", args.epochs or 60
    else:
        model = build_pretrained_unet(args.model, encoder_trainable=False)
        norm_mode, stage, epochs = args.model, "stage1_frozen", args.epochs or 35

    run_name = f"{model.name}_{stage}_{args.loss}_{args.aug}"
    print(f"Run: {run_name} | epochs={epochs} | params={model.count_params():,}")

    # 2) Data
    common = dict(
        backbone_or_mode=norm_mode,
        batch_size=batch_size,
        img_size=img_size,
        seed=seed,
        processed_dir=args.data_dir,
        limit=args.limit,
    )
    train_ds = build_tf_dataset("train", aug_mode=args.aug, **common)
    val_ds = build_tf_dataset("val", **common)

    # 3) Train, keeping only the best checkpoint by validation Dice
    ckpt_path = root / "weights" / f"{run_name}.keras"
    curves_dir = root / "experiments" / "curves"
    ckpt_path.parent.mkdir(exist_ok=True)
    curves_dir.mkdir(exist_ok=True)
    csv_path = curves_dir / f"{run_name}.csv"

    model.compile(
        optimizer=keras.optimizers.Adam(args.lr),
        loss=get_loss(args.loss),
        metrics=[dice_metric, iou_metric],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                ckpt_path, monitor="val_dice_metric", mode="max", save_best_only=True
            ),
            keras.callbacks.EarlyStopping(monitor="val_dice_metric", mode="max", patience=15),
            keras.callbacks.CSVLogger(csv_path),
        ],
        verbose=2,
    )

    # 4) Training curves
    hist = pd.read_csv(csv_path)
    best = hist.loc[hist["val_dice_metric"].idxmax()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in ((axes[0], "loss", "Loss"), (axes[1], "dice_metric", "Dice")):
        ax.plot(hist["epoch"] + 1, hist[key], label="train")
        ax.plot(hist["epoch"] + 1, hist[f"val_{key}"], label="val")
        ax.set_title(f"{title} - {run_name}", fontsize=9)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(curves_dir / f"{run_name}.png", dpi=150)

    # 5) Append one row to the shared experiment log
    with open(root / "experiments" / "experiment_log.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            run_name, date.today().isoformat(), args.owner, model.name,
            "none" if is_scratch else args.model,
            "random" if is_scratch else "imagenet",
            stage, args.loss, args.aug, img_size, batch_size, args.lr, len(hist), seed,
            round(float(best["val_dice_metric"]), 4), round(float(best["val_iou_metric"]), 4),
            ckpt_path.relative_to(root).as_posix(),
            f"best_epoch={int(best['epoch']) + 1}" + (f" limit={args.limit}" if args.limit else ""),
        ])

    print(
        f"\nBest epoch {int(best['epoch']) + 1}/{len(hist)}: "
        f"val_dice={best['val_dice_metric']:.4f} val_iou={best['val_iou_metric']:.4f}\n"
        f"Saved: {ckpt_path}"
    )


if __name__ == "__main__":
    main()
