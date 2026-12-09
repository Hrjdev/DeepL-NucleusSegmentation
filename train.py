"""Training script: trains ONE model per run.

Scratch models  : simple_encoder_decoder, basic_unet
Pretrained      : ResNet50, MobileNetV2, DenseNet121
  Stage 1 (default)   : encoder frozen, only the decoder trains
  Stage 2 (--finetune): loads the Stage 1 checkpoint, unfreezes the top 30% of
                        the encoder (BatchNorm stays frozen), trains with lr=1e-4

Each run saves:
- <weights_dir>/<run_name>.keras            best checkpoint by val Dice
- experiments/curves/<run_name>.csv         per-epoch loss / Dice / IoU / lr
- experiments/curves/<run_name>.png         training curves
- one deduplicated row in experiments/experiment_log.csv (unless --no_log)

Example:
    python train.py --model basic_unet --owner Member2
    python train.py --model ResNet50 --data_dir /content/processed --owner Member3
    python train.py --model ResNet50 --finetune --data_dir /content/processed --owner Member3
"""

import argparse
from datetime import date
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.augmentations import VALID_AUG_MODES
from src.dataset import build_tf_dataset
from src.losses import LOSS_REGISTRY, get_loss
from src.metrics import dice_metric, iou_metric
from src.models_pretrained import build_pretrained_unet, unfreeze_top_encoder_blocks
from src.models_scratch import build_basic_unet, build_simple_encoder_decoder
from src.utils import get_project_root, load_config, set_global_seed

SCRATCH_MODELS = {
    "simple_encoder_decoder": build_simple_encoder_decoder,
    "basic_unet": build_basic_unet,
}
PRETRAINED_MODELS = ("ResNet50", "MobileNetV2", "DenseNet121")


def _format_path_for_log(path: Path, root: Path) -> str:
    """Return relative POSIX path when inside repo root, otherwise absolute POSIX path."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _upsert_experiment_log(log_path: Path, row: dict[str, object]) -> None:
    """Insert or update an experiment row keyed by exp_id in experiment_log.csv."""
    if log_path.exists():
        df = pd.read_csv(log_path)
        df = df[df["exp_id"] != row["exp_id"]]
        updated = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        updated = pd.DataFrame([row])
    updated.to_csv(log_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one segmentation model.")
    parser.add_argument("--model", required=True, choices=[*SCRATCH_MODELS, *PRETRAINED_MODELS])
    parser.add_argument("--finetune", action="store_true", help="Stage 2 (pretrained models only).")
    parser.add_argument("--epochs", type=int, default=None, help="Default: 60 scratch, 35 stage 1, 30 stage 2.")
    parser.add_argument("--loss", default="bce_dice", choices=tuple(LOSS_REGISTRY.keys()))
    parser.add_argument("--aug", default="geometric", choices=VALID_AUG_MODES)
    parser.add_argument("--lr", type=float, default=None, help="Default: 1e-3 (1e-4 for --finetune).")
    parser.add_argument("--data_dir", type=Path, default=None, help="Folder with images/ and masks/.")
    parser.add_argument("--weights_dir", type=Path, default=None, help="Directory for .keras checkpoints.")
    parser.add_argument("--curves_dir", type=Path, default=None, help="Directory for CSV/PNG training curves.")
    parser.add_argument("--stage1_ckpt", type=Path, default=None, help="Optional explicit Stage 1 .keras path.")
    parser.add_argument("--owner", default="")
    parser.add_argument("--limit", type=int, default=None, help="Use only N images (quick test).")
    parser.add_argument("--no_log", action="store_true", help="Skip writing to experiments/experiment_log.csv.")
    args = parser.parse_args()

    root = get_project_root()
    cfg = load_config(root)
    seed, batch_size, img_size = int(cfg["seed"]), int(cfg["batch_size"]), int(cfg["img_size"])
    set_global_seed(seed)

    weights_dir = args.weights_dir or (root / "weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    # 1) Model + matching normalization mode
    is_scratch = args.model in SCRATCH_MODELS
    stage_notes: list[str] = []

    if is_scratch:
        if args.finetune:
            parser.error("--finetune only works with ResNet50, MobileNetV2 or DenseNet121.")
        model = SCRATCH_MODELS[args.model](input_shape=(img_size, img_size, 3))
        norm_mode, stage = "scratch", "scratch"
        epochs = args.epochs or 60
        lr = args.lr if args.lr is not None else 1e-3
    elif not args.finetune:
        model = build_pretrained_unet(
            args.model,
            input_shape=(img_size, img_size, 3),
            encoder_trainable=False,
        )
        norm_mode, stage = args.model, "stage1_frozen"
        epochs = args.epochs or 35
        lr = args.lr if args.lr is not None else 1e-3
        stage_notes.append("encoder=frozen")
    else:
        stage1_ckpt = args.stage1_ckpt or (
            weights_dir / f"{args.model.lower()}_unet_stage1_frozen_{args.loss}_{args.aug}.keras"
        )
        if not stage1_ckpt.exists():
            parser.error(f"Stage 1 checkpoint not found: {stage1_ckpt}. Train Stage 1 first.")
        model = keras.models.load_model(stage1_ckpt, compile=False)
        info = unfreeze_top_encoder_blocks(model, args.model, unfreeze_ratio=0.30, keep_bn_frozen=True)
        print(
            f"Loaded {stage1_ckpt.name} | trainable={info['trainable_params']:,} | "
            f"unfrozen_layers={info['unfrozen_encoder_layers']} | frozen_bn={info['frozen_bn_in_top']}"
        )
        norm_mode, stage = args.model, "stage2_finetune"
        epochs = args.epochs or 30
        lr = args.lr if args.lr is not None else 1e-4
        stage_notes.append(
            f"unfrozen_layers={info['unfrozen_encoder_layers']};frozen_bn={info['frozen_bn_in_top']}"
        )

    trainable_params = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    stage_notes.append(f"trainable_params={trainable_params}")

    limit_suffix = f"_limit{args.limit}" if args.limit is not None else ""
    run_name = f"{model.name}_{stage}_{args.loss}_{args.aug}{limit_suffix}"
    print(f"Run: {run_name} | epochs={epochs} | lr={lr} | total_params={model.count_params():,} | trainable={trainable_params:,}")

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
    ckpt_path = weights_dir / f"{run_name}.keras"
    curves_dir = args.curves_dir or (root / "experiments" / "curves")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    curves_dir.mkdir(parents=True, exist_ok=True)
    csv_path = curves_dir / f"{run_name}.csv"

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=get_loss(args.loss),
        metrics=[dice_metric, iou_metric],
    )
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor="val_dice_metric", mode="max", save_best_only=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_dice_metric", mode="max", factor=0.5, patience=4, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.EarlyStopping(monitor="val_dice_metric", mode="max", patience=15),
        keras.callbacks.CSVLogger(csv_path),
    ]
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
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
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(curves_dir / f"{run_name}.png", dpi=150)
    plt.close(fig)

    # 5) Record in shared experiment log
    best_epoch_num = int(best["epoch"]) + 1
    notes_str = ";".join([f"best_epoch={best_epoch_num}", *stage_notes])
    if args.limit is not None:
        notes_str += f";limit={args.limit}"

    if not args.no_log:
        log_row = {
            "exp_id": run_name,
            "date": date.today().isoformat(),
            "owner": args.owner,
            "model_name": model.name,
            "backbone": "none" if is_scratch else args.model,
            "weights_source": "random" if is_scratch else "imagenet",
            "stage": stage,
            "loss": args.loss,
            "augmentation": args.aug,
            "img_size": img_size,
            "batch_size": batch_size,
            "lr": lr,
            "epochs_run": len(hist),
            "seed": seed,
            "val_dice": round(float(best["val_dice_metric"]), 4),
            "val_iou": round(float(best["val_iou_metric"]), 4),
            "ckpt_path": _format_path_for_log(ckpt_path, root),
            "notes": notes_str,
        }
        _upsert_experiment_log(root / "experiments" / "experiment_log.csv", log_row)

    print(
        f"\nBest epoch {best_epoch_num}/{len(hist)}: "
        f"val_dice={best['val_dice_metric']:.4f} val_iou={best['val_iou_metric']:.4f}\n"
        f"Saved: {ckpt_path}"
    )


if __name__ == "__main__":
    main()
