"""One-batch (8-image) overfit sanity check for from-scratch baselines.

Trains both Simple Convolutional Encoder-Decoder and Basic U-Net on a fixed
8-image training mini-batch without augmentation for 50 epochs to verify:
- Forward/backward pass stability and decreasing loss
- Label alignment and Dice/IoU learning behavior
- Impact of skip connections on boundary reconstruction
"""

import argparse
import sys
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.augmentations import get_val_transforms
from src.dataset import denormalize_for_display, load_split_dataframe, load_train_stats, normalize_image
from src.losses import get_loss
from src.metrics import dice_metric, iou_metric
from src.models_scratch import build_basic_unet, build_simple_encoder_decoder
from src.utils import get_project_root, load_config, set_global_seed


def load_fixed_minibatch(
    batch_size: int = 8,
    img_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Select a diverse fixed mini-batch strictly from the training split."""
    root = get_project_root()
    cfg = load_config(root)
    proc_dir = root / cfg["paths"]["processed_dir"]
    train_stats = load_train_stats()
    train_df = load_split_dataframe("train")

    # Pick diverse modalities from train split
    desired_labels = [
        "dark_high", "dark_high",
        "dark_mid", "dark_low",
        "he_high", "he_high",
        "he_low", "bright_gray",
    ]
    chosen_rows = []
    used_ids: set[str] = set()
    for lbl in desired_labels:
        subset = train_df[train_df["stratify_label"] == lbl]
        for _, row in subset.iterrows():
            if row["image_id"] not in used_ids:
                chosen_rows.append(row)
                used_ids.add(row["image_id"])
                break
        if len(chosen_rows) == batch_size:
            break

    transform = get_val_transforms(img_size=img_size)
    x_list, y_list, ids, labels = [], [], [], []
    for row in chosen_rows:
        img_id = row["image_id"]
        rgb = np.asarray(Image.open(proc_dir / "images" / f"{img_id}.png").convert("RGB"))
        mask = np.asarray(Image.open(proc_dir / "masks" / f"{img_id}.png").convert("L"))
        out = transform(image=rgb, mask=mask)
        x_norm = normalize_image(out["image"], mode="scratch", train_stats=train_stats)
        y_bin = (out["mask"] > 127).astype(np.float32)[..., np.newaxis]
        x_list.append(x_norm)
        y_list.append(y_bin)
        ids.append(img_id)
        labels.append(str(row["stratify_label"]))

    return np.stack(x_list), np.stack(y_list), ids, labels


def run_sanity_check(epochs: int = 50, lr: float = 1e-3) -> None:
    """Run 8-image overfit test for both scratch architectures and plot results."""
    root = get_project_root()
    cfg = load_config(root)
    seed = int(cfg["seed"])
    img_size = int(cfg["img_size"])
    set_global_seed(seed)

    x_batch, y_batch, ids, labels = load_fixed_minibatch(batch_size=8, img_size=img_size)
    train_stats = load_train_stats()

    builders = {
        "Simple Enc-Dec": build_simple_encoder_decoder,
        "Basic U-Net": build_basic_unet,
    }
    histories: dict[str, dict[str, list[float]]] = {}
    preds: dict[str, np.ndarray] = {}

    print("=== Running 1-Batch (8 Images) Overfit Sanity Check ===")
    for label, builder in builders.items():
        set_global_seed(seed)
        model = builder(input_shape=(img_size, img_size, 3))
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=get_loss("bce_dice"),
            metrics=[dice_metric, iou_metric],
        )
        hist = model.fit(x_batch, y_batch, batch_size=8, epochs=epochs, verbose=0)
        histories[label] = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        eval_metrics = model.evaluate(x_batch, y_batch, batch_size=8, verbose=0, return_dict=True)
        preds[label] = model.predict(x_batch, batch_size=8, verbose=0)

        init_loss = histories[label]["loss"][0]
        final_loss = histories[label]["loss"][-1]
        init_dice = histories[label]["dice_metric"][0]
        final_dice = histories[label]["dice_metric"][-1]
        eval_dice = float(eval_metrics["dice_metric"])
        eval_iou = float(eval_metrics["iou_metric"])

        print(
            f"  {label:<16} | train_loss: {init_loss:.4f} -> {final_loss:.4f} | "
            f"train_dice: {init_dice:.4f} -> {final_dice:.4f} | "
            f"eval(inf)_dice: {eval_dice:.4f} | eval(inf)_iou: {eval_iou:.4f}"
        )
        assert final_loss < init_loss, f"{label} loss did not decrease!"
        assert final_dice > init_dice, f"{label} train dice did not improve!"
        assert eval_dice > 0.70, f"{label} inference-mode sanity Dice too low: {eval_dice:.4f}"

        if label == "Basic U-Net":
            ckpt_path = root / "weights" / "sanity_basic_unet.keras"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(ckpt_path)
            print(f"  Saved temporary Day-2 sanity checkpoint: {ckpt_path}")

    # Plot curves + 3 visual comparisons (dark_high, he_high, bright_gray)
    sample_indices = [0, 4, 7]
    fig = plt.figure(figsize=(13, 12))
    gs = fig.add_gridspec(4, 4, height_ratios=[1.1, 1.0, 1.0, 1.0])

    ax_loss = fig.add_subplot(gs[0, :2])
    ax_dice = fig.add_subplot(gs[0, 2:])
    ep_range = range(1, epochs + 1)

    for label, color in (("Simple Enc-Dec", "#d95f02"), ("Basic U-Net", "#1b9e77")):
        ax_loss.plot(ep_range, histories[label]["loss"], label=label, color=color, linewidth=2)
        ax_dice.plot(ep_range, histories[label]["dice_metric"], label=label, color=color, linewidth=2)

    ax_loss.set_title("1-Batch Overfit Sanity Check: Loss", fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("BCE + Dice Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.25)

    ax_dice.set_title("1-Batch Overfit Sanity Check: Dice Score", fontweight="bold")
    ax_dice.set_xlabel("Epoch")
    ax_dice.set_ylabel("Dice Score")
    ax_dice.set_ylim(0.0, 1.05)
    ax_dice.legend()
    ax_dice.grid(alpha=0.25)

    col_headers = ["Input RGB", "Ground Truth Mask", "Simple Enc-Dec Pred", "Basic U-Net Pred"]
    for row_idx, s_idx in enumerate(sample_indices, start=1):
        disp_rgb = denormalize_for_display(x_batch[s_idx], mode="scratch", train_stats=train_stats)
        gt = y_batch[s_idx, ..., 0]
        p_sed = (preds["Simple Enc-Dec"][s_idx, ..., 0] >= 0.5).astype(np.float32)
        p_unet = (preds["Basic U-Net"][s_idx, ..., 0] >= 0.5).astype(np.float32)

        panels = [disp_rgb, gt, p_sed, p_unet]
        for c_idx, panel in enumerate(panels):
            ax = fig.add_subplot(gs[row_idx, c_idx])
            if c_idx == 0:
                ax.imshow(panel)
                ax.set_ylabel(f"{labels[s_idx]}\n({ids[s_idx][:8]}..)", fontsize=8, fontweight="bold")
            else:
                ax.imshow(panel, cmap="gray", vmin=0.0, vmax=1.0)
            if row_idx == 1:
                ax.set_title(col_headers[c_idx], fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    out_fig = root / "report" / "figures" / "fig4_day2_sanity_check.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sanity check figure: {out_fig}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1-batch overfit sanity check for scratch models.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    run_sanity_check(epochs=args.epochs, lr=args.lr)
