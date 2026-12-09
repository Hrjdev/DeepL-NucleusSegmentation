"""Visualization utilities for training curve comparisons and qualitative error analysis.

Produces:
- Multi-run validation loss / Dice curve comparison figures
- Best-K and Worst-K qualitative error grids:
  Input RGB | Ground Truth | Prediction | Error Map (Green=TP, Red=FP, Blue=FN)
- Contrast-subgroup grouped bar charts from evaluate.py JSON summaries
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evaluate import compute_binary_dice_iou, load_eval_tensors
from src.dataset import VALID_NORM_MODES, denormalize_for_display, load_train_stats
from src.utils import get_project_root, load_config


def make_error_map(gt_bin: np.ndarray, pred_bin: np.ndarray) -> np.ndarray:
    """Create RGB error visualization: TP=Green, FP=Red, FN=Blue, TN=Dark Gray."""
    gt = gt_bin > 0.5
    pred = pred_bin > 0.5

    h, w = gt.shape
    canvas = np.full((h, w, 3), 22, dtype=np.uint8)
    canvas[gt & pred] = [46, 204, 113]    # True Positive (Green)
    canvas[(~gt) & pred] = [231, 76, 60]  # False Positive (Red)
    canvas[gt & (~pred)] = [52, 152, 219] # False Negative (Blue)
    return canvas


def plot_curves_comparison(
    run_names: Sequence[str],
    out_path: Path,
    curves_dir: Path | None = None,
    labels: Sequence[str] | None = None,
    title_prefix: str = "Validation Comparison",
) -> Path:
    """Plot validation loss and Dice curves across multiple experiment runs."""
    root = get_project_root()
    c_dir = curves_dir or (root / "experiments" / "curves")
    display_labels = labels if labels is not None else run_names

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for run_name, disp in zip(run_names, display_labels):
        csv_path = c_dir / f"{run_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Curve CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)
        epochs = df["epoch"] + 1
        axes[0].plot(epochs, df["val_loss"], linewidth=2, label=disp)
        axes[1].plot(epochs, df["val_dice_metric"], linewidth=2, label=disp)

    axes[0].set_title(f"{title_prefix}: Validation Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].set_title(f"{title_prefix}: Validation Dice", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_prediction_grid(
    rows_data: list[dict],
    out_path: Path,
    suptitle: str,
) -> None:
    """Render a Kx4 qualitative comparison grid and save to disk."""
    k = len(rows_data)
    fig, axes = plt.subplots(k, 4, figsize=(13, 3.1 * k))
    if k == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Input RGB",
        "Ground Truth Mask",
        "Predicted Mask",
        "Error Map (TP/FP/FN)",
    ]
    for r, item in enumerate(rows_data):
        axes[r, 0].imshow(item["rgb"])
        axes[r, 0].set_ylabel(
            f"{item['stratify_label']}\n{item['image_id'][:8]}..\n"
            f"Dice={item['dice']:.3f} | IoU={item['iou']:.3f}",
            fontsize=8,
            fontweight="bold",
        )
        axes[r, 1].imshow(item["gt"], cmap="gray", vmin=0.0, vmax=1.0)
        axes[r, 2].imshow(item["pred"], cmap="gray", vmin=0.0, vmax=1.0)
        axes[r, 3].imshow(item["err_map"])

        for c in range(4):
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=10, fontweight="bold")
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    legend_patches = [
        mpatches.Patch(color=(46 / 255, 204 / 255, 113 / 255), label="TP (Correct Nucleus)"),
        mpatches.Patch(color=(231 / 255, 76 / 255, 60 / 255), label="FP (False Alarm)"),
        mpatches.Patch(color=(52 / 255, 152 / 255, 219 / 255), label="FN (Missed Nucleus)"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=3, frameon=True, fontsize=9)
    fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.99])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_error_analysis(
    ckpt_path: Path,
    norm_mode: str,
    split: str = "val",
    confirm_test: bool = False,
    threshold: float = 0.5,
    top_k: int = 5,
    out_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Generate Best-K and Worst-K qualitative error analysis grids for a checkpoint."""
    if split == "test" and not confirm_test:
        raise PermissionError(
            "Refusing to run error analysis on held-out 'test' split without --confirm_test."
        )

    root = get_project_root()
    cfg = load_config(root)
    img_size = int(cfg["img_size"])
    save_dir = out_dir or (root / "report" / "figures")
    train_stats = load_train_stats()

    model = keras.models.load_model(ckpt_path, compile=False)
    df, x_eval, y_eval = load_eval_tensors(
        split=split,
        norm_mode=norm_mode,
        img_size=img_size,
        processed_dir=processed_dir,
    )
    preds_prob = model.predict(x_eval, batch_size=16, verbose=0)[..., 0]
    preds_bin = (preds_prob >= threshold).astype(np.float32)

    scored: list[dict] = []
    for i in range(len(df)):
        d, iou = compute_binary_dice_iou(y_eval[i], preds_bin[i])
        scored.append(
            {
                "idx": i,
                "image_id": str(df.iloc[i]["image_id"]),
                "stratify_label": str(df.iloc[i]["stratify_label"]),
                "dice": d,
                "iou": iou,
            }
        )

    scored.sort(key=lambda item: item["dice"])
    worst_items = scored[:top_k]
    best_items = list(reversed(scored[-top_k:]))

    def _hydrate(items: list[dict]) -> list[dict]:
        hydrated = []
        for it in items:
            idx = it["idx"]
            rgb = denormalize_for_display(x_eval[idx], mode=norm_mode, train_stats=train_stats)
            gt = y_eval[idx]
            pred = preds_bin[idx]
            hydrated.append(
                {
                    **it,
                    "rgb": rgb,
                    "gt": gt,
                    "pred": pred,
                    "err_map": make_error_map(gt, pred),
                }
            )
        return hydrated

    stem = ckpt_path.stem
    best_path = save_dir / f"error_analysis_{stem}_{split}_best{top_k}.png"
    worst_path = save_dir / f"error_analysis_{stem}_{split}_worst{top_k}.png"

    _save_prediction_grid(
        _hydrate(best_items),
        best_path,
        suptitle=f"Representative Successes (Top {top_k} by Dice) — {model.name} [{split}]",
    )
    _save_prediction_grid(
        _hydrate(worst_items),
        worst_path,
        suptitle=f"Representative Failures (Bottom {top_k} by Dice) — {model.name} [{split}]",
    )
    return best_path, worst_path


def plot_contrast_subgroup_bars(
    eval_jsons: Sequence[Path],
    out_path: Path,
    labels: Sequence[str] | None = None,
    metric: str = "mean_dice",
) -> Path:
    """Plot a grouped bar chart comparing models across all contrast subgroups."""
    subgroups = ["dark_low", "dark_mid", "dark_high", "he_low", "he_high", "bright_gray"]
    data_rows: list[tuple[str, list[float]]] = []

    for idx, json_path in enumerate(eval_jsons):
        with open(json_path, "r", encoding="utf-8") as f:
            res = json.load(f)
        lbl = labels[idx] if labels is not None else res.get("model_name", json_path.stem)
        vals = [float(res["by_contrast_subgroup"].get(sg, {}).get(metric, 0.0)) for sg in subgroups]
        data_rows.append((lbl, vals))

    x = np.arange(len(subgroups))
    width = 0.8 / max(1, len(data_rows))

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (lbl, vals) in enumerate(data_rows):
        offset = (i - (len(data_rows) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=lbl, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(subgroups, fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Mean Dice Score" if metric == "mean_dice" else "Mean IoU Score")
    ax.set_title("Model Performance Across Microscopy Contrast & Modality Subgroups", fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate qualitative error analysis figures.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to .keras checkpoint.")
    parser.add_argument("--norm_mode", type=str, required=True, choices=VALID_NORM_MODES)
    parser.add_argument("--split", type=str, default="val", choices=("val", "test"))
    parser.add_argument("--confirm_test", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--data_dir", type=Path, default=None)
    args = parser.parse_args()

    best_p, worst_p = plot_error_analysis(
        ckpt_path=args.ckpt,
        norm_mode=args.norm_mode,
        split=args.split,
        confirm_test=args.confirm_test,
        threshold=args.threshold,
        top_k=args.top_k,
        out_dir=args.out_dir,
        processed_dir=args.data_dir,
    )
    print(f"Saved best-{args.top_k} grid  : {best_p}")
    print(f"Saved worst-{args.top_k} grid : {worst_p}")


if __name__ == "__main__":
    main()
