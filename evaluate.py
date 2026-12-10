"""Model evaluation, contrast-subgroup breakdown, size, and latency benchmark.

Evaluates a saved .keras segmentation checkpoint on 'val' (default) or 'test'
(requires --confirm_test to prevent accidental test-set leakage before Day 6).

Reports:
- Per-image mean +/- std Dice and IoU (plus global micro Dice/IoU)
- Breakdown by modality ('dark_gray', 'bright_color', 'bright_gray')
- Breakdown by contrast subgroup ('dark_low', 'dark_mid', 'dark_high', 'he_low', 'he_high', 'bright_gray')
- Total parameters, checkpoint disk size (MB), and batch_size=1 inference time (ms/image)
"""

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from src.augmentations import get_val_transforms
from src.dataset import VALID_NORM_MODES, load_split_dataframe, load_train_stats, normalize_image
from src.losses import LOSS_REGISTRY  # noqa: F401 - register custom losses for keras.models.load_model
from src.metrics import dice_metric, iou_metric  # noqa: F401 - register custom metrics
from src.utils import get_project_root, load_config

EPSILON = 1e-7


def compute_binary_dice_iou(y_true: np.ndarray, y_pred_bin: np.ndarray) -> tuple[float, float]:
    """Compute binary Dice and IoU for a single 2D ground-truth and prediction mask."""
    yt = (y_true > 0.5).astype(np.float64)
    yp = (y_pred_bin > 0.5).astype(np.float64)
    inter = float(np.sum(yt * yp))
    sum_yt = float(np.sum(yt))
    sum_yp = float(np.sum(yp))
    union = sum_yt + sum_yp - inter
    dice = (2.0 * inter + EPSILON) / (sum_yt + sum_yp + EPSILON)
    iou = (inter + EPSILON) / (union + EPSILON)
    return dice, iou


def detect_hardware_label() -> str:
    """Return a concise description of the active compute device."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            details = tf.config.experimental.get_device_details(gpus[0])
            name = details.get("device_name", gpus[0].name)
            return f"GPU: {name}"
        except Exception:
            return f"GPU: {gpus[0].name}"
    return f"CPU: {platform.processor() or platform.machine()}"


def load_eval_tensors(
    split: str,
    norm_mode: str,
    img_size: int = 256,
    processed_dir: Path | None = None,
    splits_csv: Path | None = None,
    train_stats_path: Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load preprocessed (N, H, W, 3) images and (N, H, W) binary masks for evaluation."""
    root = get_project_root()
    cfg = load_config(root)
    proc_dir = processed_dir or (root / cfg["paths"]["processed_dir"])
    train_stats = load_train_stats(train_stats_path)

    df = load_split_dataframe(split, splits_csv)
    transform = get_val_transforms(img_size=img_size)
    img_dir = proc_dir / "images"
    mask_dir = proc_dir / "masks"

    x_list, y_list = [], []
    for img_id in df["image_id"]:
        with Image.open(img_dir / f"{img_id}.png") as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_dir / f"{img_id}.png") as mm:
            mask = np.asarray(mm.convert("L"), dtype=np.uint8)
        out = transform(image=rgb, mask=mask)
        x_list.append(normalize_image(out["image"], mode=norm_mode, train_stats=train_stats))
        y_list.append((out["mask"] > 127).astype(np.float32))

    return df, np.stack(x_list), np.stack(y_list)


def benchmark_inference_ms(
    model: keras.Model,
    x_eval: np.ndarray,
    warmup_runs: int = 10,
) -> float:
    """Measure average batch_size=1 inference latency in milliseconds per image."""
    n = len(x_eval)
    if n == 0:
        return 0.0

    # Warm-up graph tracing & device caches
    for i in range(warmup_runs):
        sample = tf.convert_to_tensor(x_eval[i % n : (i % n) + 1], dtype=tf.float32)
        _ = model(sample, training=False)

    latencies_ms: list[float] = []
    for i in range(n):
        sample = tf.convert_to_tensor(x_eval[i : i + 1], dtype=tf.float32)
        t0 = time.perf_counter()
        out = model(sample, training=False)
        _ = out.numpy()  # Ensure device synchronization before stopping timer
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    return float(np.mean(latencies_ms))


def evaluate_checkpoint(
    ckpt_path: Path,
    norm_mode: str,
    split: str = "val",
    threshold: float = 0.5,
    warmup_runs: int = 10,
    processed_dir: Path | None = None,
    splits_csv: Path | None = None,
    train_stats_path: Path | None = None,
) -> dict[str, Any]:
    """Run complete evaluation and benchmarking on a saved .keras checkpoint."""
    root = get_project_root()
    cfg = load_config(root)
    img_size = int(cfg["img_size"])

    if norm_mode not in VALID_NORM_MODES:
        raise ValueError(f"Unsupported norm_mode '{norm_mode}'. Choose from {VALID_NORM_MODES}.")

    model = keras.models.load_model(ckpt_path, compile=False)
    df, x_eval, y_eval = load_eval_tensors(
        split=split,
        norm_mode=norm_mode,
        img_size=img_size,
        processed_dir=processed_dir,
        splits_csv=splits_csv,
        train_stats_path=train_stats_path,
    )

    preds_prob = model.predict(x_eval, batch_size=16, verbose=0)[..., 0]
    preds_bin = (preds_prob >= threshold).astype(np.float32)

    per_img_dice: list[float] = []
    per_img_iou: list[float] = []
    for i in range(len(df)):
        d, iou = compute_binary_dice_iou(y_eval[i], preds_bin[i])
        per_img_dice.append(d)
        per_img_iou.append(iou)

    df = df.copy()
    df["pred_dice"] = per_img_dice
    df["pred_iou"] = per_img_iou

    # Micro (dataset-wide pixel) Dice & IoU for completeness
    inter_all = float(np.sum((y_eval > 0.5) & (preds_bin > 0.5)))
    gt_all = float(np.sum(y_eval > 0.5))
    pred_all = float(np.sum(preds_bin > 0.5))
    global_dice = (2.0 * inter_all + EPSILON) / (gt_all + pred_all + EPSILON)
    global_iou = (inter_all + EPSILON) / (gt_all + pred_all - inter_all + EPSILON)

    avg_ms = benchmark_inference_ms(model, x_eval, warmup_runs=warmup_runs)
    disk_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    total_params = int(model.count_params())

    def _group_summary(col: str) -> dict[str, dict[str, float]]:
        summary: dict[str, dict[str, float]] = {}
        for grp_name, grp in df.groupby(col):
            summary[str(grp_name)] = {
                "count": int(len(grp)),
                "mean_dice": float(grp["pred_dice"].mean()),
                "std_dice": float(grp["pred_dice"].std(ddof=0)),
                "mean_iou": float(grp["pred_iou"].mean()),
                "std_iou": float(grp["pred_iou"].std(ddof=0)),
            }
        return summary

    return {
        "checkpoint": str(ckpt_path),
        "model_name": model.name,
        "norm_mode": norm_mode,
        "split": split,
        "num_samples": int(len(df)),
        "threshold": float(threshold),
        "hardware": detect_hardware_label(),
        "total_params": total_params,
        "disk_size_mb": round(disk_mb, 2),
        "inference_ms_per_image": round(avg_ms, 2),
        "mean_dice": float(df["pred_dice"].mean()),
        "std_dice": float(df["pred_dice"].std(ddof=0)),
        "mean_iou": float(df["pred_iou"].mean()),
        "std_iou": float(df["pred_iou"].std(ddof=0)),
        "global_micro_dice": float(global_dice),
        "global_micro_iou": float(global_iou),
        "by_modality": _group_summary("modality"),
        "by_contrast_subgroup": _group_summary("stratify_label"),
        "per_image_scores": df[["image_id", "modality", "stratify_label", "pred_dice", "pred_iou"]].to_dict(
            orient="records"
        ),
    }


def print_evaluation_report(res: dict[str, Any]) -> None:
    """Format and print an evaluation report cleanly to stdout."""
    print("\n" + "=" * 68)
    print(f"Evaluation Report | Model: {res['model_name']} | Split: {res['split']} (n={res['num_samples']})")
    print("=" * 68)
    print(f"Checkpoint      : {res['checkpoint']}")
    print(f"Norm Mode       : {res['norm_mode']} | Threshold: {res['threshold']}")
    print(f"Hardware        : {res['hardware']}")
    print(
        f"Params / Size   : {res['total_params']:,} params | {res['disk_size_mb']:.2f} MB | "
        f"Latency (bs=1): {res['inference_ms_per_image']:.2f} ms/img"
    )
    print(
        f"Per-Image Mean  : Dice = {res['mean_dice']:.4f} +/- {res['std_dice']:.4f} | "
        f"IoU = {res['mean_iou']:.4f} +/- {res['std_iou']:.4f}"
    )
    print(
        f"Global (Micro)  : Dice = {res['global_micro_dice']:.4f} | "
        f"IoU = {res['global_micro_iou']:.4f}"
    )

    print("\n--- Breakdown by Modality ---")
    for name, m in res["by_modality"].items():
        print(
            f"  {name:<14} (n={m['count']:>3}) | Dice={m['mean_dice']:.4f} +/- {m['std_dice']:.4f} | "
            f"IoU={m['mean_iou']:.4f} +/- {m['std_iou']:.4f}"
        )

    print("\n--- Breakdown by Contrast Subgroup ---")
    for name, m in res["by_contrast_subgroup"].items():
        print(
            f"  {name:<14} (n={m['count']:>3}) | Dice={m['mean_dice']:.4f} +/- {m['std_dice']:.4f} | "
            f"IoU={m['mean_iou']:.4f} +/- {m['std_iou']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained .keras segmentation checkpoint.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to .keras model file.")
    parser.add_argument("--norm_mode", type=str, required=True, choices=VALID_NORM_MODES)
    parser.add_argument("--split", type=str, default="val", choices=("val", "test"))
    parser.add_argument(
        "--confirm_test",
        action="store_true",
        help="Required guard flag when evaluating on the held-out test split.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--data_dir", type=Path, default=None, help="Folder with images/ and masks/.")
    parser.add_argument("--out_json", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    if args.split == "test" and not args.confirm_test:
        raise PermissionError(
            "Refusing to evaluate on held-out 'test' split without --confirm_test. "
            "Use --split val during model development."
        )

    res = evaluate_checkpoint(
        ckpt_path=args.ckpt,
        norm_mode=args.norm_mode,
        split=args.split,
        threshold=args.threshold,
        warmup_runs=args.warmup,
        processed_dir=args.data_dir,
    )
    print_evaluation_report(res)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"\nSaved JSON metrics to: {args.out_json}")


if __name__ == "__main__":
    main()
