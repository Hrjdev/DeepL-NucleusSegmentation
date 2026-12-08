"""TensorFlow data pipeline with backbone-aware normalization and visual verification.

Supports:
- Normalization modes: 'scratch' (train-only channel z-score),
  'ResNet50', 'MobileNetV2', 'DenseNet121' (Keras preprocess_input on [0, 255] RGB).
- Strict binary mask output in {0.0, 1.0} with shape (H, W, 1).
- Generating report/figures/fig3_preprocessed_augmented_samples.png when run directly.
"""

import json
import sys
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.augmentations import get_train_transforms, get_val_transforms
from src.utils import get_project_root, load_config

VALID_NORM_MODES = ("scratch", "ResNet50", "MobileNetV2", "DenseNet121")

_PREPROCESS_FN = {
    "ResNet50": keras.applications.resnet50.preprocess_input,
    "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    "DenseNet121": keras.applications.densenet.preprocess_input,
}


def load_train_stats(stats_path: Path | None = None) -> dict[str, Any]:
    """Load training-set channel statistics from data/train_stats.json."""
    root = get_project_root()
    path = stats_path or (root / load_config(root)["paths"]["train_stats_json"])
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_image(
    img_rgb: np.ndarray,
    mode: str = "scratch",
    train_stats: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply model-specific normalization to an RGB image in [0, 255]."""
    if mode not in VALID_NORM_MODES:
        raise ValueError(f"Unknown normalization mode '{mode}'. Choose from {VALID_NORM_MODES}.")

    img_f32 = img_rgb.astype(np.float32)
    if mode == "scratch":
        stats = train_stats or load_train_stats()
        mean_01 = np.asarray(stats["mean_01"], dtype=np.float32).reshape(1, 1, 3)
        std_01 = np.asarray(stats["std_01"], dtype=np.float32).reshape(1, 1, 3)
        return ((img_f32 / 255.0) - mean_01) / std_01

    return _PREPROCESS_FN[mode](img_f32.copy()).astype(np.float32)


def denormalize_for_display(
    img_norm: np.ndarray,
    mode: str = "scratch",
    train_stats: dict[str, Any] | None = None,
) -> np.ndarray:
    """Invert model-specific normalization back to displayable [0, 255] uint8 RGB."""
    arr = img_norm.astype(np.float32).copy()
    if mode == "scratch":
        stats = train_stats or load_train_stats()
        mean_01 = np.asarray(stats["mean_01"], dtype=np.float32).reshape(1, 1, 3)
        std_01 = np.asarray(stats["std_01"], dtype=np.float32).reshape(1, 1, 3)
        rgb = ((arr * std_01) + mean_01) * 255.0
    elif mode == "MobileNetV2":
        rgb = (arr + 1.0) * 127.5
    elif mode == "ResNet50":
        # Caffe mode converts RGB->BGR and subtracts ImageNet BGR means
        bgr_means = np.array([103.939, 116.779, 123.68], dtype=np.float32).reshape(1, 1, 3)
        bgr = arr + bgr_means
        rgb = bgr[..., ::-1]
    elif mode == "DenseNet121":
        # Torch mode scales [0,1] and normalizes with ImageNet RGB mean/std
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        rgb = ((arr * std) + mean) * 255.0
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def load_split_dataframe(
    split: str,
    splits_csv: Path | None = None,
) -> pd.DataFrame:
    """Read splits.csv and filter rows for a specific split ('train', 'val', or 'test')."""
    root = get_project_root()
    cfg = load_config(root)
    csv_path = splits_csv or (root / cfg["paths"]["splits_csv"])
    df = pd.read_csv(csv_path)
    sub = df[df["split"] == split].reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No samples found for split='{split}' in {csv_path}")
    return sub


def build_tf_dataset(
    split: str,
    backbone_or_mode: str = "scratch",
    aug_mode: str = "geometric",
    batch_size: int = 16,
    img_size: int = 256,
    shuffle: bool | None = None,
    seed: int = 42,
    processed_dir: Path | None = None,
    splits_csv: Path | None = None,
    train_stats_path: Path | None = None,
    limit: int | None = None,
) -> tf.data.Dataset:
    """Create a tf.data.Dataset yielding (image_batch, mask_batch) float32 tensors."""
    root = get_project_root()
    cfg = load_config(root)
    proc_dir = processed_dir or (root / cfg["paths"]["processed_dir"])
    train_stats = load_train_stats(train_stats_path)

    sub_df = load_split_dataframe(split, splits_csv)
    if limit is not None:
        sub_df = sub_df.iloc[:limit].reset_index(drop=True)

    is_train = split == "train"
    do_shuffle = is_train if shuffle is None else shuffle
    transform = (
        get_train_transforms(img_size=img_size, aug_mode=aug_mode)
        if is_train
        else get_val_transforms(img_size=img_size)
    )

    img_dir = proc_dir / "images"
    mask_dir = proc_dir / "masks"
    image_ids = sub_df["image_id"].tolist()

    def _load_and_transform(img_id_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
        img_id = img_id_bytes.decode("utf-8")
        with Image.open(img_dir / f"{img_id}.png") as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_dir / f"{img_id}.png") as mm:
            mask = np.asarray(mm.convert("L"), dtype=np.uint8)

        transformed = transform(image=rgb, mask=mask)
        img_out = normalize_image(
            transformed["image"],
            mode=backbone_or_mode,
            train_stats=train_stats,
        )
        mask_bin = (transformed["mask"] > 127).astype(np.float32)[..., np.newaxis]
        return img_out, mask_bin

    def _tf_map(img_id_tensor: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        img_t, mask_t = tf.numpy_function(
            _load_and_transform,
            inp=[img_id_tensor],
            Tout=[tf.float32, tf.float32],
        )
        img_t.set_shape((img_size, img_size, 3))
        mask_t.set_shape((img_size, img_size, 1))
        return img_t, mask_t

    ds = tf.data.Dataset.from_tensor_slices(image_ids)
    if do_shuffle:
        ds = ds.shuffle(buffer_size=len(image_ids), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(_tf_map, num_parallel_calls=tf.data.AUTOTUNE)
    if not is_train or aug_mode == "none":
        ds = ds.cache()
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def _verify_pipeline_and_plot() -> None:
    """Verify shapes, mask values, all normalization modes, and save Fig 3."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = get_project_root()
    cfg = load_config(root)
    train_stats = load_train_stats()
    proc_dir = root / cfg["paths"]["processed_dir"]

    print("=== Verifying Dataset Pipeline Across All Normalization Modes ===")
    for mode in VALID_NORM_MODES:
        ds = build_tf_dataset(
            split="train" if mode == "scratch" else "val",
            backbone_or_mode=mode,
            aug_mode="geometric" if mode == "scratch" else "none",
            batch_size=8,
            limit=8,
        )
        imgs, masks = next(iter(ds))
        unique_mask_vals = np.unique(masks.numpy())
        assert imgs.shape == (8, 256, 256, 3), f"Bad image shape for {mode}: {imgs.shape}"
        assert masks.shape == (8, 256, 256, 1), f"Bad mask shape for {mode}: {masks.shape}"
        assert set(unique_mask_vals.tolist()).issubset({0.0, 1.0}), (
            f"Non-binary mask values for {mode}: {unique_mask_vals}"
        )
        print(
            f"  {mode:<12} -> img={imgs.shape} [{imgs.numpy().min():.2f}, {imgs.numpy().max():.2f}], "
            f"mask={masks.shape} unique={unique_mask_vals.tolist()}"
        )

    # Visual verification figure (Step 5): Original resized vs Geometric vs Contrast Aug
    train_df = load_split_dataframe("train")
    # Pick 4 diverse training samples (dark low, dark high, H&E, bright_gray)
    sample_rows = []
    for label in ("dark_low", "he_high", "bright_gray", "dark_high"):
        row = train_df[train_df["stratify_label"] == label].iloc[0]
        sample_rows.append(row)

    geo_tf = get_train_transforms(256, aug_mode="geometric")
    con_tf = get_train_transforms(256, aug_mode="contrast")
    val_tf = get_val_transforms(256)

    fig, axes = plt.subplots(len(sample_rows), 3, figsize=(11, 3.0 * len(sample_rows)))
    titles = [
        "Resized Only (256x256) + GT",
        "Geometric Aug (Image + Mask Sync)",
        "Contrast + Geometric Aug + GT",
    ]
    np.random.seed(42)

    for r, row in enumerate(sample_rows):
        img_id = row["image_id"]
        rgb = np.asarray(Image.open(proc_dir / "images" / f"{img_id}.png").convert("RGB"))
        mask = np.asarray(Image.open(proc_dir / "masks" / f"{img_id}.png").convert("L"))

        out_val = val_tf(image=rgb, mask=mask)
        out_geo = geo_tf(image=rgb, mask=mask)
        out_con = con_tf(image=rgb, mask=mask)

        # Pass through normalize -> denormalize on 'scratch' to prove round-trip accuracy
        for c, out_dict in enumerate((out_val, out_geo, out_con)):
            norm_img = normalize_image(out_dict["image"], mode="scratch", train_stats=train_stats)
            disp_img = denormalize_for_display(norm_img, mode="scratch", train_stats=train_stats)
            m_bin = (out_dict["mask"] > 127)
            assert set(np.unique(out_dict["mask"]).tolist()).issubset({0, 255})

            overlay = disp_img.astype(np.float32).copy()
            overlay[m_bin] = 0.6 * overlay[m_bin] + 0.4 * np.array([0.0, 255.0, 80.0], dtype=np.float32)
            axes[r, c].imshow(np.clip(overlay, 0, 255).astype(np.uint8))
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=10, fontweight="bold")
            if c == 0:
                axes[r, c].set_ylabel(f"{row['stratify_label']}\n({img_id[:8]}..)", fontsize=8, fontweight="bold")
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.tight_layout()
    fig3_path = root / "report" / "figures" / "fig3_preprocessed_augmented_samples.png"
    fig3_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig3_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved visual verification figure: {fig3_path}")


if __name__ == "__main__":
    _verify_pipeline_and_plot()
