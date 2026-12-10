"""Data preparation script for Data Science Bowl 2018 (stage1_train).

Converts 4-channel RGBA microscopy images to 3-channel RGB PNGs, merges
individual instance nucleus masks into a single binary foreground mask
(values {0, 255}), verifies image-mask consistency, computes pixel-level
class imbalance statistics, and exports per-image metadata to data/metadata.csv.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm


def get_project_root() -> Path:
    """Resolve the repository root containing configs/config.yaml."""
    cwd = Path.cwd().resolve()
    for candidate in [cwd, *cwd.parents]:
        if (candidate / "configs" / "config.yaml").exists():
            return candidate
    return Path(__file__).resolve().parent.parent


def load_config(project_root: Path) -> dict[str, Any]:
    """Load YAML configuration from configs/config.yaml."""
    config_path = project_root / "configs" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_instance_masks(mask_paths: list[Path], height: int, width: int) -> np.ndarray:
    """Merge individual nucleus binary masks into a single {0, 255} mask."""
    merged = np.zeros((height, width), dtype=np.uint8)
    for mask_path in mask_paths:
        with Image.open(mask_path) as m_img:
            m_arr = np.asarray(m_img.convert("L"), dtype=np.uint8)
        if m_arr.shape != (height, width):
            raise ValueError(
                f"Mask shape {m_arr.shape} does not match image {(height, width)} at {mask_path}"
            )
        merged = np.maximum(merged, m_arr)

    return ((merged > 0).astype(np.uint8)) * 255


def compute_image_stats(
    image_id: str,
    img_np: np.ndarray,
    merged_mask: np.ndarray,
    num_nuclei: int,
) -> dict[str, Any]:
    """Compute intensity, contrast, color difference, and foreground ratio stats."""
    h, w = img_np.shape[:2]
    fg_pixels = int((merged_mask > 0).sum())
    total_pixels = int(h * w)

    img_f32 = img_np.astype(np.float32)
    color_diff = float(np.abs(img_f32[:, :, 0] - img_f32[:, :, 2]).mean())

    return {
        "image_id": image_id,
        "height": h,
        "width": w,
        "num_nuclei": num_nuclei,
        "fg_pixels": fg_pixels,
        "total_pixels": total_pixels,
        "fg_ratio": fg_pixels / total_pixels,
        "mean_intensity": float(img_f32.mean()),
        "std_intensity": float(img_f32.std()),
        "color_diff": color_diff,
    }


def prepare_dataset() -> None:
    """Run RGB conversion, binary mask merging, validation, and metadata export."""
    project_root = get_project_root()
    cfg = load_config(project_root)

    raw_dir = project_root / cfg["paths"]["raw_train"]
    processed_dir = project_root / cfg["paths"]["processed_dir"]
    out_img_dir = processed_dir / "images"
    out_mask_dir = processed_dir / "masks"

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    sample_dirs = sorted([p for p in raw_dir.iterdir() if p.is_dir()])
    if not sample_dirs:
        raise FileNotFoundError(f"No sample directories found in {raw_dir}")

    records: list[dict[str, Any]] = []
    total_fg_pixels = 0
    total_pixels = 0

    for sample_dir in tqdm(sample_dirs, desc="Preparing DSB2018"):
        sample_id = sample_dir.name
        img_path = sample_dir / "images" / f"{sample_id}.png"
        mask_paths = sorted((sample_dir / "masks").glob("*.png"))

        if not img_path.exists():
            raise FileNotFoundError(f"Missing image: {img_path}")
        if not mask_paths:
            raise FileNotFoundError(f"No masks found in: {sample_dir / 'masks'}")

        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB")
            img_np = np.asarray(img_rgb, dtype=np.uint8)

        h, w = img_np.shape[:2]
        merged_mask = merge_instance_masks(mask_paths, h, w)

        # Mandatory integrity checks
        assert img_np.shape == (h, w, 3), f"Unexpected RGB shape for {sample_id}: {img_np.shape}"
        assert img_np.shape[:2] == merged_mask.shape[:2], f"Shape mismatch for {sample_id}"
        assert set(np.unique(merged_mask)).issubset({0, 255}), f"Non-binary mask for {sample_id}"
        assert merged_mask.sum() > 0, f"Empty merged mask for {sample_id}"

        img_rgb.save(out_img_dir / f"{sample_id}.png")
        Image.fromarray(merged_mask).save(out_mask_dir / f"{sample_id}.png")

        stats = compute_image_stats(sample_id, img_np, merged_mask, len(mask_paths))
        records.append(stats)
        total_fg_pixels += stats["fg_pixels"]
        total_pixels += stats["total_pixels"]

    metadata_df = pd.DataFrame(records)
    metadata_path = project_root / cfg["paths"]["metadata_csv"]
    metadata_df.to_csv(metadata_path, index=False)

    fg_pct = (total_fg_pixels / total_pixels) * 100.0
    bg_pct = 100.0 - fg_pct

    print("\n" + "=" * 55)
    print("Data Preparation Summary")
    print("=" * 55)
    print(f"Processed images & masks : {len(metadata_df)}")
    print(f"Output images dir        : {out_img_dir}")
    print(f"Output masks dir         : {out_mask_dir}")
    print(f"Metadata CSV             : {metadata_path}")
    print("\n--- Pixel-Level Class Balance (Global) ---")
    print(f"  Foreground (Nuclei)    : {fg_pct:.2f}% ({total_fg_pixels:,} px)")
    print(f"  Background             : {bg_pct:.2f}% ({total_pixels - total_fg_pixels:,} px)")
    print("\n--- Per-Image Distributions ---")
    for col in ["fg_ratio", "mean_intensity", "std_intensity", "color_diff"]:
        s = metadata_df[col]
        print(
            f"  {col:<15} -> min: {s.min():.4f}, median: {s.median():.4f}, "
            f"mean: {s.mean():.4f}, max: {s.max():.4f}"
        )


if __name__ == "__main__":
    prepare_dataset()
