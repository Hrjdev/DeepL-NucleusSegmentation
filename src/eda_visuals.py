"""Generate EDA figures and package processed dataset for Google Colab.

Produces:
- report/figures/fig1_eda_representative_samples.png (8x3 visual overlay check)
- report/figures/fig2_eda_distributions.png (feature & class-balance histograms)
- processed_dsb2018.zip (processed RGB images + merged binary masks)
"""

import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image


def get_project_root() -> Path:
    """Resolve the repository root containing configs/config.yaml."""
    cwd = Path.cwd().resolve()
    for candidate in [cwd, *cwd.parents]:
        if (candidate / "configs" / "config.yaml").exists():
            return candidate
    return Path(__file__).resolve().parent.parent


def load_config(project_root: Path) -> dict[str, Any]:
    """Load YAML configuration."""
    with open(project_root / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def select_representative_samples(meta: pd.DataFrame) -> list[tuple[str, str]]:
    """Select 8 distinct images spanning all 3 modalities and low-contrast regimes."""
    selected: list[tuple[str, str]] = []
    used_ids: set[str] = set()

    # 1. Very low-contrast dark fluorescence (smallest std_intensity)
    low_contrast = meta[meta["mean_intensity"] <= 100].sort_values("std_intensity", ascending=True)
    for _, row in low_contrast.iterrows():
        img_id = row["image_id"]
        if img_id not in used_ids:
            selected.append((img_id, f"Low Contrast (mu={row['mean_intensity']:.1f}, std={row['std_intensity']:.1f})"))
            used_ids.add(img_id)
        if len(selected) == 2:
            break

    # 2. Bright-BG colored H&E histology
    histology = meta[(meta["mean_intensity"] > 100) & (meta["color_diff"] >= 1.0)].sort_values(
        "std_intensity", ascending=False
    )
    for _, row in histology.iloc[::max(1, len(histology) // 4)].iterrows():
        img_id = row["image_id"]
        if img_id not in used_ids:
            selected.append((img_id, f"Bright H&E (mu={row['mean_intensity']:.1f}, std={row['std_intensity']:.1f})"))
            used_ids.add(img_id)
        if len(selected) == 4:
            break

    # 3. Bright-BG grayscale brightfield (all 1024x1024, sparse small nuclei)
    bright_gray = meta[(meta["mean_intensity"] > 100) & (meta["color_diff"] < 1.0)].sort_values(
        "fg_ratio", ascending=True
    )
    for _, row in bright_gray.iloc[::max(1, len(bright_gray) // 3)].iterrows():
        img_id = row["image_id"]
        if img_id not in used_ids:
            selected.append((img_id, f"Bright Gray (mu={row['mean_intensity']:.1f}, std={row['std_intensity']:.1f})"))
            used_ids.add(img_id)
        if len(selected) == 6:
            break

    # 4. Dark-BG fluorescence (clear contrast)
    fluorescence = meta[(meta["mean_intensity"] < 30) & (meta["std_intensity"] > 15)].sort_values(
        "std_intensity", ascending=False
    )
    for _, row in fluorescence.iloc[::max(1, len(fluorescence) // 4)].iterrows():
        img_id = row["image_id"]
        if img_id not in used_ids:
            selected.append((img_id, f"Dark Fluoresc. (mu={row['mean_intensity']:.1f}, std={row['std_intensity']:.1f})"))
            used_ids.add(img_id)
        if len(selected) == 8:
            break

    return selected


def make_overlay(img_rgb: np.ndarray, mask_bin: np.ndarray, alpha: float = 0.40) -> np.ndarray:
    """Create a semi-transparent green overlay of the binary mask over an RGB image."""
    overlay = img_rgb.astype(np.float32).copy()
    fg = mask_bin > 0
    green = np.array([0.0, 255.0, 80.0], dtype=np.float32)
    overlay[fg] = (1.0 - alpha) * overlay[fg] + alpha * green
    return np.clip(overlay, 0, 255).astype(np.uint8)


def plot_representative_samples(
    samples: list[tuple[str, str]],
    img_dir: Path,
    mask_dir: Path,
    out_path: Path,
) -> None:
    """Plot and save figure of Original RGB | Merged Binary Mask | Overlay."""
    fig, axes = plt.subplots(len(samples), 3, figsize=(11, 2.7 * len(samples)))
    col_titles = ["Original RGB", "Merged Binary Mask", "Overlay (Ground Truth)"]

    for r, (img_id, label) in enumerate(samples):
        img_np = np.asarray(Image.open(img_dir / f"{img_id}.png").convert("RGB"))
        mask_np = np.asarray(Image.open(mask_dir / f"{img_id}.png").convert("L"))
        overlay_np = make_overlay(img_np, mask_np)

        axes[r, 0].imshow(img_np)
        axes[r, 0].set_ylabel(f"{label}\n({img_id[:8]}...)", fontsize=8, fontweight="bold")
        axes[r, 1].imshow(mask_np, cmap="gray", vmin=0, vmax=255)
        axes[r, 2].imshow(overlay_np)

        for c in range(3):
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=11, fontweight="bold")
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_distributions(meta: pd.DataFrame, out_path: Path) -> None:
    """Plot and save histograms of foreground ratio, intensity, contrast, and nucleus counts."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    specs = [
        ("fg_ratio", "Foreground Pixel Ratio per Image", "Foreground Ratio", "#2b8cbe"),
        ("mean_intensity", "Mean Image Intensity (Modality Split)", "Mean Pixel Intensity [0-255]", "#e34a33"),
        ("std_intensity", "Image Contrast (Pixel Std Dev)", "Intensity Std Dev", "#31a354"),
        ("num_nuclei", "Nuclei Count per Image", "Number of Nuclei", "#756bb1"),
    ]

    for ax, (col, title, xlabel, color) in zip(axes.flat, specs):
        values = meta[col].values
        ax.hist(values, bins=30, color=color, alpha=0.85, edgecolor="white")
        ax.axvline(np.median(values), color="black", linestyle="--", linewidth=1.2, label=f"Median: {np.median(values):.2f}")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Image Count", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def package_processed_zip(processed_dir: Path, zip_path: Path) -> None:
    """Zip processed images/ and masks/ into a single archive for Google Colab."""
    files_to_pack: list[Path] = []
    for sub in ("images", "masks"):
        files_to_pack.extend(sorted((processed_dir / sub).glob("*.png")))

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files_to_pack:
            arcname = file_path.relative_to(processed_dir).as_posix()
            zf.write(file_path, arcname=arcname)


def main() -> None:
    project_root = get_project_root()
    cfg = load_config(project_root)

    processed_dir = project_root / cfg["paths"]["processed_dir"]
    meta_path = project_root / cfg["paths"]["metadata_csv"]
    meta = pd.read_csv(meta_path)

    samples = select_representative_samples(meta)
    fig1_path = project_root / "report" / "figures" / "fig1_eda_representative_samples.png"
    fig2_path = project_root / "report" / "figures" / "fig2_eda_distributions.png"

    plot_representative_samples(
        samples,
        processed_dir / "images",
        processed_dir / "masks",
        fig1_path,
    )
    plot_distributions(meta, fig2_path)

    zip_path = project_root / "processed_dsb2018.zip"
    package_processed_zip(processed_dir, zip_path)
    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)

    print("=" * 55)
    print("Stage 3 (EDA Visuals & Colab Zip) Complete")
    print("=" * 55)
    print(f"Saved Fig 1 : {fig1_path}")
    print(f"Saved Fig 2 : {fig2_path}")
    print(f"Saved Zip   : {zip_path} ({zip_size_mb:.2f} MB)")
    print("\nSelected Representative Samples:")
    for img_id, label in samples:
        print(f"  - {img_id}: {label}")


if __name__ == "__main__":
    main()
