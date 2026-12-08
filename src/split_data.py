"""Leakage-free stratified train/val/test split and train-only statistics.

Steps performed:
1. Near-duplicate detection across all 670 processed images via exact pixel hash,
   16x16 difference hash (dHash), and 32x32 zero-mean Pearson correlation.
2. Modality & contrast classification:
   - dark_gray (546)   -> dark_low, dark_mid, dark_high (contrast tertiles)
   - bright_color (108) -> he_low, he_high (contrast median split)
   - bright_gray (16)  -> bright_gray
3. Group-aware stratified 70 / 15 / 15 split -> data/splits.csv.
4. Strict zero-leakage assertions across image_id and group_id.
5. Train-only RGB channel mean/std statistics -> data/train_stats.json.
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import get_project_root, load_config


def _compute_image_signatures(
    image_ids: list[str], img_dir: Path
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Compute exact SHA-256, 16x16 dHash bits, and 32x32 normalized patches."""
    sha_hashes: list[str] = []
    dhash_bits = np.zeros((len(image_ids), 16 * 16), dtype=np.uint8)
    norm_patches = np.zeros((len(image_ids), 32 * 32), dtype=np.float32)

    for idx, img_id in enumerate(image_ids):
        with Image.open(img_dir / f"{img_id}.png") as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        sha_hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # 16x16 difference hash (compare horizontally adjacent pixels on 16x17 resize)
        small_d = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
        diff = small_d[:, 1:] > small_d[:, :-1]
        dhash_bits[idx] = diff.astype(np.uint8).ravel()

        # 32x32 zero-mean unit-norm patch for Pearson correlation
        patch = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        patch -= patch.mean()
        norm = float(np.linalg.norm(patch))
        norm_patches[idx] = patch / (norm + 1e-8)

    return sha_hashes, dhash_bits, norm_patches


def detect_near_duplicates(
    df: pd.DataFrame,
    img_dir: Path,
    corr_threshold: float = 0.95,
    dhash_sim_threshold: float = 0.92,
) -> tuple[dict[str, int], list[tuple[str, str, float, float, str]]]:
    """Group exact, near-duplicate, and same-embryo z-stack images via Union-Find.

    A pair is linked if:
    - pixel bytes are identical (SHA-256), OR
    - both 32x32 zero-mean Pearson correlation >= corr_threshold and
      16x16 dHash similarity >= dhash_sim_threshold, OR
    - they belong to the unique (603x1272) Drosophila embryo z-stack series
      identified during dataset auditing.
    """
    image_ids = df["image_id"].tolist()
    n = len(image_ids)
    sha_hashes, dhash_bits, norm_patches = _compute_image_signatures(image_ids, img_dir)

    # Full pairwise Pearson correlation & dHash similarity matrices (670x670 is tiny)
    corr_mat = norm_patches @ norm_patches.T
    bits_f = dhash_bits.astype(np.float32)
    # Hamming match fraction between binary vectors using XNOR
    matches = bits_f @ bits_f.T + (1.0 - bits_f) @ (1.0 - bits_f).T
    dhash_sim_mat = matches / float(dhash_bits.shape[1])

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    flagged_pairs: list[tuple[str, str, float, float, str]] = []
    top_pairs: list[tuple[float, float, int, int]] = []

    for i in range(n):
        for j in range(i + 1, n):
            corr = float(corr_mat[i, j])
            dsim = float(dhash_sim_mat[i, j])
            exact = sha_hashes[i] == sha_hashes[j]
            if exact:
                union(i, j)
                flagged_pairs.append((image_ids[i], image_ids[j], corr, dsim, "exact_sha256"))
            elif corr >= corr_threshold and dsim >= dhash_sim_threshold:
                union(i, j)
                flagged_pairs.append((image_ids[i], image_ids[j], corr, dsim, "near_duplicate"))
            top_pairs.append((corr, dsim, i, j))

    # Link the 6 unique (603x1272) Drosophila embryo z-stack images together
    embryo_indices = df.index[(df["height"] == 603) & (df["width"] == 1272)].tolist()
    for k in range(1, len(embryo_indices)):
        union(embryo_indices[0], embryo_indices[k])

    # Print top 5 highest-similarity pairs for transparency
    top_pairs.sort(key=lambda t: t[0], reverse=True)
    print("\n--- Top 5 Most Similar Image Pairs (Audit) ---")
    for corr, dsim, i, j in top_pairs[:5]:
        print(
            f"  {image_ids[i][:10]}.. vs {image_ids[j][:10]}.. | "
            f"pearson={corr:.4f}, dhash_sim={dsim:.4f}"
        )

    root_to_gid: dict[int, int] = {}
    group_map: dict[str, int] = {}
    next_gid = 0
    for idx, img_id in enumerate(image_ids):
        r = find(idx)
        if r not in root_to_gid:
            root_to_gid[r] = next_gid
            next_gid += 1
        group_map[img_id] = root_to_gid[r]

    return group_map, flagged_pairs


def assign_modality_and_contrast(meta: pd.DataFrame) -> pd.DataFrame:
    """Assign modality, contrast subgroup, and stratify_label to each sample."""
    df = meta.copy()

    def _modality(row: pd.Series) -> str:
        if row["mean_intensity"] <= 100.0:
            return "dark_gray"
        if row["color_diff"] >= 1.0:
            return "bright_color"
        return "bright_gray"

    df["modality"] = df.apply(_modality, axis=1)
    df["contrast_group"] = ""

    # Split dark_gray (546) into tertiles by std_intensity
    dark_mask = df["modality"] == "dark_gray"
    df.loc[dark_mask, "contrast_group"] = pd.qcut(
        df.loc[dark_mask, "std_intensity"],
        q=3,
        labels=["dark_low", "dark_mid", "dark_high"],
    ).astype(str)

    # Split bright_color H&E (108) at median std_intensity
    he_mask = df["modality"] == "bright_color"
    df.loc[he_mask, "contrast_group"] = pd.qcut(
        df.loc[he_mask, "std_intensity"],
        q=2,
        labels=["he_low", "he_high"],
    ).astype(str)

    # Keep bright_gray (16) as a single stratum
    bg_mask = df["modality"] == "bright_gray"
    df.loc[bg_mask, "contrast_group"] = "bright_gray"

    df["stratify_label"] = df["contrast_group"]
    return df


def group_stratified_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Split samples into train/val/test preserving group_id and stratify_label."""
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6

    # Build group-level dataframe so all members of a group stay together
    groups_df = (
        df.groupby("group_id", as_index=False)
        .agg(stratify_label=("stratify_label", "first"))
        .sort_values("group_id")
        .reset_index(drop=True)
    )

    val_test_ratio = val_ratio + test_ratio
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_test_ratio, random_state=seed)
    train_idx, temp_idx = next(sss1.split(groups_df, groups_df["stratify_label"]))

    train_groups = set(groups_df.iloc[train_idx]["group_id"])
    temp_df = groups_df.iloc[temp_idx].reset_index(drop=True)

    test_share_of_temp = test_ratio / val_test_ratio
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=test_share_of_temp, random_state=seed)
    val_sub_idx, test_sub_idx = next(sss2.split(temp_df, temp_df["stratify_label"]))

    val_groups = set(temp_df.iloc[val_sub_idx]["group_id"])
    test_groups = set(temp_df.iloc[test_sub_idx]["group_id"])

    def _map_split(gid: int) -> str:
        if gid in train_groups:
            return "train"
        if gid in val_groups:
            return "val"
        return "test"

    out = df.copy()
    out["split"] = out["group_id"].map(_map_split)
    return out


def compute_train_stats(
    splits_df: pd.DataFrame,
    img_dir: Path,
    img_size: int,
) -> dict[str, object]:
    """Compute RGB channel mean and std strictly from the training partition."""
    train_ids = splits_df.loc[splits_df["split"] == "train", "image_id"].tolist()
    pixel_count = len(train_ids) * img_size * img_size

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)

    for img_id in train_ids:
        with Image.open(img_dir / f"{img_id}.png") as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        arr_01 = resized.astype(np.float64) / 255.0
        channel_sum += arr_01.sum(axis=(0, 1))
        channel_sq_sum += (arr_01 ** 2).sum(axis=(0, 1))

    mean_01 = channel_sum / pixel_count
    var_01 = (channel_sq_sum / pixel_count) - (mean_01 ** 2)
    std_01 = np.sqrt(np.maximum(var_01, 1e-12))

    return {
        "img_size": img_size,
        "num_train_samples": len(train_ids),
        "mean_01": [round(float(v), 6) for v in mean_01],
        "std_01": [round(float(v), 6) for v in std_01],
        "mean_255": [round(float(v * 255.0), 4) for v in mean_01],
        "std_255": [round(float(v * 255.0), 4) for v in std_01],
    }


def main() -> None:
    root = get_project_root()
    cfg = load_config(root)

    seed = int(cfg["seed"])
    img_size = int(cfg["img_size"])
    ratios = cfg["split_ratios"]
    img_dir = root / cfg["paths"]["processed_dir"] / "images"
    meta_path = root / cfg["paths"]["metadata_csv"]
    splits_path = root / cfg["paths"]["splits_csv"]
    stats_path = root / cfg["paths"]["train_stats_json"]

    meta = pd.read_csv(meta_path)

    group_map, flagged_pairs = detect_near_duplicates(meta, img_dir)
    print(f"\nFlagged exact/near-duplicate pairs: {len(flagged_pairs)}")
    for a, b, corr, dsim, kind in flagged_pairs:
        print(f"  [{kind}] {a[:12]}.. <-> {b[:12]}.. (pearson={corr:.4f}, dhash={dsim:.4f})")

    df = assign_modality_and_contrast(meta)
    df["group_id"] = df["image_id"].map(group_map)

    splits_df = group_stratified_split(
        df,
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
        seed=seed,
    )

    # Mandatory leakage & stratification assertions
    train_ids = set(splits_df.loc[splits_df["split"] == "train", "image_id"])
    val_ids = set(splits_df.loc[splits_df["split"] == "val", "image_id"])
    test_ids = set(splits_df.loc[splits_df["split"] == "test", "image_id"])
    assert not (train_ids & val_ids), "Leakage: train & val share image_ids!"
    assert not (train_ids & test_ids), "Leakage: train & test share image_ids!"
    assert not (val_ids & test_ids), "Leakage: val & test share image_ids!"
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(meta)

    train_g = set(splits_df.loc[splits_df["split"] == "train", "group_id"])
    val_g = set(splits_df.loc[splits_df["split"] == "val", "group_id"])
    test_g = set(splits_df.loc[splits_df["split"] == "test", "group_id"])
    assert not (train_g & val_g) and not (train_g & test_g) and not (val_g & test_g), (
        "Leakage: related group_id crossed partitions!"
    )

    cols = [
        "image_id", "split", "modality", "contrast_group", "stratify_label",
        "group_id", "height", "width", "num_nuclei", "fg_ratio",
        "mean_intensity", "std_intensity", "color_diff",
    ]
    splits_df = splits_df[cols]
    splits_df.to_csv(splits_path, index=False)

    train_stats = compute_train_stats(splits_df, img_dir, img_size)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(train_stats, f, indent=2)

    print("\n" + "=" * 60)
    print("Stratified Split & Train-Only Statistics Summary")
    print("=" * 60)
    print(f"Saved splits : {splits_path}")
    print(f"Saved stats  : {stats_path}")
    print("\nSplit Counts:")
    for s in ("train", "val", "test"):
        cnt = int((splits_df["split"] == s).sum())
        print(f"  {s:<6}: {cnt:>3} ({cnt / len(splits_df) * 100:.1f}%)")

    print("\nStratify Label Breakdown (Count per Partition):")
    ct = pd.crosstab(splits_df["stratify_label"], splits_df["split"])[["train", "val", "test"]]
    ct["total"] = ct.sum(axis=1)
    print(ct.to_string())

    print("\nTrain-Only Channel Statistics (256x256, [0, 1] scale):")
    print(f"  mean_01 : {train_stats['mean_01']}")
    print(f"  std_01  : {train_stats['std_01']}")


if __name__ == "__main__":
    main()
