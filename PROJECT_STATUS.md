# Project Handoff, Current Status & Final Results (Days 1–7 Complete)

> **For Teammates & AI Coding Assistants:** Days 1–7 are **COMPLETE**. All 17 experiments (`train.py`), validation ablations (`experiments/eval_val/`), single-GPU **NVIDIA L4** held-out test benchmarks (`experiments/eval_test/`), qualitative error analysis (`report/figures/`), unseen-test Gradio demo samples (`demo_samples/`), and the complete English Final Report ([report/final_report.md](report/final_report.md)) are in place. Do **not** alter `data/splits.csv`, `data/train_stats.json`, or re-tune on `test`.

---

## 1. Project Overview & Scope

- **Topic #12:** *Cell Nucleus Foreground Segmentation in Microscopy Images*
- **Task Type:** **Binary Semantic Foreground Segmentation** (individual instance masks merged into a single binary foreground mask; NOT instance segmentation).
- **Framework & Runtime:** TensorFlow `2.21.0` / Keras `3.13.2` (matched locally on Windows/macOS and on Google Colab Pro `NVIDIA L4 24GB`).
- **Dataset Scope (`stage1_train` ONLY):**
  - Source: Kaggle Data Science Bowl 2018 (https://www.kaggle.com/competitions/data-science-bowl-2018/data).
  - We use **only the 670 publicly labeled training images** from `stage1_train`.
  - **Why we do NOT use `stage1_test` / `stage2_test`:** Kaggle's `stage1_test` / `stage2_test` downloads do not provide ground-truth nucleus masks, making Dice/IoU evaluation impossible. Per Topic #12 (*"Create training, validation, and test partitions from the publicly labeled training images"*), our `train` (470), `val` (100), and held-out `test` (100) partitions all come strictly from `stage1_train`.

---

## 2. Non-Negotiable Engineering & Scientific Rules

1. **DO NOT modify or regenerate `data/splits.csv` or `data/train_stats.json`.** They are locked as of Day 2 so all 4 team members compare models on the exact same partitions.
2. **DO NOT evaluate on `--split test` until Day 6.** All model selection, hyperparameter tuning, loss ablations, contrast augmentation ablations, and threshold selection use `--split val` only. (`evaluate.py` requires `--confirm_test` as a safety lock.)
3. **Resizing & Mask Integrity:** Always resize RGB images with `cv2.INTER_LINEAR` and binary masks with **`cv2.INTER_NEAREST`**, keeping mask targets strictly in `{0.0, 1.0}`.
4. **Model-Specific Input Normalization (already handled in `src/dataset.py`):**
   - `scratch` (`simple_encoder_decoder`, `basic_unet`): train-only z-score via `data/train_stats.json`.
   - `ResNet50`, `MobileNetV2`, `DenseNet121`: pass `[0, 255]` RGB `float32` directly to `keras.applications.<backbone>.preprocess_input`. **NEVER divide by `255.0` beforehand.**
5. **BatchNormalization Rules:**
   - Scratch & decoder `conv_block` layers use `BatchNormalization(momentum=0.9)` so moving statistics converge cleanly.
   - During Stage 2 fine-tuning (`unfreeze_top_encoder_blocks`), **all encoder `BatchNormalization` layers MUST stay frozen** (`keep_bn_frozen=True`).
6. **Controlled Ablations (Day 5):** Change **only one factor at a time** (either loss function OR augmentation regime) while holding architecture, split, seed (`42`), and training budget comparable.
7. **Single-Hardware Final Benchmark (Day 6):** Training may run across sessions, but final Test Dice/IoU and `batch_size=1` inference latency (`ms/img`) for ALL compared models must be measured on the **same Google Colab Pro NVIDIA L4 GPU**.

---

## 3. Where We Stand: Completed Work (Days 1 & 2)

### Day 1 — Environment, EDA & Binary Mask Merging (DONE)
- **Files created:** `configs/config.yaml`, `requirements.txt`, `.gitignore`, `experiments/experiment_log.csv`, `notebooks/01_eda_and_masks.ipynb`, `src/data_prep.py`, `src/eda_visuals.py`, `src/metrics.py`, `src/losses.py`, `src/models_scratch.py`, `src/verify_backbones.py`, `report/report_outline.md`.
- **Verified EDA Facts (`stage1_train`):**
  - `670` images, `0` missing, `0` corrupted, `0` empty mask folders; `1` to `375` nuclei per image (median `27.0`, mean `43.97`).
  - **All `670/670` raw images were 4-channel `RGBA` PNGs** $\rightarrow$ converted to 3-channel `RGB`.
  - **Pixel-level class imbalance:** `13.41%` Foreground (`13,899,809 px`) vs `86.59%` Background (`89,788,267 px`); per-image foreground ranges from `0.03%` to `59.20%`.
  - **3 Visual Modalities discovered:**
    - `dark_gray`: `546` images (dark-background fluorescence)
    - `bright_color`: `108` images (pink/purple H&E stained histology)
    - `bright_gray`: `16` images (all `1024×1024`, large pale gray cytoplasm with tiny `1%–2.6%` dark nuclei)
  - **Artifacts generated:** `data/metadata.csv`, `processed_dsb2018.zip` (`57.23 MB`, stored on shared Google Drive), `report/figures/fig1_eda_representative_samples.png`, `report/figures/fig2_eda_distributions.png`.

### Day 2 — Leakage-Free Split, Data Pipeline, Pretrained Models, Sanity Check, Eval & Demo (DONE)
- **Files created:** `src/utils.py`, `src/split_data.py`, `src/augmentations.py`, `src/dataset.py`, `src/models_pretrained.py`, `src/sanity_check.py`, `evaluate.py`, `app.py`, `demo_samples/*.png`.
- **Critical Leakage Prevention Discovery (`src/split_data.py`):**
  - SHA-256 + `16×16` dHash + `32×32` zero-mean Pearson correlation caught a near-duplicate pair (`20b20ab04937..` vs `cb4df20a83b2..`, `pearson=0.9775`, `dhash_sim=0.9492`) belonging to a **6-slice `603×1272` Drosophila embryo z-stack series**. All 6 slices were linked into one `group_id` and kept together in `train`.
- **Locked Stratified Split (`data/splits.csv`, `seed=42`):**
  - `train`: **470 (70.1%)** | `val`: **100 (14.9%)** | `test`: **100 (14.9%)** (`0` image or group overlap).
  - 6 strata (`train/val/test`): `dark_low` (`128/27/27`), `dark_mid` (`127/28/27`), `dark_high` (`128/27/27`), `he_low` (`38/8/8`), `he_high` (`38/8/8`), `bright_gray` (`11/2/3`).
  - Train-only stats (`data/train_stats.json`): `mean_01=[0.169488, 0.153721, 0.188004]`, `std_01=[0.262862, 0.242197, 0.295517]`.
- **Pipeline & Architectures Verified:**
  - `src/dataset.py` verified across `scratch`, `ResNet50`, `MobileNetV2` (`out_relu` 1280-ch bottleneck), and `DenseNet121` (`fig3_preprocessed_augmented_samples.png`).
  - `src/models_pretrained.py` smoke-tested end-to-end (Stage 1 frozen $\rightarrow$ `.keras` save/reload $\rightarrow$ Stage 2 unfreeze with frozen `BatchNorm` $\rightarrow$ backward pass):
    - `resnet50_unet`: `30,043,553` params (`S1 trainable=6,452,769`, `S2 trainable=23,637,537`, `frozen_BN=16`)
    - `mobilenetv2_unet`: `6,864,481` params (`S1 trainable=4,603,425`, `S2 trainable=6,382,561`, `frozen_BN=16`)
    - `densenet121_unet`: `12,969,057` params (`S1 trainable=5,928,481`, `S2 trainable=8,783,393`, `frozen_BN=37`)
  - `src/sanity_check.py` (8-image 1-batch overfit, 50 epochs, `bce_dice`, `Adam lr=1e-3`):
    - `Simple Enc-Dec`: `eval(inf)_dice = 0.8886`, `iou = 0.8125`
    - `Basic U-Net`: `eval(inf)_dice = 0.9255`, `iou = 0.8638` (`fig4_day2_sanity_check.png`)
  - `evaluate.py` and `app.py` (Gradio `6.33.0`, 4 validation demo images + Otsu fallback) tested and verified.

---

## 4. Completed Work & Key Findings (Days 3–7 DONE)

All runs below used identical `data/splits.csv` (`470 train / 100 val / 100 test`, `seed=42`, `img_size=256`, `batch_size=16`) and are logged in `experiments/experiment_log.csv` (`exp 0..16`). Final test evaluation ran once on a single **Google Colab Pro NVIDIA L4** at the validation-locked threshold `0.5`:

### Final Held-Out Test Summary (`test`, `n=100`, NVIDIA L4, `th=0.5`)

| Model | Variant (`loss / aug`) | Params / Size | L4 `bs=1` | Val Mean Dice | Test Mean Dice ± Std | Test Mean IoU | Test Micro Dice |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_encoder_decoder` | `bce_dice / geometric` | `6.99M / 80.17 MB` | `61.31 ms` | `0.8999` | `0.8882 ± 0.0787` | `0.8068` | `0.8931` |
| `basic_unet` | `bce_dice / geometric` | `7.77M / 89.14 MB` | `63.62 ms` | `0.9150` | `0.9015 ± 0.0813` | `0.8292` | `0.9050` |
| `basic_unet` | `focal_dice / none` | `7.77M / 89.14 MB` | `63.66 ms` | `0.9206` | `0.9070 ± 0.0835` | `0.8387` | `0.9121` |
| `basic_unet` | `focal_dice / contrast` | `7.77M / 89.14 MB` | `63.98 ms` | `0.9133` | `0.9021 ± 0.0797` | `0.8298` | `0.9041` |
| `resnet50_unet` Stage 2 | `bce_dice / geometric` | `30.04M / 295.76 MB` | `278.05 ms` | `0.9212` | `0.9108 ± 0.0610` | `0.8415` | `0.9131` |
| `densenet121_unet` Stage 2 | `bce_dice / geometric` | `12.97M / 118.11 MB` | `500.88 ms` | `0.9209` | `0.9121 ± 0.0610` | `0.8437` | `0.9153` |
| **`mobilenetv2_unet` Stage 2** | **`bce_dice / geometric`** | **`6.86M / 75.61 MB`** | `189.68 ms` | `0.9218` | **`0.9138 ± 0.0586`** | **`0.8462`** | `0.9144` |
| **`mobilenetv2_unet` Stage 2** | **`focal_dice / none`** | **`6.86M / 75.61 MB`** | `189.52 ms` | **`0.9240`** | `0.9128 ± 0.0582` | `0.8446` | **`0.9164`** |

- **Days 3–5 Summary:** Skip connections raised Test Dice `+0.0133`; `focal_dice` beat `bce`, `dice`, and `bce_dice` on `val` (`bright_gray` `0.4762 -> 0.7212`); Stage 2 `MobileNetV2` cut parameter count below scratch baselines (`6.86M`) while cutting Test std (`0.0813 -> 0.0582`).
- **Day 6–7 Deliverables:** `report/figures/fig5`–`fig7` + TP/FP/FN Best-5/Worst-5 grids (`error_analysis_*.png`), unseen test `demo_samples/`, polished `app.py` (prioritizes Stage 2 checkpoints), and full English report in [`report/final_report.md`](report/final_report.md).

### Team Role Matrix (4 Members)

| Team Member (Role) | Primary Ownership | Support |
| :--- | :--- | :--- |
| **Emir Erbil** *(Member 1)* | Data pipeline, EDA/splitting, **Contrast Augmentation Ablation**, subgroup analysis, Report Sec 1–3 | Mehmet Furkan Can / Taygan Tunç |
| **Mehmet Furkan Can** *(Member 2)* | **Simple Enc-Dec & Basic U-Net training**, **Loss Function Ablation**, Report Sec 4.1 & 5.1–5.3 | Emir Erbil / Muhammed Yusuf Çakır |
| **Muhammed Yusuf Çakır** *(Member 3)* | **3 Pretrained U-Nets Stage 1 Frozen & Stage 2 Fine-Tuning**, Combined Best runs, Report Sec 4.2–4.3 & 5.2 | Mehmet Furkan Can / Taygan Tunç |
| **Taygan Tunç** *(Member 4)* | Same-GPU **Colab L4 Final Test Benchmark**, `src/visualize.py` **Error Analysis**, **Gradio Demo** (`app.py`), **Final Report** | All Members |

---

## 5. Fresh Setup Guide for Teammates (Windows / macOS / Colab)

> **Why data & weight folders are excluded from Git:** `data/raw/`, `data/processed/`, `*.zip`, `*.7z`, and `weights/*.keras` are intentionally excluded in `.gitignore`. Download them from the shared Google Drive folder:  
> **Google Drive Link:** https://drive.google.com/drive/folders/1hqcaTyQDPZIcGhhddeh2s7TwocfNbRoD?usp=sharing (`weights.zip`, `data.7z`, `data-science-bowl-2018.zip`).

### Option A: Local Setup (Windows or MacBook Pro M4/M5)
1. Clone & enter the repo (ensure `main` is up to date via `git pull`).
2. Create virtual environment & install dependencies:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\Activate.ps1
   # macOS:   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   *(macOS Note: CPU works out-of-the-box for `app.py`, `evaluate.py`, and scripts; only install `tensorflow-metal` separately if you want Apple Silicon GPU acceleration.)*
3. From the Google Drive link above:
   - Extract **`weights.zip`** at the repository root (the archive already contains the `weights/` folder; keep original `.keras` filenames so `app.py` auto-detects normalization).
   - Extract **`data.7z`** into the repo root so `data/processed/images/` and `data/processed/masks/` exist (needed for `train.py`, `evaluate.py`, `src/dataset.py`, `src/visualize.py`; `app.py` works offline with `weights/` alone!).
4. Verify local environment:
   ```bash
   python src/dataset.py
   python app.py   # Opens Gradio demo (auto-selects Stage 2 .keras weights, or Otsu fallback if weights/ is empty)
   ```

### Option B: Google Colab Pro Setup (NVIDIA L4 GPU)
```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/Hrjdev/DeepL-NucleusSegmentation.git
%cd DeepL-NucleusSegmentation
!mkdir -p data/processed
!unzip -q "/content/drive/MyDrive/DeepLearningProject/data/processed_dsb2018.zip" -d data/processed
!pip install -q -r requirements.txt
!python src/dataset.py
```
*(Update the Drive path above if your shared folder name differs.)*
