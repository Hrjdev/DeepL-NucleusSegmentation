# Project Handoff, Current Status & Remaining Roadmap (Days 1–7)

> **For Teammates & AI Coding Assistants:** Read this document first after cloning the repository. It summarizes the exact project objective, non-negotiable rules, verified progress through **Day 2**, what remains for **Days 3–7**, and exact setup steps so nothing breaks on Windows, macOS (M4/M5), or Google Colab Pro.

---

## 1. Project Overview & Scope

- **Topic #12:** *Cell Nucleus Foreground Segmentation in Microscopy Images*
- **Task Type:** **Binary Semantic Foreground Segmentation** (individual instance masks merged into a single binary foreground mask; NOT instance segmentation).
- **Framework & Runtime:** TensorFlow `2.21.0` / Keras `3.13.2` (matched locally on Windows/macOS and on Google Colab Pro `NVIDIA L4 24GB`).
- **Dataset Scope (`stage1_train` ONLY):**
  - We use **only the 670 publicly labeled training images** from Kaggle Data Science Bowl 2018 (`stage1_train`).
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

## 4. Remaining Work Plan (Days 3–7)

### Team Role Matrix (Every Member Codes & Runs Experiments)

| Role | Primary Ownership (Days 3–7) | Support |
| :--- | :--- | :--- |
| **Member 1** | Data pipeline maintenance, **Contrast Augmentation Ablation** (Day 5), subgroup analysis, Report Sec 1–3 | Member 2 / Member 4 |
| **Member 2** | `train_scratch.py`, **Simple Enc-Dec & Basic U-Net full training** (Day 3), **Loss Function Ablation** (Day 4–5), Report Sec 4.1 & 5.1–5.3 | Member 1 / Member 3 |
| **Member 3** | `train_transfer.py`, **3 Pretrained U-Nets Stage 1 Frozen** (Day 3) & **Stage 2 Fine-Tuning** (Day 4), Combined Best Candidate, Report Sec 4.2–4.3 & 5.2 | Member 2 / Member 4 |
| **Member 4** | Same-GPU **Colab L4 Final Test Benchmark** (`evaluate.py`), `src/visualize.py` (**Error Analysis**), **Gradio Demo** (`app.py`), **Final Report & Slides** integration | All Members |

### Day-by-Day Remaining Tasks

- **Day 3 — Full Baseline & Stage 1 (Frozen) Training (Colab Pro L4):**
  - Build `train_scratch.py` and `train_transfer.py` (supporting `--data_dir` for Colab `/content/processed`, saving best `.keras` checkpoints by `val_dice`, saving training curve CSVs/plots, and appending rows to `experiments/experiment_log.csv`).
  - Train **5 models** under identical `splits.csv`, `bce_dice` loss, `geometric` aug, `seed=42`:
    1. `Simple Conv Encoder-Decoder` (scratch, 60–80 epochs)
    2. `Basic U-Net` (scratch, 60–80 epochs)
    3. `ResNet50-UNet` Stage 1 Frozen (35 epochs)
    4. `MobileNetV2-UNet` Stage 1 Frozen (35 epochs)
    5. `DenseNet121-UNet` Stage 1 Frozen (35 epochs)
- **Day 4 — Stage 2 Fine-Tuning & Loss Ablation Start (Colab Pro L4):**
  - Load Stage 1 best checkpoints and run Stage 2 selective unfreezing (`unfreeze_top_encoder_blocks(..., keep_bn_frozen=True)`, `lr=1e-4` / `5e-5`, `ReduceLROnPlateau` + `EarlyStopping`) for all 3 pretrained encoders.
  - Compare Frozen vs Fine-Tuned `val_dice` / `val_iou`.
  - Begin Loss Function ablation (`bce`, `dice`, `bce_dice`, `focal_dice`) on the strongest base architecture.
  - Connect a real trained `.keras` model into `app.py` and test locally + on Colab.
- **Day 5 — Controlled Ablations & Model Lock (Colab Pro L4):**
  - Finish Loss Function ablation (4 losses) and evaluate **by contrast subgroup** (`dark_low`, `bright_gray`, `he_low`, etc.).
  - Run Contrast Augmentation ablation (`none` vs `geometric` vs `contrast`) holding architecture + best loss constant.
  - Train combined best candidate if optimal loss + contrast aug weren't paired yet.
  - Sweep validation decision threshold (`0.3, 0.4, 0.5, 0.6, 0.7`) on `val` only; **lock all final models** (no more training after Day 5!).
- **Day 6 — Held-Out Test Benchmark, Error Analysis & Demo Finalization:**
  - Run `evaluate.py --split test --confirm_test` on **all final models in a single Colab Pro NVIDIA L4 session** to record Test Dice, Test IoU, Contrast-Subgroup Dice/IoU, Params, Disk Size (MB), and `batch_size=1` Inference Latency (`ms/img`).
  - Write `src/visualize.py` to generate training curves and Top-5 Best + Top-5 Worst test predictions (`Original | GT | Prediction | TP/FP/FN Error Map`) and classify failure modes.
  - Update `demo_samples/` with unseen `test` images, verify offline Gradio demo on MacBook Pro M5 / Windows, and have a different teammate test fresh installation from `README.md`.
- **Day 7 — Final English Report, Slides & Rehearsal:**
  - Complete the 10-section English Final Report PDF (using `report/report_outline.md` as the template), 12–15 slide English Presentation, final `README.md` with Google Drive model weights link, Individual Contribution Table, and 4-member Q&A rehearsal.

---

## 5. Fresh Setup Guide for Teammates (Windows / macOS / Colab)

> **Why data folders are empty after `git clone`:** `data/raw/`, `data/processed/`, `*.zip`, and `weights/*.keras` are intentionally excluded in `.gitignore`. You do **NOT** need raw Kaggle `stage1_train` unless re-running `src/data_prep.py` from scratch.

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
3. Download **`processed_dsb2018.zip` (57.23 MB)** from the team's shared Google Drive and unzip it **directly into `data/processed/`** (because the zip contains `images/` and `masks/` at its root):
   - **Windows PowerShell:**
     ```powershell
     Expand-Archive -Path processed_dsb2018.zip -DestinationPath data\processed -Force
     ```
   - **macOS / Linux:**
     ```bash
     unzip -q processed_dsb2018.zip -d data/processed
     ```
4. Verify local environment:
   ```bash
   python src/dataset.py
   python app.py   # Opens Gradio demo (Otsu fallback works even before weights exist)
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
