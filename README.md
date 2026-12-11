# Cell Nucleus Foreground Segmentation in Microscopy Images (Project #12)

Binary semantic foreground segmentation of cell nuclei from heterogeneous microscopy images using the **Kaggle Data Science Bowl 2018** (`stage1_train` — 670 publicly labeled images, https://www.kaggle.com/competitions/data-science-bowl-2018/data) dataset, implemented in **TensorFlow / Keras**.

> **Project Status:** Complete — See [report/final_report.md](report/final_report.md) for the full 10-section English report and [PROJECT_STATUS.md](PROJECT_STATUS.md) for verified benchmark summaries and engineering rules.  
> **Trained Weights & Dataset Archive (Google Drive):** https://drive.google.com/drive/folders/1hqcaTyQDPZIcGhhddeh2s7TwocfNbRoD?usp=sharing (`weights.zip`, `data.7z`, `data-science-bowl-2018.zip`)

## Project Scope
- **Task:** Binary Semantic Foreground Segmentation (individual nucleus masks merged into a single binary foreground mask)
- **From-Scratch Baselines:** Simple Convolutional Encoder-Decoder (no skip connections) vs. Basic U-Net (with skip connections)
- **Transfer Learning Backbones (Common U-Net Decoder):** `ResNet50`, `MobileNetV2` (`out_relu`), `DenseNet121` (ImageNet-pretrained encoders; Frozen Encoder vs. Selective Fine-Tuning)
- **Controlled Investigations:** Loss functions (`BCE`, `Dice`, `BCE+Dice`, `Focal+Dice`) and augmentation strategies (`none`, `geometric`, `contrast`) under varying microscopy contrast regimes (`dark_gray`, `bright_color`, `bright_gray`)
- **Evaluation:** Per-image mean **Dice** and **IoU**, model size, same-hardware inference speed (Google Colab Pro NVIDIA L4), qualitative error analysis, and a live **Gradio** demo

## Team & Roles (4 Members)

| Activity | Lead | Support |
| :--- | :---: | :---: |
| Dataset Exploration, Mask Merging, Modality/Contrast Splitting & Contrast Ablations | **Emir Erbil** *(Member 1)* | Mehmet Furkan Can / Taygan Tunç |
| From-Scratch Baselines (Simple Enc-Dec vs. Basic U-Net) & Loss Function Ablations | **Mehmet Furkan Can** *(Member 2)* | Emir Erbil / Muhammed Yusuf Çakır |
| Pretrained CNN Encoders (`ResNet50`, `MobileNetV2`, `DenseNet121`) & Transfer Learning | **Muhammed Yusuf Çakır** *(Member 3)* | Mehmet Furkan Can / Taygan Tunç |
| Evaluation Benchmark, Error Analysis, Gradio Demo & Final Report Integration | **Taygan Tunç** *(Member 4)* | Emir Erbil / Muhammed Yusuf Çakır |

## Hybrid Workflow
- **Local (Windows / macOS M4-M5):** Code development, EDA, data preprocessing, visualization, and offline **Gradio** demonstration.
- **Google Colab Pro (NVIDIA L4, TF 2.21.0 / Keras 3.13.2):** Full model training, ablation runs, and single-hardware final test & inference-time benchmarking.

## Repository Structure
```text
DeepLearningProject/
├── PROJECT_STATUS.md                # Complete Days 1-7 status, verified results & setup guide
├── DAY1_CHECKLIST.md                # Day 1 execution checklist
├── DAY2_CHECKLIST.md                # Day 2 execution checklist
├── README.md                        # Setup, structure & quick commands
├── requirements.txt                 # Aligned package versions (TF 2.21 / Keras 3.13 / Gradio 6)
├── app.py                           # Gradio 6.x live demo (auto .keras discovery + Otsu fallback)
├── train.py                         # Unified CLI trainer (scratch, Stage 1 frozen, Stage 2 --finetune)
├── evaluate.py                      # Evaluation, contrast breakdown & bs=1 latency benchmark
├── configs/config.yaml              # Shared hyperparameters & paths (seed=42, img_size=256)
├── data/
│   ├── metadata.csv                 # Per-image EDA stats (contrast, intensity, fg_ratio)
│   ├── splits.csv                   # LOCKED 70/15/15 group-stratified split (470/100/100)
│   └── train_stats.json             # Train-only RGB channel mean/std statistics
├── demo_samples/                    # Unseen test microscopy samples for Gradio demo
├── experiments/
│   ├── experiment_log.csv           # Centralized log (all 17 trained experiments)
│   ├── curves/                      # Per-epoch CSV & PNG loss/Dice curves
│   ├── eval_val/                    # Standalone val evaluations & threshold sweep
│   └── eval_test/                   # Locked single-L4 held-out test JSON benchmarks
├── notebooks/
│   ├── 01_eda_and_masks.ipynb       # Dataset integrity & EDA notebook
│   └── 02_colab_training.ipynb      # Google Colab Pro (NVIDIA L4) runner for Days 3-6
├── report/
│   ├── final_report.md              # Complete English Final Report (Sections 1-10)
│   ├── report_outline.md            # Report outline with verified EDA/split facts
│   └── figures/                     # EDA, curves, subgroup bars & TP/FP/FN error maps
└── src/
    ├── utils.py                     # Root resolution, config loader & deterministic seeding
    ├── data_prep.py                 # RGBA->RGB conversion & binary mask merging
    ├── eda_visuals.py               # Representative overlay plots & Colab zip packager
    ├── split_data.py                # Near-duplicate check, embryo z-stack grouping & split
    ├── augmentations.py             # Synchronized Albumentations 2.x transforms (INTER_NEAREST masks)
    ├── dataset.py                   # tf.data pipeline & backbone-specific normalization
    ├── metrics.py                   # Keras-serializable Dice & IoU metrics
    ├── losses.py                    # BCE, Soft Dice, BCE+Dice, Focal+Dice losses
    ├── models_scratch.py            # Simple Conv Encoder-Decoder & Basic U-Net
    ├── models_pretrained.py         # ResNet50 / MobileNetV2 / DenseNet121 U-Nets + Stage 2 unfreeze
    ├── verify_backbones.py          # Pretrained backbone skip-layer & normalization check
    ├── sanity_check.py              # 1-batch (8-image) overfit sanity check
    └── visualize.py                 # Curve comparisons, subgroup bars & TP/FP/FN error maps
```

## Setup & Quick Commands (Fresh Clone)

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Trained Weights & Dataset Archives (Google Drive)
Because `data/raw/`, `data/processed/`, `weights/*.keras`, `*.zip`, and `*.7z` are excluded from Git, download the shared Google Drive folder:

- **Google Drive Link:** https://drive.google.com/drive/folders/1hqcaTyQDPZIcGhhddeh2s7TwocfNbRoD?usp=sharing
  - `weights.zip` — Trained `.keras` model checkpoints (the archive already contains a `weights/` folder, so extract it **at the repository root**, not inside `weights/`).
  - `data.7z` — Project `data/` folder containing `data/processed/` (`670` RGB images + `670` merged binary masks) along with metadata/splits (extract so `data/processed/images/` and `data/processed/masks/` exist).
  - `data-science-bowl-2018.zip` — Original raw Kaggle Data Science Bowl 2018 archive (source: https://www.kaggle.com/competitions/data-science-bowl-2018/data; only needed if rebuilding `data/processed/` from scratch via `python src/data_prep.py`).

```bash
# Example unpacking after downloading from Google Drive:
# 1) Trained checkpoints -> weights/
unzip -q weights.zip                     # Windows: Expand-Archive weights.zip -DestinationPath . -Force
ls weights/*.keras                       # must list 17 files (NOT weights/weights/...)

# 2) Processed dataset -> data/ (extract data.7z using 7-Zip / p7zip so data/processed/images & masks exist)
7z x data.7z -o. -y
```
*(Important: Keep original `.keras` filenames inside `weights/` so `app.py` auto-detects the correct normalization mode — `MobileNetV2`, `ResNet50`, `DenseNet121`, or `scratch` — or manually pick the matching normalization mode in the Gradio dropdown. Do **NOT** regenerate `data/splits.csv`.)*

### 3. Verify Pipeline & Run Live Demo
```bash
python src/metrics.py
python src/losses.py
python src/models_scratch.py
python src/dataset.py                # Requires data/processed/
python src/models_pretrained.py      # Requires data/processed/ + internet for ImageNet weights
python app.py                        # Launches Gradio demo (works even with empty weights/)
```

### 4. Day 3 Training (Colab Pro L4)
`train.py` trains one model per run (`bce_dice` loss, `geometric` augmentation, `seed=42`). It saves the best
checkpoint to `weights/`, the curves to `experiments/curves/`, and appends a row to `experiments/experiment_log.csv`.
```bash
python train.py --model simple_encoder_decoder --owner Member2   # scratch, 60 epochs
python train.py --model basic_unet --owner Member2               # scratch, 60 epochs
python train.py --model ResNet50 --owner Member3                 # Stage 1 frozen, 35 epochs
python train.py --model MobileNetV2 --owner Member3              # Stage 1 frozen, 35 epochs
python train.py --model DenseNet121 --owner Member3              # Stage 1 frozen, 35 epochs

# Check a trained model on validation:
python evaluate.py --ckpt weights/basic_unet_scratch_bce_dice_geometric.keras --norm_mode scratch
```
Quick local test on CPU: add `--epochs 2 --limit 16`.

### 5. Day 4 Fine-Tuning & Loss Ablation (Colab Pro L4)
`--finetune` runs Stage 2: it loads the Stage 1 checkpoint from `weights/`, unfreezes the top 30% of the encoder
(BatchNorm stays frozen) and trains 30 epochs with `lr=1e-4`. Run it after Stage 1 has finished.
```bash
python train.py --model ResNet50 --finetune --owner Member3
python train.py --model MobileNetV2 --finetune --owner Member3
python train.py --model DenseNet121 --finetune --owner Member3

# Loss ablation: same model, only the loss changes (bce_dice is the default run above)
python train.py --model basic_unet --loss bce --owner Member2
python train.py --model basic_unet --loss dice --owner Member2
python train.py --model basic_unet --loss focal_dice --owner Member2
```
### 6. Final Held-Out Test Benchmark Summary (`test`, `n=100`, NVIDIA L4, `th=0.5`)

| Model Architecture | Variant | Params (M) | Size (MB) | L4 Latency | Test Mean Dice ± Std | Test Mean IoU | Test Micro Dice |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Simple Conv Enc-Dec` | `bce_dice`, `geometric` | `6.99M` | `80.17` | `61.31 ms` | `0.8882 ± 0.0787` | `0.8068` | `0.8931` |
| `Basic U-Net` | `bce_dice`, `geometric` | `7.77M` | `89.14` | `63.62 ms` | `0.9015 ± 0.0813` | `0.8292` | `0.9050` |
| `Basic U-Net` | `focal_dice`, `none` | `7.77M` | `89.14` | `63.66 ms` | `0.9070 ± 0.0835` | `0.8387` | `0.9121` |
| `ResNet50-UNet` Stage 2 | `bce_dice`, `geometric` | `30.04M` | `295.76` | `278.05 ms` | `0.9108 ± 0.0610` | `0.8415` | `0.9131` |
| `DenseNet121-UNet` Stage 2 | `bce_dice`, `geometric` | `12.97M` | `118.11` | `500.88 ms` | `0.9121 ± 0.0610` | `0.8437` | `0.9153` |
| **`MobileNetV2-UNet` Stage 2** | **`bce_dice`, `geometric`** | **`6.86M`** | **`75.61`** | `189.68 ms` | **`0.9138 ± 0.0586`** | **`0.8462`** | `0.9144` |
| **`MobileNetV2-UNet` Stage 2** | **`focal_dice`, `none`** | **`6.86M`** | **`75.61`** | `189.52 ms` | `0.9128 ± 0.0582` | `0.8446` | **`0.9164`** |

Full analysis, contrast-subgroup tables, qualitative TP/FP/FN error grids, limitations, and references are in [report/final_report.md](report/final_report.md).
