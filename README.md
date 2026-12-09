# Cell Nucleus Foreground Segmentation in Microscopy Images (Project #12)

Binary semantic foreground segmentation of cell nuclei from heterogeneous microscopy images using the **Kaggle Data Science Bowl 2018** (`stage1_train` — 670 publicly labeled images) dataset, implemented in **TensorFlow / Keras**.

> **Teammates & AI Assistants:** Read [PROJECT_STATUS.md](PROJECT_STATUS.md) first for the complete progress summary (Days 1–2 done, Days 3–7 roadmap), engineering rules (locked `splits.csv`, test quarantine), and Colab/local setup details.

## Project Scope
- **Task:** Binary Semantic Foreground Segmentation (individual nucleus masks merged into a single binary foreground mask)
- **From-Scratch Baselines:** Simple Convolutional Encoder-Decoder (no skip connections) vs. Basic U-Net (with skip connections)
- **Transfer Learning Backbones (Common U-Net Decoder):** `ResNet50`, `MobileNetV2` (`out_relu`), `DenseNet121` (ImageNet-pretrained encoders; Frozen Encoder vs. Selective Fine-Tuning)
- **Controlled Investigations:** Loss functions (`BCE`, `Dice`, `BCE+Dice`, `Focal+Dice`) and augmentation strategies (`none`, `geometric`, `contrast`) under varying microscopy contrast regimes (`dark_gray`, `bright_color`, `bright_gray`)
- **Evaluation:** Per-image mean **Dice** and **IoU**, model size, same-hardware inference speed (Google Colab Pro NVIDIA L4), qualitative error analysis, and a live **Gradio** demo

## Team & Roles (4 Members)

| Activity | Lead | Support |
| :--- | :---: | :---: |
| Dataset Exploration, Mask Merging, Modality/Contrast Splitting & Contrast Ablations | Member 1 | Member 2 / Member 4 |
| From-Scratch Baselines (Simple Enc-Dec vs. Basic U-Net) & Loss Function Ablations | Member 2 | Member 1 / Member 3 |
| Pretrained CNN Encoders (`ResNet50`, `MobileNetV2`, `DenseNet121`) & Transfer Learning | Member 3 | Member 2 / Member 4 |
| Evaluation Benchmark, Error Analysis, Gradio Demo & Final Report Integration | Member 4 | Member 1 / Member 3 |

## Hybrid Workflow
- **Local (Windows / macOS M4-M5):** Code development, EDA, data preprocessing, visualization, and offline **Gradio** demonstration.
- **Google Colab Pro (NVIDIA L4, TF 2.21.0 / Keras 3.13.2):** Full model training, ablation runs, and single-hardware final test & inference-time benchmarking.

## Repository Structure
```text
DeepLearningProject/
├── PROJECT_STATUS.md                # Full handoff summary, rules, Day 1-2 results & Day 3-7 plan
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
├── demo_samples/                    # Sample microscopy images for Gradio demo
├── experiments/experiment_log.csv   # Centralized experiment tracking log
├── notebooks/
│   ├── 01_eda_and_masks.ipynb       # Dataset integrity & EDA notebook
│   └── 02_colab_training.ipynb      # Google Colab Pro (NVIDIA L4) runner for Days 3-6
├── report/
│   ├── report_outline.md            # Final English report structure & verified EDA/split facts
│   └── figures/                     # Generated report figures (fig1..fig4)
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

### 2. Unpack Processed Dataset (`processed_dsb2018.zip`)
Because `data/raw/`, `data/processed/`, and `*.zip` are excluded from Git, download `processed_dsb2018.zip` (`57.23 MB`) from the team's shared Google Drive and extract it **into `data/processed/`**:
```bash
# macOS / Linux / Colab:
mkdir -p data/processed
unzip -q processed_dsb2018.zip -d data/processed

# Windows PowerShell:
# Expand-Archive -Path processed_dsb2018.zip -DestinationPath data\processed -Force
```
*(Only run `python src/data_prep.py` if rebuilding `data/processed/` from raw Kaggle `data/raw/stage1_train/`. Do NOT regenerate `data/splits.csv`.)*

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
Frozen vs fine-tuned and loss results are compared from the `val_dice` / `val_iou` columns of
`experiments/experiment_log.csv`. `python app.py` lists every checkpoint in `weights/` automatically.
