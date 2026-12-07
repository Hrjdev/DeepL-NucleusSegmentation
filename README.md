# Cell Nucleus Foreground Segmentation in Microscopy Images (Project #12)

Binary semantic foreground segmentation of cell nuclei from heterogeneous microscopy images using the **Kaggle Data Science Bowl 2018** (`stage1_train`) dataset, implemented in **TensorFlow / Keras**.

## Project Scope
- **Task:** Binary Semantic Foreground Segmentation (individual instance masks merged into a single binary foreground mask)
- **From-Scratch Baselines:** Simple Convolutional Encoder-Decoder (no skip connections) vs. Basic U-Net (with skip connections)
- **Transfer Learning Backbones (Common U-Net Decoder):** `ResNet50`, `MobileNetV2`, `DenseNet121` (ImageNet-pretrained encoders; Frozen Encoder vs. Selective Fine-Tuning)
- **Controlled Investigations:** Loss functions (`BCE`, `Dice`, `BCE+Dice`, `Focal+Dice`) and augmentation strategies under varying microscopy contrast regimes
- **Evaluation:** Per-image mean **Dice** and **IoU**, model size, same-hardware inference speed (Colab Pro NVIDIA L4), qualitative error analysis, and a live **Gradio** demo

## Team & Roles (4 Members)

| Activity | Lead | Support |
| :--- | :---: | :---: |
| Dataset Exploration, Mask Merging, Modality/Contrast Splitting & `tf.data` Pipeline | Member 1 | Member 2 / Member 4 |
| From-Scratch Baselines (Simple Enc-Dec vs. Basic U-Net) & Loss Function Ablations | Member 2 | Member 1 / Member 3 |
| Pretrained CNN Encoders (`ResNet50`, `MobileNetV2`, `DenseNet121`) & Transfer Learning | Member 3 | Member 2 / Member 4 |
| Evaluation Benchmark, Error Analysis, Gradio Demo & Final Report Integration | Member 4 | Member 1 / Member 3 |

## Hybrid Workflow
- **Local (Windows / macOS):** Code development, EDA, data preprocessing, visualization, and offline Gradio demonstration.
- **Google Colab Pro (NVIDIA L4, TF 2.21.0 / Keras 3.13.2):** Model training, ablation runs, and single-hardware final test & inference-time benchmarking.

## Repository Structure
```text
DeepLearningProject/
├── configs/config.yaml              # Shared hyperparameters & paths (seed=42, img_size=256)
├── data/
│   ├── metadata.csv                 # Per-image EDA stats (contrast, intensity, fg_ratio)
│   └── splits.csv                   # Locked stratified train/val/test split (Day 2)
├── experiments/experiment_log.csv   # Centralized experiment tracking log
├── notebooks/01_eda_and_masks.ipynb # Initial dataset integrity & EDA notebook
├── report/
│   ├── report_outline.md            # Final English report structure & EDA facts
│   └── figures/                     # Generated figures for report & slides
└── src/
    ├── data_prep.py                 # RGBA->RGB conversion & binary mask merging
    ├── eda_visuals.py               # Representative overlay plots & Colab zip packager
    ├── metrics.py                   # Serializable Dice & IoU metrics
    ├── losses.py                    # BCE, Soft Dice, BCE+Dice, Focal+Dice losses
    ├── models_scratch.py            # Simple Conv Encoder-Decoder & Basic U-Net
    └── verify_backbones.py          # Pretrained backbone skip-layer & normalization check
```

## Setup & Quick Commands
```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. **Prepare data locally** (after placing `stage1_train` under `data/raw/`):
   ```bash
   python src/data_prep.py
   python src/eda_visuals.py
   ```
2. **Verify metrics, losses, and scratch architectures:**
   ```bash
   python src/metrics.py
   python src/losses.py
   python src/models_scratch.py
   ```
3. **Verify pretrained backbone skip layers (Colab Pro / internet required on first run):**
   ```bash
   python src/verify_backbones.py
   ```
