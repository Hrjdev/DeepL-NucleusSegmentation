# Final Report Outline (English) — Project #12

> Pre-populated with verified Day 1 EDA statistics so the team can draft directly without guesswork.

## Title & Abstract
- **Title:** Cell Nucleus Foreground Segmentation in Microscopy Images: A Comparative Study of From-Scratch CNNs, Pretrained U-Net Encoders, and Contrast-Aware Training
- **Abstract:** Summarize problem, `stage1_train` dataset (`670` images), architectures compared (`Simple Enc-Dec`, `Basic U-Net`, `ResNet50-UNet`, `MobileNetV2-UNet`, `DenseNet121-UNet`), key ablation findings (loss + contrast augmentation), and best test Dice/IoU.

## 1. Introduction & Project Objective
- **Problem:** Semantic foreground segmentation separating cell nuclei from microscopy backgrounds.
- **Formulation:** Input RGB tensor `(256, 256, 3)` -> Output probability mask `(256, 256, 1)` -> thresholded binary foreground mask `{0, 1}`.
- **Scope Clarification:** Semantic foreground segmentation (merged nucleus masks) rather than instance-level separation.

## 2. Dataset & Exploratory Data Analysis (Verified Day 1 Stats)
- **Source:** Kaggle Data Science Bowl 2018 (`stage1_train`), **670** labeled microscopy images.
- **Integrity Audit:** `0` missing images, `0` corrupted images, `0` empty mask folders.
- **Color Mode Finding:** All **670/670** raw images are **4-channel RGBA** PNGs; alpha channel stripped via `.convert("RGB")` to match ImageNet 3-channel backbones.
- **Resolution Distribution:** Ranges from `256x256` (most common: `334/670`, 49.9%) up to `1040x1388` (also `256x320`: 112, `520x696`: 92, `360x360`: 91, `1024x1024`: 16).
- **Nuclei Density:** `1` to `375` individual nuclei per image (median `27.0`, mean `43.97`).
- **Pixel-Level Class Imbalance:** Global Foreground = **13.41%** (`13,899,809 px`), Background = **86.59%** (`89,788,267 px`); per-image foreground ratio spans `0.03%` (`0.0003`) to `59.20%` (`0.5920`), median `10.67%`.
- **Contrast & Modality Distribution:** Strong bimodal intensity split between dark-background grayscale fluorescence (`546` images, `mean_intensity <= 100`, median `13.78`) and bright-background microscopy (`124` images, `mean_intensity > 100`), which further separates into **bright colored H&E histology (`108` images)** and **bright grayscale brightfield (`16` images, all `1024x1024`, sparse small nuclei with `fg_ratio` 1.07%–2.64%)**. Overall contrast (`std_intensity`) ranges from `2.36` (ultra-low contrast) to `60.60` (median `14.72`).
- **Figures:** `report/figures/fig1_eda_representative_samples.png`, `report/figures/fig2_eda_distributions.png`.

## 3. Data Partitioning & Preprocessing Pipeline
- *(To be completed on Day 2)* Near-duplicate check, contrast/modality stratified `70/15/15` split (`splits.csv`), train-only intensity statistics, synchronized geometric/photometric augmentations, nearest-neighbor mask resizing, backbone-specific `preprocess_input`.

## 4. Methodology & Model Architectures
- **4.1 From-Scratch Baselines:** `Simple Conv Encoder-Decoder` (no skips) vs. `Basic U-Net` (skips), identical `[32, 64, 128, 256, 512]` filter layout.
- **4.2 Pretrained U-Net Framework:** `ResNet50`, `MobileNetV2` (`out_relu` 1280-ch bottleneck), and `DenseNet121` encoders initialized with ImageNet weights; U-Net decoder randomly initialized from scratch. Confirm no DSB 2018 test-set overlap with ImageNet pretraining.
- **4.3 Transfer Learning Protocol:** Stage 1 (Frozen Encoder) vs. Stage 2 (Selective Unfreezing of final encoder blocks + `BatchNormalization` kept frozen + lower LR).
- **4.4 Controlled Ablations:** Loss functions (`BCE`, `Soft Dice`, `BCE+Dice`, `Focal+Dice`) and Contrast Augmentations (`None`, `Geometric`, `Geometric + Contrast/Photometric`).

## 5. Experimental Results
- *(Day 3–6)* Scratch comparison, Frozen vs. Fine-Tuned table & learning curves, Loss & Contrast Ablation results (overall + contrast subgroups), Final Held-Out Test Table (Dice, IoU, Params, Disk Size MB, Same-Hardware Inference Time on NVIDIA L4).

## 6. Qualitative Results & Error Analysis
- *(Day 6)* Best 5 & Worst 5 test predictions (Original | GT | Prediction | TP/FP/FN Error Map), failure mode taxonomy.

## 7. Demonstration & Reproducibility
- *(Day 4–6)* Live Gradio app (`app.py`) screenshots + independent clean-environment execution test.

## 8. Limitations & Conclusion
- Foreground mask merging loses boundaries between touching/clustered nuclei.
- Resizing `1024x1024` / `1040x1388` images to `256x256` reduces resolution on tiny nuclei.
- Honest comparison of transfer learning vs. from-scratch U-Net across contrast regimes.

## 9. Individual Contribution Table
- Lead/Support matrix across Members 1–4.

## 10. References & Acknowledgements
- Kaggle Data Science Bowl 2018, TensorFlow / Keras (`2.21.0` / `3.13.2`), ImageNet pretrained weights, U-Net (Ronneberger et al., 2015), ResNet, MobileNetV2, DenseNet.
