# Presentation Outline & 4-Member Speaking Plan (Project #12)

**Title:** Cell Nucleus Foreground Segmentation in Microscopy Images  
**Course:** Deep Learning Project — Topic #12  
**Target Duration:** ~11–12 minutes (+ 3–5 min Q&A) · **12 Slides** (3 slides per member)  
**Team Members (4):**
1. **Emir Erbil** *(Member 1)* — Slides **1–3** (~3.0 min): Objective, EDA, Leakage Prevention & Preprocessing
2. **Mehmet Furkan Can** *(Member 2)* — Slides **4–6** (~2.5 min): Scratch Baselines, Loss Ablation & Contrast Augmentation Ablation
3. **Muhammed Yusuf Çakır** *(Member 3)* — Slides **7–9** (~2.5 min): Pretrained U-Net Backbones, 2-Stage Transfer Learning & Threshold Lock
4. **Taygan Tunç** *(Member 4)* — Slides **10–12** (~3.5 min incl. live demo): L4 Test Benchmark, Error Analysis, Live Gradio Demo & Conclusion

> **Slide Design Rules (Keep It Clean):** Max 4–5 short bullets per slide (≤12 words each), large visual charts/error maps from `report/figures/`, bold key numbers, zero paragraphs on slides. Use the *Speaker Cues* below while presenting.

---

## Speaking Schedule & Transition Flow

| Time | Slides | Speaker | Section | Core Takeaway |
| :--- | :---: | :--- | :--- | :--- |
| `0:00 – 3:00` | **1–3** | **Emir Erbil** | Intro, Dataset EDA, Leakage-Free Split & Preprocessing | Clean `670` RGB dataset, `13.41%` FG imbalance, zero-leakage `470/100/100` split |
| `3:00 – 5:30` | **4–6** | **Mehmet Furkan Can** | Scratch Baselines, Loss & Contrast Augmentation Ablations | Skip connections (`+0.0133` Test Dice), `Focal+Dice` rescues `bright_gray`, contrast helps H&E only |
| `5:30 – 8:00` | **7–9** | **Muhammed Yusuf Çakır** | 3 Pretrained Encoders, Stage 1→2 Protocol & Threshold Sweep | Encoder-only ImageNet weights, frozen BN in Stage 2, `MobileNetV2` leads Val (`0.9240`) at `τ=0.5` |
| `8:00 – 11:30` | **10–12** | **Taygan Tunç** | Held-Out L4 Test Results, Error Analysis, Live Demo & Wrap-Up | `MobileNetV2-UNet` (`6.86M`) wins Test (`0.9138` Mean / `0.9164` Micro), honest failures + live `app.py` demo |

---

## Slide-by-Slide Content Blueprint

### PART 1 — Emir Erbil *(Slides 1–3 · ~3.0 min)*

#### Slide 1: Cover Slide
- **Title:** Cell Nucleus Foreground Segmentation in Microscopy Images
- **Subtitle:** A Comparative Study of From-Scratch CNNs, Pretrained U-Net Encoders, and Contrast-Aware Training
- **Metadata:** Deep Learning Project — Topic #12 · Team: **Emir Erbil**, **Mehmet Furkan Can**, **Muhammed Yusuf Çakır**, **Taygan Tunç**
- **Footer:** TensorFlow `2.21` / Keras `3.13` · Kaggle Data Science Bowl 2018 (`stage1_train`) · GitHub Repo Link
- **Visual:** Clean 3-panel hero crop from `report/figures/fig1_eda_representative_samples.png` (one fluorescence, one H&E, one brightfield overlay).
- **Speaker Cue (~20s):** Introduce the team, topic #12, and our high-level goal: building and fairly benchmarking CNN segmentation pipelines across heterogeneous microscopy modalities.

#### Slide 2: Project Objective & Problem Formulation
- **On-Slide Bullets:**
  - **Task:** Binary Semantic Foreground Segmentation (all nucleus instances merged via pixel-wise OR).
  - **Input → Output:** `(256, 256, 3)` RGB (`float32`) → `(256, 256, 1)` `sigmoid` probability mask → binary at `τ = 0.5`.
  - **Core Questions (Topic #12):**
    1. Does U-Net's skip-connection decoder beat a Simple Conv Encoder-Decoder?
    2. How do 3 ImageNet-pretrained encoders (**ResNet50**, **MobileNetV2**, **DenseNet121**) compare under 2-stage transfer learning?
    3. How do **loss functions** and **contrast augmentation** behave under varying contrast?
  - **Scope Note:** Semantic foreground separation (touching nuclei merged, not instance-split).
- **Visual:** Simple horizontal diagram: `Raw RGBA + N Instance Masks → Logical OR → (256×256) RGB + Binary Mask → CNN → Sigmoid Mask`.
- **Speaker Cue (~50s):** Clearly state input, output, binary semantic scope, and why foreground-only Dice & IoU (excluding True Negative background pixels) are our primary metrics.

#### Slide 3: Dataset EDA, Leakage Prevention & Preprocessing
- **On-Slide Bullets:**
  - **Data Audit (`stage1_train`):** `670` images (`0` missing/corrupted), all `RGBA → RGB`; `1–375` masks/img (median `27`).
  - **Severe Imbalance & 3 Modalities:** Only **`13.41%` foreground** (`86.59%` bg); `dark_gray` (`81.5%`), `bright_color` H&E (`16.1%`), `bright_gray` (`2.4%`, `1024×1024`, `<2.7%` FG).
  - **Zero-Leakage Split (`data/splits.csv`, seed `42`):** Near-duplicate audit (`dHash` + Pearson `0.9775`) grouped a **6-slice Drosophila embryo z-stack** together in `train` → stratified **`470 / 100 / 100`** (`0` overlap; `test` quarantined).
  - **Preprocessing Integrity:** Bilinear resize for RGB, **nearest-neighbor (`INTER_NEAREST`)** for binary masks; train-only channel z-score (`scratch`) vs. native `preprocess_input` (pretrained).
- **Visual:** `report/figures/fig2_eda_distributions.png` (left) + 2–3 rows of `report/figures/fig3_preprocessed_augmented_samples.png` (right).
- **Speaker Cue (~110s):** Highlight the two key data findings professors love: (1) all 670 images were RGBA and `stage1_test` lacks masks so all splits come from `stage1_train`; (2) catching the 6-slice embryo z-stack prevented hidden data leakage. *(Hand off to Mehmet Furkan Can: "With our leakage-free pipeline verified, Mehmet Furkan will present our scratch baselines and controlled ablations.")*

---

### PART 2 — Mehmet Furkan Can *(Slides 4–6 · ~2.5 min)*

#### Slide 4: From-Scratch Baselines & Sanity Check
- **On-Slide Bullets:**
  - **Controlled Architecture Pair (`src/models_scratch.py`):** Identical `[32, 64, 128, 256]` stages, `512`-ch bottleneck + `SpatialDropout2D(0.1)`, `BN(0.9)`, `Conv2DTranspose`.
    - `Simple Conv Enc-Dec`: `6.99M` params — **no skip connections**.
    - `Basic U-Net`: `7.77M` params — **4 multi-scale skip concatenations** (`128, 64, 32, 16`).
  - **Day 2 One-Batch Overfit Sanity Check (8 imgs, 50 ep):** `Simple Enc-Dec` `0.8886` vs. `Basic U-Net` `0.9255` Dice — pipeline & gradients verified before full training.
  - **Full Scratch Result (`bce_dice + geo`):** Skip connections lift Val Dice `0.8999 → 0.9150` (`+0.0151`) and Test Dice `0.8882 → 0.9015` (`+0.0133`).
- **Visual:** `report/figures/fig4_day2_sanity_check.png`.
- **Speaker Cue (~45s):** Emphasize that keeping channel widths, depth, and optimizer identical isolates the pure gain of U-Net skip connections—especially for preserving tiny spatial structures.

#### Slide 5: Loss Function Ablation (`Basic U-Net` + `geometric`, Val `n=100`)
- **On-Slide Compact Table:**

| Loss Function | Val Mean Dice ± Std | Val Mean IoU | `dark_gray` (82) | `bright_color` (16) | `bright_gray` (2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BCE` | `0.9063 ± 0.0812` | `0.8369` | `0.9245` | `0.8668` | **`0.4762`** |
| `BCE + Dice` | `0.9150 ± 0.0572` | `0.8480` | `0.9282` | `0.8742` | `0.6961` |
| `Soft Dice` | `0.9158 ± 0.0582` | `0.8496` | `0.9289` | `0.8743` | `0.7099` |
| **`Focal + Dice`** (`γ=2.0`) | **`0.9163 ± 0.0566`** | **`0.8503`** | **`0.9294`** | `0.8736` | **`0.7212`** |

- **Key Takeaway:** Under `86.59%` background dominance, pure `BCE` collapses on sparse `bright_gray` nuclei (`0.4762`). **`Focal+Dice`** boosts `bright_gray` by **`+0.2450`** with the lowest overall variance (`±0.0566`).
- **Speaker Cue (~50s):** Walk across the `bright_gray` column—this single table directly answers "investigate loss functions under varying contrast".

#### Slide 6: Contrast Augmentation Ablation (`Basic U-Net` + `Focal+Dice`, Val `n=100`)
- **On-Slide Bullets:**
  - **3 Regimes (train-only, Albumentations):** `none` vs. `geometric` (flips/rot/affine) vs. `contrast` (`geo` + brightness/contrast `±0.25`, gamma `75–130`, CLAHE).
  - **Val Mean Dice:** `none` **`0.9206`** > `geometric` `0.9163` > `contrast` `0.9133`.
  - **Why? Modality Trade-Off Revealed by Subgroups:**
    - **`bright_color` (H&E):** `contrast` won (**`0.8795`**, cut std `±0.0600 → ±0.0441`) by normalizing stain variation.
    - **`dark_gray` (`82%`) & `bright_gray`:** Heavy photometric distortion caused early training oscillations (green curve) and hurt low-signal fluorescence (`0.9334 → 0.9253`).
- **Visual:** `report/figures/fig6_focal_aug_val_curves.png`.
- **Speaker Cue (~55s):** Emphasize scientific honesty—we report actual results even when heavier augmentation lowered global validation score, and explain the exact modality mechanism behind it. *(Hand off to Muhammed Yusuf Çakır: "Next, Muhammed Yusuf will cover our three pretrained CNN encoders and two-stage transfer learning protocol.")*

---

### PART 3 — Muhammed Yusuf Çakır *(Slides 7–9 · ~2.5 min)*

#### Slide 7: Pretrained CNN Encoders in a Shared U-Net Decoder
- **On-Slide Bullets:**
  - **3 Diverse ImageNet-1k Encoders** (zero overlap with DSB 2018 microscopy) paired with an **identical from-scratch U-Net decoder** (`bridge 512` → `256, 128, 64, 32` + 4 skip connections):
    - **`ResNet50-UNet`:** `30.04M` params (`6.45M` S1 / `23.64M` S2) — deep residual capacity.
    - **`MobileNetV2-UNet`:** **`6.86M` params** (`4.60M` S1 / `6.38M` S2) — depthwise-separable efficiency (**smaller than both scratch CNNs!**).
    - **`DenseNet121-UNet`:** `12.97M` params (`5.93M` S1 / `8.78M` S2) — multi-scale dense feature reuse.
  - **Explicit Disclosure:** Only encoders carry ImageNet weights; bridge & full decoder are trained from scratch.
  - **Normalization Discipline:** Raw `[0, 255]` `float32` passed directly into each backbone's native `preprocess_input`.
- **Visual:** Compact U-Net schematic showing `Pretrained Encoder (ResNet50 / MobileNetV2 / DenseNet121)` → `4 Skip Taps (128..16)` → `Shared Scratch Decoder`.
- **Speaker Cue (~50s):** Highlight model diversity (heavy residual vs. lightweight inverted residual vs. dense feature reuse) and exact pretrained scope.

#### Slide 8: Two-Stage Transfer Learning & Frozen BatchNorm Protocol
- **On-Slide Bullets:**
  - **Stage 1 — Frozen Encoder (`35 ep`, `Adam lr=1e-3`):** Adapts random decoder to ImageNet features without corrupting pretrained filters.
  - **Stage 2 — Selective Fine-Tuning (`30 ep`, `Adam lr=1e-4`):** Reloads best Stage 1 checkpoint; unfreezes top **`30%`** of encoder layers, excluding BatchNorm (`37` ResNet50 / `31` MobileNetV2 / `92` DenseNet121).
  - **Critical BN Decision:** All encoder `BatchNormalization` layers remain **frozen (`trainable=False`)** to prevent unstable running stats under `batch_size=16`.
  - **Consistent Stage 1 → Stage 2 Gains (`bce_dice + geo`, Val Dice):**
    - `ResNet50`: `0.9217 → 0.9225` · `MobileNetV2`: **`0.9220 → 0.9226`** · `DenseNet121`: `0.9213 → 0.9221`.
- **Visual:** `report/figures/fig5_architecture_val_curves.png`.
- **Speaker Cue (~55s):** Point to Figure 5—pretrained models start high and converge smoothly far ahead of `Simple Enc-Dec` and `Basic U-Net`. Explain *why* keeping encoder BN frozen mattered for `bs=16`.

#### Slide 9: Combined Candidate & Validation-Only Threshold Lock
- **On-Slide Bullets:**
  - **Combining Best Backbone + Best Loss:** Paired `MobileNetV2-UNet (Stage 1 → 2)` with `Focal+Dice` under `geometric` and `none`.
  - **Validation Selection (`val`, `n=100`):**
    - `MobileNetV2 S2 + Focal+Dice + geo`: `0.9206` Mean Dice (`bright_color`: `0.8916`).
    - **`MobileNetV2 S2 + Focal+Dice + none`:** **`0.9240 ± 0.0508`** Mean Dice, **`0.8626`** Mean IoU, **`0.9250`** Micro Dice, **`0.7808`** `bright_gray`.
  - **Decision Threshold Sweep (Validation Only):**
    - `τ = 0.4` → `0.9239` | **`τ = 0.5` → `0.9240` (Locked)** | `τ = 0.6` → `0.9226`.
  - **Protocol Discipline:** All checkpoints and `τ = 0.5` frozen *before* touching the held-out `test` split.
- **Visual:** Mini bar/callout comparing `Val Dice` progression from `Simple Enc-Dec (0.8999)` → `Basic U-Net (0.9150)` → `MobileNetV2 S2 Focal+Dice (0.9240)`.
- **Speaker Cue (~45s):** Emphasize zero test leakage—every hyperparameter, loss, augmentation, and threshold was decided strictly on `val`. *(Hand off to Taygan Tunç: "Now Taygan will present our final held-out test benchmark on NVIDIA L4, qualitative error analysis, and live demo.")*

---

### PART 4 — Taygan Tunç *(Slides 10–12 · ~3.5 min incl. live demo)*

#### Slide 10: Held-Out Test Comparison (`test`, `n=100`, Single NVIDIA L4 GPU)
- **On-Slide Compact Table (Key Models):**

| Model & Variant | Params / Size | L4 Latency (`bs=1`) | Test Mean Dice ± Std | Test Mean IoU | Micro Dice | `bright_color` | `bright_gray` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Simple Enc-Dec` (`bce_dice`, `geo`) | `6.99M` / `80 MB` | **`61.3 ms`** | `0.8882 ± 0.0787` | `0.8068` | `0.8931` | `0.8594` | `0.6128` |
| `Basic U-Net` (`bce_dice`, `geo`) | `7.77M` / `89 MB` | `63.6 ms` | `0.9015 ± 0.0813` | `0.8292` | `0.9050` | `0.8528` | `0.6710` |
| `ResNet50-UNet S2` (`bce_dice`, `geo`) | `30.04M` / `296 MB` | `278.1 ms` | `0.9108 ± 0.0610` | `0.8415` | `0.9131` | `0.8778` | `0.7599` |
| `DenseNet121-UNet S2` (`bce_dice`, `geo`) | `12.97M` / `118 MB` | `500.9 ms` | `0.9121 ± 0.0610` | `0.8437` | `0.9153` | **`0.8872`** | `0.7368` |
| **`MobileNetV2 S2`** (`bce_dice`, `geo`) | **`6.86M` / `76 MB`** | `189.7 ms` | **`0.9138 ± 0.0586`** | **`0.8462`** | `0.9144` | `0.8819` | `0.7605` |
| **`MobileNetV2 S2`** (`focal_dice`, `none`) | **`6.86M` / `76 MB`** | `189.5 ms` | `0.9128 ± 0.0582` | `0.8446` | **`0.9164`** | `0.8728` | **`0.8038`** |

- **Visual:** `report/figures/fig7_test_contrast_subgroups.png` (below or right of table).
- **Speaker Cue (~60s):** Highlight 3 key findings: (1) **Transfer learning slashed variance** (`±0.081 → ±0.058`) and boosted hard `bright_gray` & H&E subgroups; (2) **Val vs. Test honesty** — `MobileNetV2 BCE+Dice Geo` edged #1 Mean Dice (`0.9138`) due to better `he_low` generalization, while `MobileNetV2 Focal+Dice None` won Micro Dice (`0.9164`) and `bright_gray` (`0.8038`, `+0.191` over Simple Enc-Dec); (3) **Efficiency trade-off** — `MobileNetV2` has `4.4×` fewer params than `ResNet50`, while scratch U-Net has lowest `bs=1` latency (`63.6 ms`) due to fewer sequential kernel launches.

#### Slide 11: Qualitative Error Analysis & Limitations
- **On-Slide Visual:** Side-by-side crops from:
  - **Successes:** `report/figures/error_analysis_mobilenetv2_unet_stage2_finetune_focal_dice_none_test_best5.png` (`Dice 0.977–0.986`),
  - **Failures:** `report/figures/error_analysis_mobilenetv2_unet_stage2_finetune_focal_dice_none_test_worst5.png` (`Dice 0.694–0.797`) vs. `error_analysis_simple_encoder_decoder_..._worst5.png` (`0.537`).
- **4 Failure Modes & 3 Limitations:**
  1. **Defocused H&E tissue margins (`he_low`, `0.694`):** Faint chromatin → Blue FN.
  2. **`1024→256` downscaling on `bright_gray` (`0.733`):** 16× area reduction shrinks tiny nuclei (`Simple Enc-Dec` collapsed to `0.537`; U-Net + Focal-Dice recovered `+0.196`).
  3. **Optical fluorescence halos (`0.782–0.794`):** Out-of-focus glow → concentric Red FP rings.
  4. **Semantic mask limitation:** Merging instances fuses touching nuclei (future work: `512×512`/tiling + boundary-weighted loss or watershed/StarDist).
- **Speaker Cue (~50s):** Point directly to green (TP), red (FP), and blue (FN) overlays—show visually how skip connections rescued tiny brightfield nuclei where `Simple Enc-Dec` failed.

#### Slide 12: Live Demo (`app.py`), Team Contributions & Conclusion
- **Live Demo Plan (~75s):**
  - Run `python app.py` locally (keep Gradio tab pre-loaded before presentation!).
  - Select `mobilenetv2_unet_stage2_finetune_focal_dice_none.keras`, click 2 unseen `demo_samples/` images (1 H&E + 1 brightfield/fluorescence), show live binary mask, contoured overlay, and foreground coverage stats; optionally toggle threshold slider (`0.5`) to show sensitivity.
- **On-Slide Conclusion + Compact Contribution Matrix:**
  - **Key Conclusion:** Skip connections + `Focal+Dice` + Stage 2 `MobileNetV2-UNet` (`6.86M`, `75.6 MB`) deliver `0.9138` Mean Dice / `0.9164` Micro Dice across all 3 microscopy modalities.
  - **4-Member Ownership:** Emir (EDA/Splits/Contrast Aug) · Mehmet Furkan (Scratch Baselines/Loss Ablation) · Muhammed Yusuf (3 Pretrained U-Nets/2-Stage TL) · Taygan (L4 Benchmark/Error Analysis/Gradio Demo/Report).
- **Speaker Cue (~25s after demo):** Wrap up with the 1-sentence conclusion, thank the instructor, and invite questions.

---

## Oral Defense Q&A Cheat-Sheet (For ALL 4 Members)

Every team member should review these 8 likely instructor questions before presenting:

1. **Q: Why did you evaluate Dice and IoU on foreground only? Doesn't background inflate accuracy?**  
   *A:* Pixel accuracy would be ~87% even for an all-zero mask because background is `86.59%`. Computing Dice/IoU strictly on the foreground class excludes True Negatives from both numerator and denominator, measuring true nucleus overlap.
2. **Q: Where did your test split come from? Did you use Kaggle's `stage1_test`?**  
   *A:* Kaggle's `stage1_test` / `stage2_test` contain no ground-truth masks. Per Topic #12, we created leakage-free, contrast-stratified `470 / 100 / 100` (`train/val/test`) splits from the `670` publicly labeled `stage1_train` images, grouping a 6-slice Drosophila embryo z-stack together in `train`.
3. **Q: Why keep encoder `BatchNormalization` frozen during Stage 2 fine-tuning?**  
   *A:* With `batch_size=16`, updating BN running mean/variance shifts pretrained ImageNet feature distributions and destabilizes fine-tuning. Freezing encoder BN while unfreezing the top `30%` of convolutional weights consistently improved validation Dice across all 3 backbones.
4. **Q: Why did `MobileNetV2-UNet` (`6.86M`) beat the much larger `ResNet50-UNet` (`30.04M`)?**  
   *A:* With only `470` training images, `ResNet50`'s `30M` parameters have higher overfitting risk and heavier spatial compression, whereas `MobileNetV2`'s compact inverted-residual features generalize better on small biomedical datasets with `4.4×` fewer parameters.
5. **Q: Why is `MobileNetV2-UNet` slower per image (`189.5 ms`) than `Basic U-Net` (`63.6 ms`) on L4 GPU despite fewer parameters?**  
   *A:* Parameter count ≠ GPU `batch_size=1` latency. `MobileNetV2` executes far more sequential depthwise/pointwise kernel launches (`~155` layers) than our shallow 4-stage `Basic U-Net`, making single-image inference kernel-launch-bound (`DenseNet121` is even deeper at `500.9 ms`).
6. **Q: Why did `contrast` augmentation lower global validation Dice compared to `none`?**  
   *A:* `81.5%` of images are dark-background fluorescence where aggressive brightness/gamma/CLAHE shifts noise levels and causes early training oscillations (`Figure 6`). On pink/purple H&E (`bright_color`), `contrast` *did* help (`0.8795`, lowest std `±0.0441`), showing modality-conditional augmentation is better than global photometric jitter.
7. **Q: Your #1 model on `val` (`MobileNetV2 Focal+Dice None`, `0.9240`) came #2 on `test` Mean Dice (`0.9128` vs `0.9138` for `BCE+Dice Geo`). Did you re-tune?**  
   *A:* No—we locked checkpoints and `τ = 0.5` strictly on `val` and never revised models after seeing `test`. The `0.0010` swap is realistic small-sample variance (`he_low` has only `8` test images, where geometric aug helped), while `Focal+Dice None` still ranked #1 on Global Micro Dice (`0.9164`) and `bright_gray` (`0.8038`).
8. **Q: What is the biggest limitation of your semantic foreground mask approach?**  
   *A:* Merging individual masks via logical OR erases boundaries between touching nuclei, so dense clusters merge into single connected components. Extending to cell counting would require instance-aware targets (e.g., distance maps, boundary weights, or StarDist/watershed) plus `512×512`/tiled inference for `1024×1024` brightfield scans.
