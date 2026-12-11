# Cell Nucleus Foreground Segmentation in Microscopy Images: A Comparative Study of From-Scratch CNNs, Pretrained U-Net Encoders, and Contrast-Aware Training

**Course:** Deep Learning Project — Topic #12  
**Team Members (4):** Emir Erbil (Member 1) · Mehmet Furkan Can (Member 2) · Muhammed Yusuf Çakır (Member 3) · Taygan Tunç (Member 4)  
**Repository:** https://github.com/Hrjdev/DeepL-NucleusSegmentation  
**Trained Weights & Data Archive (Google Drive):** https://drive.google.com/drive/folders/1hqcaTyQDPZIcGhhddeh2s7TwocfNbRoD?usp=sharing (`weights.zip`, `data.7z`, `data-science-bowl-2018.zip`)  
**Dataset Source:** https://www.kaggle.com/competitions/data-science-bowl-2018/data  
**Framework & Hardware:** TensorFlow `2.21.0` / Keras `3.13.2` · Google Colab Pro (`NVIDIA L4` GPU) & Local Windows / macOS  

---

## Abstract

Automated segmentation of cell nuclei across heterogeneous microscopy modalities is a foundational step in quantitative bioimage analysis, yet varying illumination, staining protocols, foreground-to-background imbalance, and nuclear crowding pose substantial challenges to convolutional models. Using all **670** publicly labeled training images from the **Kaggle Data Science Bowl 2018** (`stage1_train`), we reformulated multi-instance nucleus annotations into a **binary semantic foreground segmentation** task (`(256, 256, 3)` RGB input $\rightarrow$ `(256, 256, 1)` foreground mask) under a leakage-free, near-duplicate-aware, contrast-stratified `470 / 100 / 100` (`train / val / test`) partition.

We conducted 17 controlled training runs comparing: (1) a **Simple Convolutional Encoder-Decoder** (no skip connections) against a **Basic U-Net** (with skip connections); (2) three ImageNet-pretrained encoders (**ResNet50**, **MobileNetV2**, **DenseNet121**) inside a shared U-Net decoder under a two-stage protocol (**Stage 1 Frozen Encoder** vs. **Stage 2 Selective Fine-Tuning** with frozen `BatchNormalization`); (3) four segmentation losses (**BCE**, **Soft Dice**, **BCE+Dice**, **Focal+Dice**); and (4) three augmentation regimes (**None**, **Geometric**, **Geometric + Contrast/Photometric**) analyzed across six microscopy contrast subgroups.

All final models were evaluated once on the held-out `test` split (`n=100`) on a single **NVIDIA L4** GPU at a validation-locked threshold of `0.5`. Adding skip connections in `Basic U-Net` improved held-out Test Dice over `Simple Encoder-Decoder` from **`0.8882`** to **`0.9015`** (`+0.0133` Dice; `IoU: 0.8068 -> 0.8292`). Replacing BCE with `Focal+Dice` mitigated extreme foreground imbalance (`13.41%` FG), raising `bright_gray` validation Dice from `0.4762` to `0.7212` (`+0.2450`). Finally, Stage 2 fine-tuned **`MobileNetV2-UNet`** (`6.86M` parameters, `75.61 MB`, fewer parameters than both scratch baselines) achieved the strongest overall generalization: **`MobileNetV2-UNet (BCE+Dice, Geometric)`** ranked #1 in Test Mean Dice (**`0.9138 ± 0.0586`**) and Test Mean IoU (**`0.8462 ± 0.0920`**), while **`MobileNetV2-UNet (Focal+Dice, None)`** led Global Micro Dice (**`0.9164`**), Micro IoU (**`0.8457`**), and the challenging `bright_gray` brightfield subgroup (**`0.8038`**, `+0.1910` over `Simple Encoder-Decoder`).

---

## 1. Introduction & Project Objective

Cell nucleus detection and delineation underpin cell counting, morphological profiling, and histopathology workflows. In real laboratory imaging, however, microscopy images span distinct visual domains—from low-signal dark-field fluorescence to pink/purple hematoxylin and eosin (H&E) tissue stains and pale brightfield scans with tiny scattered nuclei.

Following the Topic #12 problem definition:
- **Task Formulation:** **Binary Semantic Foreground Segmentation**. All individual nucleus instance masks provided per image are merged into a single foreground class (`1`) versus background (`0`).
- **Model Input & Output:** Each image is resized to `(256, 256, 3)` RGB (`float32`, model-specific normalization) and mapped to a dense pixel-probability map `(256, 256, 1)` via a `sigmoid` output layer, binarized at decision threshold $\tau = 0.5$.
- **Scope Clarification:** Because individual instance masks are combined into one foreground mask, this study targets semantic foreground/background separation rather than instance-level splitting of touching nuclei.

---

## 2. Dataset & Exploratory Data Analysis (EDA)

We audited all publicly labeled training samples in `stage1_train` via [`src/data_prep.py`](../src/data_prep.py) and [`src/eda_visuals.py`](../src/eda_visuals.py):

- **Source & Integrity (`data/metadata.csv`):** Exactly **670** microscopy images from Kaggle Data Science Bowl 2018 (`stage1_train`, https://www.kaggle.com/competitions/data-science-bowl-2018/data) with `0` missing images, `0` corrupted images, and `0` empty mask directories. Noticeably, Kaggle's `stage1_test` and `stage2_test` archives do not include ground-truth masks and were therefore excluded; all `train`, `val`, and `test` partitions are derived strictly from `stage1_train`.
- **Channel Format Finding:** All **670 / 670** raw images were encoded as **4-channel RGBA** PNGs. Alpha channels were stripped via `.convert("RGB")` to produce canonical 3-channel RGB images compatible with ImageNet-pretrained encoders.
- **Mask Merging & Density:** Each image contained between **1 and 375** individual nucleus masks (median **`27.0`**, mean **`43.97`**). All instance masks were merged via pixel-wise logical OR into strict binary `{0, 255}` PNGs (`{0.0, 1.0}` at training/evaluation time).
- **Spatial Resolution Heterogeneity:** Raw heights span `256` to `1040` px and widths span `256` to `1388` px, led by `(256x256)` (`334` images, `49.9%`), `(256x320)` (`112`), `(520x696)` (`92`), `(360x360)` (`91`), `(1024x1024)` (`16`), `(512x640)` (`13`), `(603x1272)` (`6`), `(260x347)` (`5`), and `(1040x1388)` (`1`).
- **Extreme Pixel-Level Class Imbalance:** Across the dataset, foreground pixels account for only **`13.41%`** (`13,899,809` pixels) versus **`86.59%`** background (`89,788,267` pixels). Per-image foreground ratio varies widely from **`0.03%`** (`0.0003`) to **`59.20%`** (`0.5920`), with median **`10.67%`**.
- **Modality & Contrast Regimes:** Intensity statistics reveal a clear bimodal split (`mean_intensity` median `13.78`; intensity standard deviation range `2.36–60.60`, median `14.72`), separating into three visual modalities (Figure 1 & Figure 2):
  1. **`dark_gray` (`546` images, `81.5%`):** Dark-background grayscale fluorescence (`mean_intensity <= 100`), partitioned further by contrast tertiles into `dark_low`, `dark_mid`, and `dark_high`.
  2. **`bright_color` (`108` images, `16.1%`):** Bright-background pink/purple H&E stained histology (`mean_intensity > 100`, RGB channel divergence present), split into `he_low` and `he_high`.
  3. **`bright_gray` (`16` images, `2.4%`):** High-resolution `(1024x1024)` grayscale brightfield images characterized by large pale cytoplasm bodies and sparse, tiny dark nuclei covering only `1.07%–2.64%` of pixels.

![Representative Microscopy Samples Across Modalities](figures/fig1_eda_representative_samples.png)
*Figure 1: Representative `stage1_train` RGB images, merged binary foreground masks, and ground-truth overlays across low-contrast fluorescence, H&E histology, bright-gray brightfield, and standard fluorescence (`report/figures/fig1_eda_representative_samples.png`).*

![Dataset Distributions](figures/fig2_eda_distributions.png)
*Figure 2: Distributions of per-image foreground pixel ratio, bimodal mean intensity, intensity standard deviation, and nucleus count across the 670 images (`report/figures/fig2_eda_distributions.png`).*

---

## 3. Data Partitioning & Preprocessing Pipeline

### 3.1 Leakage Prevention & Stratified Splitting (`src/split_data.py`)
To eliminate hidden data leakage before creating partitions:
1. **Near-Duplicate & Related-Sample Audit:** All 670 images underwent pairwise SHA-256 hashing, `16x16` difference-hash (dHash) similarity, and `32x32` zero-mean Pearson correlation checks (a pair is linked when `pearson >= 0.95` and `dhash_sim >= 0.92`). This identified a near-duplicate pair (`20b20ab04937...` vs. `cb4df20a83b2...`, `pearson = 0.9775`, `dhash_sim = 0.9492`) belonging to a **6-slice `603x1272` Drosophila embryo z-stack series**. All 6 related embryo slices were linked under a single `group_id` so the entire series stayed together in `train`.
2. **Group-Aware Stratified Split (`data/splits.csv`, `seed=42`):** Using the 6 modality/contrast strata (`dark_low`: `128/27/27`, `dark_mid`: `127/28/27`, `dark_high`: `128/27/27`, `he_low`: `38/8/8`, `he_high`: `38/8/8`, `bright_gray`: `11/2/3`), we locked **`470 train (70.1%)` / `100 val (14.9%)` / `100 test (14.9%)`** with **`0` `image_id` or `group_id` overlap**. All model development, ablations, and threshold selection used `val` exclusively; `test` remained quarantined until Day 6.

### 3.2 Preprocessing, Resizing Integrity & Normalization (`src/augmentations.py`, `src/dataset.py`)
- **Interpolation Integrity:** RGB images are resized to `256x256` with bilinear interpolation (`cv2.INTER_LINEAR`), whereas binary masks strictly use **nearest-neighbor (`cv2.INTER_NEAREST`)** so ground-truth mask values remain strictly binary (`{0, 255}` $\rightarrow$ `{0.0, 1.0}`) without blurred edge values.
- **Model-Matched Normalization:**
  - *From-Scratch Models (`scratch`):* Pixel intensities scaled to `[0, 1]` and standardized per channel using statistics computed **strictly on the `train` split** (`data/train_stats.json`: `mean_01 = [0.169488, 0.153721, 0.188004]`, `std_01 = [0.262862, 0.242197, 0.295517]`).
  - *Pretrained Encoders:* Raw `[0, 255]` `float32` RGB inputs are passed directly to `keras.applications.resnet50.preprocess_input`, `mobilenet_v2.preprocess_input`, and `densenet.preprocess_input` (never pre-divided by `255.0`).
- **Synchronized Augmentations (`Albumentations >= 2.0.0`, train-only):**
  - `none`: Deterministic `Resize(256, 256)` only.
  - `geometric`: Synchronized `HorizontalFlip(p=0.5)`, `VerticalFlip(p=0.5)`, `RandomRotate90(p=0.5)`, and `Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.5)`.
  - `contrast`: `geometric` stacked with photometric jitter: `RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6)`, `RandomGamma(gamma_limit=(75, 130), p=0.4)`, and `CLAHE(clip_limit=2.5, tile_grid_size=(8, 8), p=0.35)`.

![Preprocessed and Augmented Samples](figures/fig3_preprocessed_augmented_samples.png)
*Figure 3: Visual verification of synchronized geometric/contrast augmentations, nearest-neighbor mask alignment, and backbone normalization inversion (`report/figures/fig3_preprocessed_augmented_samples.png`).*

---

## 4. Methodology & Model Architectures

### 4.1 From-Scratch Baselines (`src/models_scratch.py`)
To isolate the effect of multi-scale skip connections requested in Topic #12, both scratch architectures share the exact same depth, `[32, 64, 128, 256]` encoder/decoder channel schedule, `512`-channel bottleneck with `SpatialDropout2D(0.1)`, double `3x3 Conv-BatchNorm(momentum=0.9)-ReLU` blocks, `2x2` `Conv2DTranspose` upsampling, and `1x1` `sigmoid` output head:
- **`Simple Convolutional Encoder-Decoder`** (`6,985,569` total / `6,979,681` trainable params): Sequential downsampling to `16x16x512` and upsampling without skip connections.
- **`Basic U-Net`** (`7,768,929` total / `7,763,041` trainable params): Concatenates encoder feature maps at `128x128`, `64x64`, `32x32`, and `16x16` scales with matching decoder stages.

### 4.2 Pretrained Encoders Within a Shared U-Net Decoder (`src/models_pretrained.py`)
We evaluated three ImageNet-pretrained CNN encoders integrated into an **identical randomly initialized (from-scratch) U-Net decoder** (`bridge_conv(512)` + `BatchNorm` + `SpatialDropout2D(0.1)`, decoder stages `(256, 128, 64, 32)` with skip connections at `16x16`, `32x32`, `64x64`, `128x128`, plus final `128->256` upsample). Note explicitly that **only the encoders are ImageNet-pretrained; the bridge and entire decoder are trained from scratch**. Moreover, ImageNet-1k natural scene pretraining has zero dataset overlap with Kaggle Data Science Bowl 2018 microscopy images.

| Architecture | Pretrained Source | Skip Layers (`128, 64, 32, 16`) | Bottleneck (`8x8`) | Total Params | Stage 1 Trainable | Stage 2 Trainable |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `resnet50_unet` | ImageNet (Encoder only) | `conv1_relu`, `conv2_block3_out`, `conv3_block4_out`, `conv4_block6_out` | `conv5_block3_out` | `30,043,553` | `6,452,769` | `23,637,537` |
| `mobilenetv2_unet` | ImageNet (Encoder only) | `block_1_expand_relu`, `block_3_expand_relu`, `block_6_expand_relu`, `block_13_expand_relu` | `out_relu` (1280-ch) | `6,864,481` | `4,603,425` | `6,382,561` |
| `densenet121_unet` | ImageNet (Encoder only) | `conv1_relu`, `pool2_relu`, `pool3_relu`, `pool4_relu` | `relu` | `12,969,057` | `5,928,481` | `8,783,393` |

### 4.3 Two-Stage Transfer Learning & BatchNorm Protocol
1. **Stage 1 (Frozen Encoder):** The entire pretrained encoder is frozen (`encoder.trainable = False`); only the bridge and scratch decoder train for up to `35` epochs with `Adam(lr=1e-3)` (`batch_size=16`, `seed=42`).
2. **Stage 2 (Selective Fine-Tuning):** The best Stage 1 `.keras` checkpoint (by `val_dice_metric`) is reloaded, and the top `30%` of encoder layers (by layer index) are unfrozen, excluding `BatchNormalization` (`37` unfrozen layers for `ResNet50`, `31` for `MobileNetV2`, `92` for `DenseNet121`), while **all encoder `BatchNormalization` layers remain intentionally frozen (`trainable=False`; `53` BN layers in ResNet50, `52` in MobileNetV2, `121` in DenseNet121, of which `16` / `16` / `37` lie inside the unfrozen top region)** to preserve stable ImageNet running statistics under small `batch_size=16` micro-batches. Fine-tuning uses `Adam(lr=1e-4)` for up to `30` epochs with `ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6)` and `EarlyStopping(patience=15)`.

### 4.4 Controlled Ablations (`src/losses.py`, `train.py`)
Holding architecture, split, seed (`42`), and optimizer schedule constant, we varied **one factor at a time**:
- **Loss Ablation (`basic_unet` + `geometric`):** (1) `bce` (pixel-wise Binary Cross-Entropy), (2) `dice` ($1 - \text{SoftDice}$), (3) `bce_dice` ($0.5\,\mathcal{L}_{\text{BCE}} + 0.5\,\mathcal{L}_{\text{Dice}}$), and (4) `focal_dice` ($0.5\,\mathcal{L}_{\text{Focal}}(\gamma=2.0) + 0.5\,\mathcal{L}_{\text{Dice}}$).
- **Contrast Augmentation Ablation (`basic_unet` + `focal_dice`):** `none` vs. `geometric` vs. `contrast`.
- **Combined Best Candidate:** `MobileNetV2-UNet` (Stage 1 $\rightarrow$ Stage 2) paired with the loss ablation winner (`focal_dice`) under `geometric` and `none`.

---

## 5. Experimental Results

> **Evaluation Transparency & Background Handling:** Because binary foreground pixels represent only `13.41%` of the dataset (`86.59%` background), Dice and IoU are computed **strictly on the foreground nucleus class**, excluding True Negative background pixels from both numerator and denominator so background dominance cannot artificially inflate performance. `train.py` (`experiments/experiment_log.csv`) logs per-batch Keras validation scores (`val_dice_metric`, `val_iou_metric` at `0.5`). All detailed benchmark tables below report exact standalone evaluation from `evaluate.py`: **Per-Image Mean ± Std** (macro average across images, our primary metric) alongside **Global Micro** (dataset-wide pixel-aggregated Dice/IoU), modality/contrast subgroup means, checkpoint disk size, and single **NVIDIA L4** `batch_size=1` latency after `warmup=10`.

### 5.1 Day 2 Sanity Check & Day 3–4 Frozen vs. Fine-Tuned Validation Progression
Before full training, an 8-image 1-batch overfit check (`50` epochs, `bce_dice`, `lr=1e-3`) confirmed optimization health (`Simple Enc-Dec: 0.8886 Dice / 0.8125 IoU`, `Basic U-Net: 0.9255 Dice / 0.8638 IoU`; Figure 4).

![Day 2 One-Batch Overfit Sanity Check](figures/fig4_day2_sanity_check.png)
*Figure 4: One-batch (8-image) overfit sanity check comparing `Simple Encoder-Decoder` and `Basic U-Net` loss/Dice curves and qualitative mask reconstructions (`report/figures/fig4_day2_sanity_check.png`).*

Across full training on all 470 training images (`bce_dice + geometric`):
- `Simple Enc-Dec` (`60` ep) $\rightarrow$ `val_dice = 0.9007`, `val_iou = 0.8252` (`evaluate.py`: `0.8999 ± 0.0671`).
- `Basic U-Net` (`47` ep, early stop at best `32`) $\rightarrow$ `val_dice = 0.9166`, `val_iou = 0.8505` (`evaluate.py`: `0.9150 ± 0.0572`).
- Stage 1 Frozen $\rightarrow$ Stage 2 Fine-Tuned (`experiment_log.csv`):
  - `ResNet50-UNet`: `0.9217 -> 0.9225` (`val_iou: 0.8586 -> 0.8599`, `best_epoch 24/30`).
  - `MobileNetV2-UNet`: `0.9220 -> 0.9226` (`val_iou: 0.8589 -> 0.8599`, `best_epoch 7/22`).
  - `DenseNet121-UNet`: `0.9213 -> 0.9221` (`val_iou: 0.8579 -> 0.8593`, `best_epoch 9/24`).

![Architecture Validation Curves](figures/fig5_architecture_val_curves.png)
*Figure 5: Validation loss and Dice trajectories under identical `bce_dice + geometric` settings comparing from-scratch models against Stage 2 fine-tuned pretrained U-Nets (`report/figures/fig5_architecture_val_curves.png`).*

### 5.2 Loss Function & Contrast Augmentation Ablations (`val`, `n=100`, `th=0.5`)

| Ablation Group | Model / Variant | Mean Dice ± Std | Mean IoU | Micro Dice | `dark_gray` (82) | `bright_color` (16) | `bright_gray` (2) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Loss** (`geo`) | `basic_unet + bce` | `0.9063 ± 0.0812` | `0.8369` | `0.9087` | `0.9245` | `0.8668` | `0.4762` |
| **Loss** (`geo`) | `basic_unet + bce_dice` | `0.9150 ± 0.0572` | `0.8480` | `0.9121` | `0.9282` | `0.8742` | `0.6961` |
| **Loss** (`geo`) | `basic_unet + dice` | `0.9158 ± 0.0582` | `0.8496` | `0.9121` | `0.9289` | `0.8743` | `0.7099` |
| **Loss** (`geo`) | **`basic_unet + focal_dice`** | **`0.9163 ± 0.0566`** | **`0.8503`** | **`0.9134`** | **`0.9294`** | `0.8736` | **`0.7212`** |
| **Aug** (`focal_dice`) | **`basic_unet + none`** | **`0.9206 ± 0.0574`** | **`0.8578`** | **`0.9199`** | **`0.9334`** | `0.8762` (`±0.0600`) | **`0.7518`** |
| **Aug** (`focal_dice`) | `basic_unet + geometric` | `0.9163 ± 0.0566` | `0.8503` | `0.9134` | `0.9294` | `0.8736` (`±0.0516`) | `0.7212` |
| **Aug** (`focal_dice`) | `basic_unet + contrast` | `0.9133 ± 0.0576` | `0.8453` | `0.9107` | `0.9253` | **`0.8795` (`±0.0441`)** | `0.6916` |
| **Combined** | `MobileNetV2 S2 + focal_dice + geo` | `0.9206 ± 0.0513` | `0.8568` | `0.9191` | `0.9307` | **`0.8916`** | `0.7378` |
| **Combined** | **`MobileNetV2 S2 + focal_dice + none`** | **`0.9240 ± 0.0508`** | **`0.8626`** | **`0.9250`** | **`0.9346`** | `0.8872` | **`0.7808`** |

Key ablation findings:
1. **Why `Focal+Dice` Wins:** Pure `bce` fails severely on sparse `bright_gray` brightfield nuclei (`0.4762` Dice, high variance `±0.0812`) due to background pixel dominance (`86.59%`). Adding Soft Dice lifts `bright_gray` by `+0.22` (`0.6961`), and replacing BCE with Focal Cross-Entropy ($\gamma=2.0$) pushes `bright_gray` to **`0.7212`** (`+0.2450` over `bce`) with the lowest variance (`±0.0566`).
2. **Modality-Specific Impact of Contrast Augmentation:** Globally on `val`, `none` (`0.9206`) outperformed `geometric` (`0.9163`) and `contrast` (`0.9133`). However, modality breakdown explains why: `contrast` achieved the **best `bright_color` (H&E histology) score (`0.8795`) and lowest H&E std (`±0.0441` vs. `±0.0600` for `none`)**, stabilizing stain color variance, whereas heavy brightness/gamma/CLAHE perturbations slowed early convergence (Figure 6) and hurt `dark_gray` (`82%` of dataset) and inverse-polarity `bright_gray`.
3. **Validation Threshold Sweep (`MobileNetV2 S2 + focal_dice + none`):** Sweeping $\tau \in \{0.4, 0.5, 0.6\}$ on `val` confirmed $\tau = 0.5$ (`Mean Dice = 0.9240`, `IoU = 0.8626`, `Micro Dice = 0.9250`) slightly outperformed `0.4` (`0.9239` / `0.8624`) and `0.6` (`0.9226` / `0.8605`). Thus $\tau = 0.5$ was locked prior to test evaluation.

![Augmentation and Best Improved Validation Curves](figures/fig6_focal_aug_val_curves.png)
*Figure 6: Validation trajectories under `Focal+Dice` comparing `none`, `geometric`, and `contrast` on `Basic U-Net` alongside `MobileNetV2 Stage 2 (none)`. Heavy photometric jitter induces strong early training oscillations (`contrast`, green) before stabilizing (`report/figures/fig6_focal_aug_val_curves.png`).*

### 5.3 Final Held-Out Test Comparison (`test`, `n=100`, Single NVIDIA L4 GPU, `th=0.5`)

| Model Architecture | Pretrained Weights | Strategy / Variant | Params (M) | Size (MB) | L4 Latency (`bs=1`) | Val Mean Dice | Test Mean Dice ± Std | Test Mean IoU ± Std | Test Micro Dice / IoU | `dark_gray` (81) | `bright_color` (16) | `bright_gray` (3) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Simple Conv Enc-Dec` | None (Scratch) | Scratch (`bce_dice`, `geo`) | `6.99M` | `80.17` | **`61.31 ms`** | `0.8999` | `0.8882 ± 0.0787` | `0.8068 ± 0.1126` | `0.8931 / 0.8069` | `0.9041` | `0.8594` | `0.6128` |
| `Basic U-Net` | None (Scratch) | Scratch (`bce_dice`, `geo`) | `7.77M` | `89.14` | `63.62 ms` | `0.9150` | `0.9015 ± 0.0813` | `0.8292 ± 0.1167` | `0.9050 / 0.8264` | `0.9196` | `0.8528` | `0.6710` |
| `Basic U-Net` | None (Scratch) | Scratch (`focal_dice`, `none`) | `7.77M` | `89.14` | `63.66 ms` | `0.9206` | `0.9070 ± 0.0835` | `0.8387 ± 0.1185` | `0.9121 / 0.8384` | `0.9232` | `0.8534` | `0.7560` |
| `Basic U-Net` | None (Scratch) | Scratch (`focal_dice`, `contrast`) | `7.77M` | `89.14` | `63.98 ms` | `0.9133` | `0.9021 ± 0.0797` | `0.8298 ± 0.1131` | `0.9041 / 0.8249` | `0.9200` | `0.8540` | `0.6748` |
| `ResNet50-UNet` | ImageNet (Enc only) | Stage 2 FT (`bce_dice`, `geo`) | `30.04M` | `295.76` | `278.05 ms` | `0.9212` | `0.9108 ± 0.0610` | `0.8415 ± 0.0967` | `0.9131 / 0.8400` | `0.9229` | `0.8778` | `0.7599` |
| `DenseNet121-UNet` | ImageNet (Enc only) | Stage 2 FT (`bce_dice`, `geo`) | `12.97M` | `118.11` | `500.88 ms` | `0.9209` | `0.9121 ± 0.0610` | `0.8437 ± 0.0952` | `0.9153 / 0.8438` | `0.9235` | **`0.8872`** | `0.7368` |
| **`MobileNetV2-UNet`** | ImageNet (Enc only) | **Stage 2 FT (`bce_dice`, `geo`)** | **`6.86M`** | **`75.61`** | `189.68 ms` | `0.9218` | **`0.9138 ± 0.0586`** | **`0.8462 ± 0.0920`** | `0.9144 / 0.8422` | **`0.9258`** | `0.8819` | `0.7605` |
| **`MobileNetV2-UNet`** | ImageNet (Enc only) | **Stage 2 FT (`focal_dice`, `none`)** | **`6.86M`** | **`75.61`** | `189.52 ms` | **`0.9240`** | `0.9128 ± 0.0582` | `0.8446 ± 0.0937` | **`0.9164 / 0.8457`** | `0.9248` | `0.8728` | **`0.8038`** |

![Test Performance Across Contrast Subgroups](figures/fig7_test_contrast_subgroups.png)
*Figure 7: Held-out test Mean Dice across all 6 contrast/modality strata (`dark_low`, `dark_mid`, `dark_high`, `he_low`, `he_high`, `bright_gray`), highlighting major transfer-learning gains in `bright_gray` and `he_*` (`report/figures/fig7_test_contrast_subgroups.png`).*

**Critical Generalization Finding (Val vs. Test):**
- On `val`, `MobileNetV2 Stage 2 (focal_dice, none)` ranked #1 (`0.9240`). On unseen `test`, **`MobileNetV2 Stage 2 (bce_dice, geometric)`** edged ahead on Per-Image Mean Dice (**`0.9138`** vs. `0.9128`) and Mean IoU (**`0.8462`** vs. `0.8446`) because geometric augmentation improved generalization on scarce `he_low` H&E histology samples (`0.8565` vs. `0.8448`, while `DenseNet121 geo` reached `0.8643`).
- Meanwhile, **`MobileNetV2 Stage 2 (focal_dice, none)`** achieved the **highest Test Global Micro Dice (`0.9164`) / Micro IoU (`0.8457`)**, lowest image-to-image standard deviation (`±0.0582`), and **`0.8038` Dice on `bright_gray`**—nearly `+0.20` Dice above `Simple Encoder-Decoder` (`0.6128`).
- Across all architectures, Stage 2 transfer learning cut per-image Dice standard deviation sharply from `0.079–0.084` (scratch) down to **`0.058–0.061`** while `MobileNetV2-UNet` required **4.4× fewer parameters** (`6.86M`) than `ResNet50-UNet` (`30.04M`) and fewer even than `Simple Encoder-Decoder` (`6.99M`). Notably, scratch U-Net runs fastest per single image (`63.62 ms/img`) due to fewer sequential layers/kernel launches than depthwise (`189.5 ms`) or dense-concatenation blocks (`500.9 ms`) at `batch_size=1`.

---

## 6. Qualitative Results & Error Analysis

Using `src/visualize.py`, we extracted Best-5 and Worst-5 test predictions (Original RGB, Ground Truth, Binary Prediction, and pixel-level TP/FP/FN error maps) for `MobileNetV2-UNet (focal_dice, none)` and baseline `Simple Encoder-Decoder`:

![Best 5 Test Predictions MobileNetV2](figures/error_analysis_mobilenetv2_unet_stage2_finetune_focal_dice_none_test_best5.png)
*Figure 8: Top-5 held-out test predictions for `MobileNetV2-UNet (focal_dice, none)` (`Dice = 0.977–0.986`, `IoU = 0.955–0.973`), showing accurate delineation across both sparse and densely packed fluorescence fields (`report/figures/error_analysis_mobilenetv2_unet_stage2_finetune_focal_dice_none_test_best5.png`).*

![Worst 5 Test Predictions MobileNetV2](figures/error_analysis_mobilenetv2_unet_stage2_finetune_focal_dice_none_test_worst5.png)
*Figure 9: Bottom-5 held-out test predictions for `MobileNetV2-UNet (focal_dice, none)` (`Dice = 0.694–0.797`), exposing domain-specific failure modes (`report/figures/error_analysis_mobilenetv2_unet_stage2_finetune_focal_dice_none_test_worst5.png`).*

![Worst 5 Test Predictions Simple Enc-Dec](figures/error_analysis_simple_encoder_decoder_scratch_bce_dice_geometric_test_worst5.png)
*Figure 10: Bottom-5 held-out test predictions for `Simple Encoder-Decoder` (`Dice = 0.537–0.705`), demonstrating severe loss of tiny `bright_gray` nuclei without skip connections (`report/figures/error_analysis_simple_encoder_decoder_scratch_bce_dice_geometric_test_worst5.png`).*

**Identified Failure Taxonomy:**
1. **Defocused / Faint-Contrast Tissue Margins (`74a77855..`, `he_low`, `Dice=0.694`):** Out-of-focus purple H&E nuclei near blurred tissue borders lose chromatin contrast against stained stroma, producing localized **False Negatives (blue)** (`Simple Enc-Dec` dropped to `0.551` with large red background FPs on this same sample).
2. **Ultra-Small Nuclei at `1024->256` Downscaling (`7f38855..`, `bright_gray`, `Dice=0.733`):** Resizing `1024x1024` brightfield scans down 16× in area shrinks tiny nuclei to only a few pixels while leaving dark cytoplasmic granules intact, generating small red FPs and occasional missed specks (`Simple Enc-Dec` collapsed to `0.537` here; skip connections in U-Net + Focal-Dice recovered `+0.196` Dice).
3. **Fluorescence Optical Halo Over-Segmentation (`bb481eae..` `Dice=0.782`, `23830dde..` `Dice=0.794`):** Blurred out-of-focus fluorescent nuclei exhibit bright surrounding glow halos that cross the `0.5` probability boundary, yielding concentric **Red FP rings** and merged neighboring masks.
4. **Weakly Stained Chromatin (`01d44a26..`, `he_low`, `Dice=0.797`):** Pale interior H&E nuclear regions yield partial blue FNs where nuclear intensity approaches stromal tissue background.

---

## 7. Demonstration & Reproducibility

- **Live Gradio 6.x Demo (`app.py`):** Loads saved `.keras` checkpoints directly from `weights/` (prioritizing Stage 2 models, with an Otsu fallback if `weights/` is empty), handles RGB/RGBA/Grayscale uploads of arbitrary resolution, applies the checkpoint-matched normalization automatically (`infer_norm_mode`), renders contoured overlay masks alongside connected foreground coverage statistics, and ships 4 unseen `test` images in `demo_samples/` spanning high/low-contrast fluorescence, H&E histology, and brightfield gray.
- **Reproducibility Package & Model Weights Download:** Fixed random seed (`42`), version-bounded dependencies (`requirements.txt`), immutable split table (`data/splits.csv`), train-only statistics (`data/train_stats.json`), centralized experiment ledger (`experiments/experiment_log.csv` with all 17 runs), per-epoch CSV/PNG training curves (`experiments/curves/`), and exact `val`/`test` evaluation JSONs (`experiments/eval_val/`, `experiments/eval_test/`). All trained `.keras` weights and dataset archives are publicly downloadable from Google Drive: https://drive.google.com/drive/folders/1hqcaTyQDPZIcGhhddeh2s7TwocfNbRoD?usp=sharing (`weights.zip`, `data.7z`, `data-science-bowl-2018.zip`).

---

## 8. Limitations & Conclusion

- **Limitations:**
  1. **Instance Boundary Loss:** Merging individual instance masks into a single binary foreground mask discards touching-nuclei separation boundaries; adjacent nuclei merge into single connected blobs in dense clusters (visible in Figures 8–9). Distance-transform, boundary-weighted losses, or watershed/StarDist post-processing would be required for cell counting.
  2. **Resolution Downscaling (`1024 -> 256`):** Fixed `256x256` resizing discards sub-pixel spatial cues on large `1024x1024` `bright_gray` images (`mean_fg < 2.7%`). Patch-based tiled inference or `512x512` input resolution would directly address those remaining errors.
  3. **Intensity-Polarity Sensitivity:** Pretrained models boosted `bright_color` H&E significantly (`0.8528 -> 0.8872` on `test`), while heavy global brightness/gamma/CLAHE (`contrast` aug) degraded overall scores on dominant `dark_gray` fluorescence even though it stabilized scratch H&E performance—showing that modality-conditional augmentation is preferable to uniform photometric distortion.
- **Conclusion:** Skip connections (`Simple Enc-Dec 0.8882 -> Basic U-Net 0.9015`), imbalance-aware `Focal+Dice` optimization, and selective Stage 2 transfer learning with frozen `BatchNormalization` form a principled, compact solution. **`MobileNetV2-UNet`** (`6.86M` params, `75.61 MB`) delivered top held-out test performance (`0.9138` Mean Dice / `0.8462` IoU with `BCE+Dice + Geometric`, and `0.9164` Micro Dice / `0.8038` `bright_gray` Dice with `Focal+Dice + None`) while remaining smaller than scratch CNN baselines.

---

## 9. Individual Contribution Matrix

*(All 4 members contributed directly to codebase implementation, model runs, and analysis.)*

| Team Member (Role) | Primary Ownership (Lead) | Support Role | Key Verified Deliverables |
| :--- | :--- | :--- | :--- |
| **Emir Erbil** *(Member 1)* | Dataset EDA, binary mask merging, leakage-free splitting, **Contrast Augmentation Ablation** | Loss ablation review & Report Sec 1–3 | `src/data_prep.py`, `src/eda_visuals.py`, `src/split_data.py`, `src/augmentations.py`, `focal_dice` vs `none`/`contrast` runs (`exp 11–12`), Figs 1–3 |
| **Mehmet Furkan Can** *(Member 2)* | **From-Scratch Baselines** (`Simple Enc-Dec` vs. `Basic U-Net`), **Loss Function Ablation**, metrics/losses | Data pipeline checks & Report Sec 4.1, 5.1 | `src/metrics.py`, `src/losses.py`, `src/models_scratch.py`, `src/sanity_check.py`, Day 3–4 scratch & loss runs (`exp 0–1, 8–10`), Fig 4 |
| **Muhammed Yusuf Çakır** *(Member 3)* | **3 Pretrained CNN U-Nets** (`ResNet50`, `MobileNetV2`, `DenseNet121`), Stage 1/2 transfer learning & Best Improved runs | Colab L4 runner & Report Sec 4.2–4.3, 5.2 | `src/models_pretrained.py`, `src/verify_backbones.py`, `train.py`, Stage 1/2 + `MobileNetV2 + focal_dice` runs (`exp 2–7, 13–16`) |
| **Taygan Tunç** *(Member 4)* | Same-hardware **NVIDIA L4 Benchmark**, **Error Analysis Visualizations**, **Gradio Demo**, Final Report & Slides integration | Fresh-clone verification & all QA | `evaluate.py`, `src/visualize.py`, `app.py`, `notebooks/02_colab_training.ipynb`, `experiments/eval_val/` & `experiments/eval_test/`, Figs 5–10, Final Report |

---

## 10. References & Acknowledgements

1. Caicedo, J. C., Goodman, A., Karhohs, K. W., et al. (2019). *Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl*. Nature Methods, 16(12), 1247–1253. Dataset source: https://www.kaggle.com/competitions/data-science-bowl-2018/data (`stage1_train`).
2. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition* (`ResNet50`). CVPR.
4. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
5. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). *Densely Connected Convolutional Networks* (`DenseNet121`). CVPR.
6. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollar, P. (2017). *Focal Loss for Dense Object Detection*; Milletari, F., Navab, N., & Ahmadi, S.-A. (2016). *V-Net: Dice Loss*.
7. Software Stack: TensorFlow `2.21.0`, Keras `3.13.2` (with ImageNet pretrained backbone weights), Albumentations `>=2.0`, OpenCV, Gradio `>=6.0`.
