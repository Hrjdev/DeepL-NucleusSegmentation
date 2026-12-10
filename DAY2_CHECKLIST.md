# Gün 2 — Adım Adım Uygulama Rehberi ve Kontrol Listesi (Checklist)

> **Durum:** Tamamlandı (Arşiv / Çalışma Notu). Nihai proje sonuçları ve İngilizce final raporu için [report/final_report.md](report/final_report.md) ve [PROJECT_STATUS.md](PROJECT_STATUS.md) dosyalarına bakın.

> **Hedef:** Veri bölmesini (`splits.csv`) sızıntısız şekilde kalıcı olarak kilitlemek, görüntü + maske senkron preprocessing/augmentation pipeline'ını (`src/dataset.py`, `src/augmentations.py`) kurup görsel olarak doğrulamak, 3 pretrained U-Net mimarisini (`src/models_pretrained.py`) hazırlamak, 5 modelin tamamında (`2 scratch + 3 pretrained`) sanity check / smoke test çalıştırmak ve `evaluate.py` + `app.py` (Gradio) iskeletini ayağa kaldırmak.  
> **Kritik Gün 2 Kuralı:** Gün 2 sonunda kilitlenen `data/splits.csv` dosyası proje sonuna kadar **değiştirilmez** ve `test` bölmesine **6. güne kadar kesinlikle dokunulmaz**.

---

## Başlangıç (Tüm Ekip — 10 dk)
- [ ] Gün 1 (`feat/data-prep`) PR'ını `main` branch'ine merge et (veya güncel halini tüm ekip kendi branch'ine `git pull origin main` ile çeksin).
- [ ] Gün 1 audit bulgularını hatırla (bugünkü kodları doğrudan etkileyen 3 gerçek):
  1. Veri seti **3 görsel modaliteden** oluşuyor: `dark_gray` (**546**), `bright_color / H&E` (**108**), `bright_gray / 1024×1024 seyrek çekirdek` (**16**).
  2. `MobileNetV2` bottleneck katmanı **`out_relu`** `(8, 8, 1280)` olacak (`block_16_project` değil).
  3. Ortamda **`TF 2.21.0` / `Keras 3.13.2`**, **`albumentations 2.0.8`** ve **`gradio 6.33.0`** kurulu — yeni API kurallarını kullanacağız.

---

## Bölüm 1: Üye 1 (Lead) & Üye 2 (Support) — Sızıntısız Stratified Split (`src/split_data.py`)

### 1.1 Near-Duplicate / İlişkili Görüntü Kontrolü (Adım 4)
Hocanın kılavuzu (Adım 4): *"Keep related samples together: data from the same patient, object, source image, or signal recording must not cross partitions."*
- [ ] `src/split_data.py` içinde `data/processed/images/` altındaki **670** görüntünün tamamı için iki aşamalı yakın-benzerlik kontrolü yaz:
  1. **Perceptual / Difference Hash (`dHash`, `8×8` veya `16×16`):** Her görüntüyü grayscale + küçük boyuta indirgeyip ikili hash çıkar; Hamming mesafesi çok düşük olan (örn. kırpılmış/hafif kaydırılmış/çok yakın) çiftleri yakala.
  2. **Normalize Küçük Patch Kosinüs Benzerliği (`32×32` grayscale + L2 normalize):** Çok yüksek benzerlik (örn. `cosine >= 0.99`) gösteren çiftler varsa kontrol edip görsel olarak incele.
- [ ] Tespit edilen yakın-benzerlik kümelerine aynı **`group_id`** değerini ata (benzerlik yoksa her görüntü kendi tekil `group_id`'sini alır).

### 1.2 3 Modaliteli + Kontrast Tabakalı (Stratified) 70 / 15 / 15 Bölme
- [ ] `data/metadata.csv` içindeki her görüntü için `stratify_label` üret:
  - `modality`:
    - `dark_gray` (`mean_intensity <= 100` ve `color_diff < 1.0`) $\rightarrow$ `std_intensity` medyanına veya 3 çeyreğine göre **`dark_low`**, **`dark_mid`**, **`dark_high`** olarak alt kontrast gruplarına ayır (toplam 546 görüntü).
    - `bright_color` (`mean_intensity > 100` ve `color_diff >= 1.0`, 108 görüntü) $\rightarrow$ `std_intensity` medyanına göre **`he_low`**, **`he_high`**.
    - `bright_gray` (`mean_intensity > 100` ve `color_diff < 1.0`, 16 görüntü) $\rightarrow$ tek grup **`bright_gray`** (sayısı 16 olduğu için ~11 train / ~2–3 val / ~2–3 test olarak adil dağılması kritik!).
- [ ] `sklearn.model_selection.StratifiedGroupKFold` (veya grup-korumalı stratified bölme, `seed=42`) ile yaklaşık **70% `train` (~469) / 15% `val` (~100) / 15% `test` (~101)** bölmesini üret.
- [ ] Çıktıyı `data/splits.csv` olarak kaydet (sütunlar: `image_id, split, modality, contrast_group, stratify_label, group_id, height, width, num_nuclei, fg_ratio, mean_intensity, std_intensity, color_diff`).
- [ ] **Zorunlu Sızıntı & Dağılım Doğrulaması (`assert`):**
  1. `train`, `val`, `test` arasında **0 ortak `image_id`** ve **0 ortak `group_id`** olduğunu doğrula.
  2. Her bölümde (`train / val / test`) tüm 6 `stratify_label` sınıfının (~%70 / %15 / %15) temsil edildiğini tabloyla ekrana yazdır.
  3. **Bu adımdan sonra `data/splits.csv` dosyası KİLİTLENİR ve GitHub'a commit'lenir.**

### 1.3 Yalnızca `train` Setinden İstatistik Hesabı (`data/train_stats.json`) (Adım 5)
Hocanın kılavuzu (Adım 5): *"Estimate dataset-level preprocessing statistics from training data only."*
- [ ] Yalnızca `split == "train"` olan görüntüleri `256×256` RGB'ye resize edip `[0, 1]` ölçeğinde **kanal bazlı ortalama (`mean`) ve standart sapma (`std`)** hesapla.
- [ ] Sonucu `data/train_stats.json` dosyasına yaz (`{"img_size": 256, "mean_01": [...], "std_01": [...], "num_train_samples": ...}`).
- [ ] **Kural:** `val` ve `test` verisi bu hesaba **kesinlikle girmez**!

---

## Bölüm 2: Üye 1 (Lead) & Üye 3 (Support) — Senkron Augmentation & `tf.data` Pipeline (`src/augmentations.py`, `src/dataset.py`)

### 2.1 `src/augmentations.py` (Albumentations 2.x Uyumlu)
- [ ] `get_resize_transform(img_size=256)`:
  - Görüntü için `cv2.INTER_LINEAR`, maske için **kesinlikle `cv2.INTER_NEAREST`**.
- [ ] `get_train_transforms(img_size=256, aug_mode="geometric")`:
  - `aug_mode == "none"`: Sadece resize.
  - `aug_mode == "geometric"`: Senkron (image + mask birlikte) `HorizontalFlip(p=0.5)`, `VerticalFlip(p=0.5)`, `RandomRotate90(p=0.5)`, hafif `Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15), interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST, border_mode=cv2.BORDER_REFLECT_101, p=0.5)`.
  - `aug_mode == "contrast"` (Gün 5 ablation için şimdiden hazırla, bugün sadece test et): Yukarıdakilere ek olarak `RandomBrightnessContrast`, `RandomGamma`, `CLAHE` veya hafif `GaussianBlur` *(not: `train` aşamasında görüntüye uygulanır, maskeye dokunulmaz!)*.
- [ ] `get_val_transforms(img_size=256)`: Sadece `Resize` (**augmentation YOK!**).

### 2.2 `src/dataset.py` (Backbone-Aware Normalizasyon + `tf.data`)
- [ ] Tek bir `normalize_image(img_uint8, normalization_mode, train_stats)` fonksiyonu yaz:
  - `"scratch"`: `(img_float32 / 255.0 - train_mean) / train_std` *(veya `[0, 1]` — seçtiğini `config.yaml`'da sabitle, öneri: train-only `zscore` veya `[0, 1]`; `zscore` Adım 5'i birebir kanıtlar!)*.
  - `"ResNet50"`: `keras.applications.resnet50.preprocess_input(img_float32)` (`[0, 255]` RGB alır!).
  - `"MobileNetV2"`: `keras.applications.mobilenet_v2.preprocess_input(img_float32)` (`[0, 255]` RGB alır!).
  - `"DenseNet121"`: `keras.applications.densenet.preprocess_input(img_float32)` (`[0, 255]` RGB alır!).
- [ ] Maske son işlemi: `(mask > 0.5).astype(np.float32)` ve kanal boyutu ekle $\rightarrow$ `(256, 256, 1)`, değerler kesinlikle `{0.0, 1.0}`.
- [ ] `build_tf_dataset(split, backbone_or_mode="scratch", aug_mode="geometric", batch_size=16, shuffle=True, seed=42)` fonksiyonunu yaz:
  - Çıktı tensör şekilleri: `image=(B, 256, 256, 3)` `float32`, `mask=(B, 256, 256, 1)` `float32`.
- [ ] **Görsel Doğrulama (Adım 5 Zorunluluğu):**
  - `train` batch'inden 4–6 augmented örneği ters-normalizasyonla çizdirip `report/figures/fig3_preprocessed_augmented_samples.png` olarak kaydet; görüntü ile maskenin flip/rotate sonrası hâlâ milimetrik hizalı ve maske değerlerinin yalnızca `{0, 1}` olduğunu doğrula.

---

## Bölüm 3: Üye 3 (Lead) & Üye 2 (Support) — 3 Pretrained U-Net Mimarisi (`src/models_pretrained.py`)

### 3.1 Ortak U-Net Decoder Çatısını Kur (Adım 7 & 8)
- [ ] `src/models_pretrained.py` içinde `build_pretrained_unet(backbone_name, input_shape=(256, 256, 3), encoder_trainable=False, decoder_filters=(256, 128, 64, 32), dropout_rate=0.1)` fonksiyonunu yaz:
  - **Desteklenen 3 Backbone (hepsi `weights="imagenet"`, `include_top=False`):**
    1. `ResNet50`: skips = `["conv1_relu", "conv2_block3_out", "conv3_block4_out", "conv4_block6_out"]`, bottleneck = `"conv5_block3_out"` (`8×8×2048`)
    2. `MobileNetV2`: skips = `["block_1_expand_relu", "block_3_expand_relu", "block_6_expand_relu", "block_13_expand_relu"]`, bottleneck = **`"out_relu"`** (`8×8×1280`)
    3. `DenseNet121`: skips = `["conv1_relu", "pool2_relu", "pool3_relu", "pool4_relu"]`, bottleneck = `"relu"` (`8×8×1024`)
  - **Ortak Decoder:** Bottleneck üzerine `Conv2D(512)` köprü (veya doğrudan `Conv2DTranspose` + `Concatenate(skip)`), 4 decoder bloğu (`256 -> 128 -> 64 -> 32`), ardından son `128×128 -> 256×256` upsample bloğu (`Conv2DTranspose(32, 2, strides=2) -> ConvBlock(32)`) ve `Conv2D(1, 1, activation="sigmoid", name="mask_output")`.
  - **Önemli Kontrol:** Encoder'ı `keras.Model(inputs=base.input, outputs=[*skip_outputs, bottleneck_output], name=f"{backbone_name}_encoder")` olarak sar ki Stage 1'de `encoder.trainable = False` tek satırda temizce çalışsın ve tüm katmanlar grafiğe bağlı kalsın!
- [ ] **Stage 2 Helper (Gün 4'e hazırlık):** `unfreeze_top_encoder_blocks(model, backbone_name, unfreeze_ratio=0.3, keep_bn_frozen=True)` fonksiyonunu yaz:
  - Son bloklardaki `Conv2D` vb. katmanları `trainable = True` yaparken **tüm `BatchNormalization` katmanlarını `trainable = False` tut** ve açılan/dondurulan katman sayısını + `trainable_params` sayısını yazdır.

### 3.2 Smoke Test (Her 3 Pretrained Model — Colab Pro veya Lokal)
- [ ] `python src/models_pretrained.py` çalıştırıldığında:
  - 3 modelin tamamı (`ResNet50-UNet`, `MobileNetV2-UNet`, `DenseNet121-UNet`) kurulup `(2, 256, 256, 3)` dummy girdiyle `(2, 256, 256, 1)` çıktısı versin.
  - Hem `Frozen` (`encoder_trainable=False`) hem `Fine-Tune` (`unfreeze_top_encoder_blocks`) durumundaki **Total / Trainable / Non-trainable** parametre sayıları ekrana yazılsın.
- [ ] Her 3 modelle gerçek `train` pipeline'ından 1 küçük batch (veya 1 kısa epoch) `fit()` çalıştırıp ileri-geri yayılımın (forward + backward pass) hatasız ve `NaN` olmadan aktığını doğrula.

---

## Bölüm 4: Üye 2 (Lead) — Scratch Modellerde 1-Batch Overfit Sanity Check (Adım 6)

> **Neden yapılır?** Gerçek 60–80 epoch eğitime başlamadan önce mimarilerin, loss'un, metriklerin ve maske etiketlerinin %100 doğru çalıştığını 1 dakikada kanıtlamak için.

- [ ] `src/sanity_check.py` scriptini yaz (ve Colab Pro L4'te çalıştır):
  - `train` setinden **sabit 8 görüntü** (1 mini-batch) seç (içinde hem floresan hem H&E örneği olsun).
  - Augmentation kapalı (`aug_mode="none"`), loss = `bce_dice_loss`, optimizer = `Adam(lr=1e-3)`.
  - `Simple Conv Encoder-Decoder` ve `Basic U-Net` modellerini bu 8 görüntü üzerinde **60–80 epoch** eğit.
- [ ] **Başarı Kriteri:**
  - Her iki modelde de loss düzenli düşmeli ve 8 örnek üzerindeki `Dice` skoru hızla yükselmeli (`Basic U-Net` > `0.85–0.90+`, `Simple Enc-Dec` skip bağlantısız olduğu için daha yavaş/biraz daha düşük kalabilir ama belirgin şekilde öğrenmeli!).
  - Tahmin maskesini orijinal ve GT maske ile yan yana çizdirip gerçekten çekirdekleri öğrendiğini gör.

---

## Bölüm 5: Üye 4 (Lead) — Değerlendirme Motoru (`evaluate.py`) & Gradio Demo İskeleti (`app.py`)

### 5.1 `evaluate.py` Altyapısını Kur
- [ ] Şu fonksiyonları içeren `evaluate.py` scriptini yaz:
  - Saved `.keras` modelini yükle (`src.metrics` ve `src.losses` import edilerek veya `compile=False` ile).
  - İstenen split (`val` — **6. güne kadar sadece `val`!**) üzerinde **görüntü başına** Dice ve IoU hesapla:
    - Genel ortalama ± std (`Mean Dice`, `Mean IoU`)
    - **Modalite / Kontrast alt gruplarına göre** kırılım (`dark_low`, `dark_mid`, `dark_high`, `he_low`, `he_high`, `bright_gray`)!
  - Aynı model için:
    - `Total Params`, `.keras` dosya boyutu (`MB`)
    - **Inference Time (ms/image):** `batch_size=1` ile 10 warm-up adımının ardından tüm değerlendirme görüntüleri üzerinde ortalama milisaniye/görüntü ölçümü (+ GPU adını logla).
- [ ] Gün 2 sanity-check'ten çıkan geçici bir `.keras` dosyasıyla `evaluate.py --split val` komutunun sorunsuz çalıştığını test et.

### 5.2 `app.py` (Gradio 6.x) Canlı Demo İskeletini Oluştur
- [ ] `demo_samples/` klasörüne `test` setinden değil, şimdilik `val` setinden (6. günde `test` görselleriyle güncellenmek üzere) 4 farklı kontrast rejiminden 4 örnek görsel kopyala.
- [ ] `app.py` dosyasını Gradio 6 uyumlu şekilde yaz:
  - Girdi: Görsel yükleme (`gr.Image(type="numpy")`) + `examples` olarak `demo_samples/` + Model seçici + Threshold slider (`0.1`–`0.9`, default `0.5`) + Overlay şeffaflık slider.
  - Eğer `weights/` altında `.keras` modeli yoksa bile **placeholder/Otsu veya boş dummy maske** ile arayüzün lokalde açılıp çalıştığını test et; model geldiğinde `.keras` yükleyip (önce `compile=False`, `train_stats.json` / `preprocess_input` ile birebir aynı ön-işlemeyi uygulayarak!) `Original RGB | Predicted Binary Mask | Overlay` çıktılarını yan yana göstersin.

---

## Bölüm 6: Gün 2 Bitiş Kontrolü (Definition of Done)

Gün 2'yi kapatmadan önce şu **6 maddenin tamamı** tamamlanmış olmalı:
- [ ] Near-duplicate kontrolü tamamlandı; **`data/splits.csv`** (`70/15/15`, 3 modalite + kontrast stratified, `0` sızıntı) üretildi, doğrulandı ve GitHub'a **commit'lenip kilitlendi**.
- [ ] Yalnızca `train` setinden **`data/train_stats.json`** hesaplandı.
- [ ] `src/augmentations.py` ve `src/dataset.py` hazır; görüntü bilinear + maske **`nearest-neighbor`** resize ve senkron augmentation görsel figürle ([fig3](file:///c:/Users/Emir/Desktop/DeepLearningProject/report/figures/fig3_preprocessed_augmented_samples.png)) doğrulandı.
- [ ] `src/models_pretrained.py` (`ResNet50`, `MobileNetV2` [`out_relu`], `DenseNet121`) hazır; 3 modelin tamamı smoke test'ten (forward + backward) geçti.
- [ ] `Simple Enc-Dec` ve `Basic U-Net` 1-batch (8 görüntü) overfit sanity check'ini başarıyla geçti.
- [ ] `evaluate.py` ve `app.py` (Gradio) iskeletleri çalışır durumda test edildi; tüm ekip branch'lerini push'ladı.

---

> **Nasıl İlerleyelim?**  
> İstersen **Bölüm 1 (`src/split_data.py`)** ile kendin başla, takıldığın yeri sor; istersen yine Gün 1'deki gibi aşama aşama birlikte yazıp Colab/lokal testlerini koşturalım!
