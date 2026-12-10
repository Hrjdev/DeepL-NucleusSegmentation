# Gün 1 — Adım Adım Uygulama Rehberi ve Kontrol Listesi (Checklist)

> **Durum:** Tamamlandı (Arşiv / Çalışma Notu). Nihai proje sonuçları ve İngilizce final raporu için [report/final_report.md](report/final_report.md) ve [PROJECT_STATUS.md](PROJECT_STATUS.md) dosyalarına bakın.

> **Amaç:** Proje altyapısını kurmak, GitHub + Colab Pro + Lokal (Windows / MacBook Pro M5) hibrit düzenini kilitlemek, Data Science Bowl 2018 (`stage1_train`) verisini inceleyip tekil çekirdek maskelerini birleştirmek ve Gün 2'deki model/pipeline aşamasına %100 hazır girmek.  
> **Kural:** Bu rehber neyi, neden ve nasıl yapacağını adım adım anlatır — kodları ve dosyaları bizzat sen/ekibin oluşturarak ilerleyin ki Adım 10 sunumunda her satıra hakim olun.

---

## Bölüm 1: Ortak Kurulum, GitHub & Ortam Kilitleme (Tüm Ekip — İlk 45–60 dk)

### 1.1 Proje Klasör İskeletini Oluştur
- [ ] `DeepLearningProject` klasörünün içinde aşağıdaki alt klasörleri oluştur:
  - `configs/`
  - `data/raw/` (indirdiğin DSB 2018 `stage1_train` klasörünü buraya `data/raw/stage1_train/` olacak şekilde taşı)
  - `data/processed/images/` ve `data/processed/masks/`
  - `notebooks/`
  - `src/`
  - `experiments/`
  - `demo_samples/`
  - `weights/`
  - `report/figures/`

**Nasıl yaparsın?**
- **Windows (PowerShell):**
  ```powershell
  New-Item -ItemType Directory -Force configs, data/raw, data/processed/images, data/processed/masks, notebooks, src, experiments, demo_samples, weights, report/figures
  ```
- **MacBook Pro M5 (Terminal / zsh):**
  ```bash
  mkdir -p configs data/raw data/processed/images data/processed/masks notebooks src experiments demo_samples weights report/figures
  ```

### 1.2 GitHub Reposunu Kur & `.gitignore` Yaz
- [ ] GitHub'da özel veya açık bir repo oluştur ve ekibin diğer 3 üyesini *Collaborator* olarak ekle.
- [ ] Proje kök dizininde `.gitignore` dosyası aç ve **büyük veri/ağırlık dosyalarının GitHub'a gitmesini engelle**:
  - Kesin hariç tutulacaklar: `data/raw/`, `data/processed/`, `*.zip`, `weights/`, `*.keras`, `*.h5`, `.venv/`, `venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `.DS_Store` (Mac için), `Thumbs.db` (Windows için).
  - **Dikkat:** `data/splits.csv` (Gün 2'de üreteceğiz) ve `experiments/experiment_log.csv` GitHub'da **TAKİP EDİLECEK** (`.gitignore`'a yazma!).
- [ ] Tüm kodlarda dosya yolları için string (`"data\\raw"`) yerine mutlaka Python'un **`pathlib.Path`** sınıfını kullan. Böylece Windows'ta yazdığın kod MacBook Pro M5'te ve Colab'da tek karakter değiştirmeden çalışır.

### 1.3 Branch Stratejisini Belirle
- [ ] İlk boş iskeleti `main` branch'ine push'ladıktan sonra her üye kendi çalışma branch'ini açsın:
  - Üye 1: `feat/data-prep`
  - Üye 2: `feat/scratch-and-losses`
  - Üye 3: `feat/pretrained-models`
  - Üye 4: `feat/eval-demo-report`
- [ ] **Windows $\leftrightarrow$ Mac geçiş alışkanlığı:** Evde Windows'tan kalkmadan `git add .` $\rightarrow$ `git commit -m "..."` $\rightarrow$ `git push`; dışarıda MacBook'u açtığında ilk iş `git pull`.

### 1.4 Colab Pro TF/Keras Sürümünü Tespit Et & Lokal Ortamı Kur
- [ ] Google Colab Pro'da boş bir notebook aç, Runtime tipini **L4 GPU** (veya **T4 GPU**) seç ve şu 3 bilgiyi kontrol edip bir kenara not et:
  ```python
  import tensorflow as tf, keras
  print("TF:", tf.__version__, "| Keras:", keras.__version__)
  !nvidia-smi --query-gpu=name,memory.total --format=csv
  ```
- [ ] Kök dizinde `requirements.txt` dosyası oluştur ve içine projenin temel paketlerini yaz:
  - `tensorflow` (Colab Pro'daki ana sürümle uyumlu — ör. `tensorflow>=2.16,<2.20` gibi)
  - `numpy`, `pandas`, `scikit-learn`
  - `opencv-python`, `Pillow`, `albumentations`
  - `matplotlib`, `seaborn`, `tqdm`, `pyyaml`
  - `gradio`
- [ ] Lokal bilgisayarında sanal ortam (`python -m venv .venv`) oluşturup aktive et ve `pip install -r requirements.txt` ile paketleri kur.
- [ ] *(Opsiyonel — 3 dk, MacBook Pro M5 yedek testi):* Mac'te sanal ortama `tensorflow-metal` kurup `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"` çıktısında Metal GPU'yu gördüğünü doğrula. Sorun çıkarsa vakit kaybetme; ana eğitim zaten Colab Pro'da olacak.

### 1.5 `configs/config.yaml` Sabitlerini Yaz
- [ ] `configs/config.yaml` dosyasını oluştur ve projenin değişmeyecek ortak parametrelerini buraya yaz:
  - `seed: 42`
  - `img_size: 256`
  - `channels: 3`
  - `split_ratios`: `train: 0.70`, `val: 0.15`, `test: 0.15`
  - `batch_size: 16`
  - `primary_metric: "val_dice"`
  - `pretrained_backbones: ["ResNet50", "MobileNetV2", "DenseNet121"]`
  - `paths`: `raw_train: "data/raw/stage1_train"`, `processed_dir: "data/processed"`, `splits_csv: "data/splits.csv"`

---

## Bölüm 2: Üye 1 (Lead) — Veri Keşfi (EDA), Maske Birleştirme & Colab Zip Paketi

> **Neden kritik?** Tüm ekip yarın sabah bu adımdan çıkan temizlenmiş görüntüler + birleştirilmiş ikili maskeler üzerinden ilerleyecek.

### 2.1 `notebooks/01_eda_and_masks.ipynb` ile Veri Setini İncele (Adım 3)
`data/raw/stage1_train/` içindeki her `<image_id>` klasörünü döngüyle gez ve şu 6 sorunun sayısal cevabını çıkar (raporun **Section 2: Dataset & EDA** kısmına doğrudan girecek!):
- [ ] **Toplam örnek sayısı:** Kaç adet `<image_id>` klasörü var? (Beklenen: ~670)
- [ ] **Bozuk / eksik kontrolü:** Resmi açılmayan, `masks/` klasörü boş olan veya maske sayısı 0 olan örnek var mı?
- [ ] **Çözünürlük dağılımı:** En sık görülen `(H, W)` boyutları neler? En küçük ve en büyük görüntü boyutu nedir?
- [ ] **Kanal sayısı kontrolü:** Kaç görüntü 3 kanallı (RGB), kaç görüntü **4 kanallı (RGBA)**? (DSB 2018'de çok sayıda RGBA PNG vardır; bunu tespit edip rapora yazmak büyük artı puan kazandırır.)
- [ ] **Çekirdek sayısı dağılımı:** Bir görüntüde min, max, ortalama ve medyan kaç adet tekil çekirdek maskesi var?
- [ ] **Sınıf dengesizliği (Class Imbalance):** Tüm birleştirilmiş maskelerdeki ön-plan (çekirdek = 1) piksellerinin toplam piksellere oranı yüzde kaç? (Arka plan vs ön plan oranını çıkar ve histogram çiz.)

### 2.2 Tekil Maskeleri Tek Binary Maskeye Birleştir (`src/data_prep.py`)
`src/data_prep.py` dosyasını yaz ve çalıştır. Script her `<image_id>` için şu adımları izlemeli:
- [ ] **Görüntüyü yükle:** `PIL.Image.open(img_path).convert("RGB")` kullanarak (RGBA ise alfa kanalını atıp) kesinlikle **3 kanallı RGB** formatına çevir ve `data/processed/images/<image_id>.png` olarak kaydet.
- [ ] **Tekil maskeleri birleştir:**
  1. Görüntünün `(H, W)` boyutunda `np.zeros((H, W), dtype=np.uint8)` boş bir maske oluştur.
  2. `<image_id>/masks/*.png` içindeki her maskeyi grayscale oku.
  3. Her maskeyi `merged_mask = np.maximum(merged_mask, single_mask)` ile birleştir.
  4. Binarize et: `merged_mask = (merged_mask > 0).astype(np.uint8) * 255`.
  5. `data/processed/masks/<image_id>.png` olarak kaydet.
- [ ] **Otomatik Doğrulama (Assertions):** Script içinde her örnek için şu 3 kontrolü `assert` ile zorunlu kıl:
  1. `img_rgb.shape[:2] == merged_mask.shape[:2]` (Görüntü ve maske birebir aynı boyutta mı?)
  2. `set(np.unique(merged_mask)).issubset({0, 255})` (Maske gerçekten saf binary mi?)
  3. `merged_mask.sum() > 0` (Tamamen siyah/boş maske kalmış mı?)

### 2.3 Görsel Doğrulama (Rapor Figürü Üret)
- [ ] Rastgele 12–15 örnek seç (içinde mutlaka **koyu arka plan floresan**, **pembe/mor H&E histoloji** ve **gri düşük kontrast brightfield** görüntüler olsun).
- [ ] Her örnek için 3 sütunlu bir figür çizdir: **`Original RGB` | `Merged Binary Mask` | `Overlay (Maske yarı saydam yeşil/kırmızı bindirilmiş)`**.
- [ ] En temsili 6 örnekten oluşan temiz bir figürü `report/figures/fig1_eda_representative_samples.png` olarak kaydet.

### 2.4 Colab Pro İçin Tek Zip Paketini Hazırla
- [ ] `data/processed/` klasörünü (`images/` ve `masks/` birlikte) tek bir **`processed_dsb2018.zip`** dosyasına sıkıştır (~40–60 MB tutacaktır).
- [ ] Ekibin ortak **Google Drive** klasörüne (`DeepLearningProject/data/processed_dsb2018.zip`) yükle.
- [ ] Colab Pro'da küçük bir test yap: Drive'ı bağla (`drive.mount`), zip'i `/content/` altına `unzip -q` ile aç ve sürenin ~3–5 saniye sürdüğünü doğrula.

---

## Bölüm 3: Üye 2 — Metrikler, Kayıp Fonksiyonları & Scratch Model Taslakları

> **Neden bugün?** Gün 2'de `dataset.py` biter bitmez hemen 1-batch sanity check (overfit testi) yapabilmek için metrik, loss ve scratch mimarilerinin hazır olması gerekir.

### 3.1 `src/metrics.py` Dosyasını Yaz
- [ ] Aşağıdaki fonksiyonları Keras (`tf.keras.ops` veya `tf.reduce_sum`) kullanarak yaz (`smooth = 1e-7`):
  - `soft_dice_coef(y_true, y_pred)`: Eşiklemeden önce sürekli olasılıklarla hesaplanan türevlenebilir Dice (loss için).
  - `dice_metric(y_true, y_pred, threshold=0.5)`: Tahmini `y_pred >= threshold` ile `{0, 1}` yapıp **görüntü bazlı ortalama (per-image mean)** Dice hesaplayan metrik (`axis=(1, 2, 3)` üzerinden topla, sonra batch ortalamasını al).
  - `iou_metric(y_true, y_pred, threshold=0.5)`: Aynı şekilde görüntü bazlı ortalama Intersection over Union.
- [ ] **Küçük birim testi (Unit Test):** Scriptin altına `if __name__ == "__main__":` bloğu koy:
  - Birebir aynı iki rastgele binary maskede `Dice == 1.0`, `IoU == 1.0` çıkıyor mu?
  - Hiç kesişmeyen iki maskede `Dice ≈ 0.0`, `IoU ≈ 0.0` çıkıyor mu?

### 3.2 `src/losses.py` Dosyasını Yaz
Gün 5'teki Loss Ablation deneyleri için 4 kayıp fonksiyonunu şimdiden tek dosyada topla:
- [ ] `bce_loss`: Standart `tf.keras.losses.BinaryCrossentropy()`.
- [ ] `dice_loss`: `1.0 - soft_dice_coef(y_true, y_pred)`.
- [ ] `bce_dice_loss`: `0.5 * bce_loss + 0.5 * dice_loss`.
- [ ] `focal_dice_loss`: `0.5 * BinaryFocalCrossentropy(gamma=2.0) + 0.5 * dice_loss`.
- [ ] Bir yardımcı `get_loss(name)` fonksiyonu ekle (`"bce"`, `"dice"`, `"bce_dice"`, `"focal_dice"`).

### 3.3 `src/models_scratch.py` Mimari İskeletini Yaz (Konu #12 & Adım 6)
İki modelin karşılaştırmasının **adil** olması için aynı filtre sayılarını (ör. `32 -> 64 -> 128 -> 256 -> bottleneck 512`) kullan:
- [ ] **`build_simple_encoder_decoder(input_shape=(256, 256, 3))`:**
  - Encoder: 4 blok (`Conv2D(3x3, padding='same') -> BatchNorm -> ReLU` × 2 + `MaxPooling2D(2)`).
  - Bottleneck: `Conv2D(512)` × 2.
  - Decoder: 4 blok (`Conv2DTranspose(2x2, strides=2)` + `Conv2D(3x3) -> BatchNorm -> ReLU` × 2). **Skip connection YOK!**
  - Çıkış: `Conv2D(1, kernel_size=1, activation='sigmoid')`.
- [ ] **`build_basic_unet(input_shape=(256, 256, 3))`:**
  - Yukarıdaki yapıyla birebir aynı filtre ve derinlikte; **tek fark**, her decoder bloğunda `Conv2DTranspose` sonrası karşılık gelen encoder bloğunun çıktısıyla `Concatenate()` (skip connection) yapılması.
- [ ] **Boyut testi:** İki modeli de `(2, 256, 256, 3)` rastgele tensörle çağır; çıkış şeklinin `(2, 256, 256, 1)` ve değer aralığının `[0, 1]` olduğunu doğrula; parametre sayılarını not al.

---

## Bölüm 4: Üye 3 — 3 Pretrained Encoder Doğrulaması (Colab Pro)

> **Neden bugün?** Keras 2 vs Keras 3 sürümlerinde `DenseNet121` gibi modellerin iç katman adları ufak farklar gösterebilir (`conv1/relu` vs `conv1_relu`). Bunu Gün 1'de doğrulamak Gün 3'te saatlerce hata aramayı önler.

### 4.1 3 Backbone'un Skip-Connection Katmanlarını Colab Pro'da Doğrula
Colab Pro'da küçük bir keşif scripti çalıştırıp `input_shape=(256, 256, 3)`, `include_top=False`, `weights="imagenet"` ile her modeli yükle:
- [ ] **`ResNet50`:** `128×128`, `64×64`, `32×32`, `16×16` ve `8×8` çıkış veren son skip katmanlarının **tam isimlerini** yazdır ve doğrula.
- [ ] **`MobileNetV2`:** Aynı 5 uzamsal ölçekteki (`128, 64, 32, 16, 8`) skip katmanlarının **tam isimlerini** yazdır ve doğrula.
- [ ] **`DenseNet121`:** Aynı 5 uzamsal ölçekteki (`128, 64, 32, 16, 8`) skip katmanlarının **tam isimlerini** yazdır ve doğrula.

*(İpucu: Katman adlarını otomatik bulmak için modeldeki her katmanın `layer.output.shape` değerini yazdırıp çözünürlük düşmeden hemen önceki son aktivasyon/çıkış katmanını seçebilirsin.)*

### 4.2 Her Backbone İçin `preprocess_input` Aralığını Doğrula
- [ ] `[0, 255]` aralığında `float32` bir dummy görüntü oluştur ve sırasıyla şu 3 fonksiyondan geçirip `(min, max)` değerlerini not al:
  - `tf.keras.applications.resnet50.preprocess_input`
  - `tf.keras.applications.mobilenet_v2.preprocess_input`
  - `tf.keras.applications.densenet.preprocess_input`
- [ ] **Kritik Kuralı Not Al:** Bu 3 fonksiyonun tamamı ham `[0, 255]` RGB girdi bekler! Önlerinde kesinlikle `/ 255.0` yapılmayacak.
- [ ] Doğruladığın skip katman isimlerini `src/models_pretrained.py` içine temiz bir sözlük (`SKIP_LAYERS = {...}`) olarak yazmaya hazır hale getir.

---

## Bölüm 5: Üye 4 — Deney Takip Altyapısı, README & Rapor İskeleti

### 5.1 Merkezi Deney Kayıt Dosyasını Oluştur
- [ ] `experiments/experiment_log.csv` dosyasını şu sütun başlıklarıyla oluştur:
  ```csv
  exp_id,date,owner,model_name,backbone,weights_source,stage,loss,augmentation,img_size,batch_size,lr,epochs_run,seed,val_dice,val_iou,ckpt_path,notes
  ```
- [ ] Ekibe kuralı duyur: Eğitilen **her model** (başarısız/düşük skorlu olanlar dahil) bu CSV'ye bir satır olarak işlenecek.

### 5.2 `README.md` Başlangıç Taslağını Yaz
- [ ] Proje başlığı (*Project #12: Cell Nucleus Foreground Segmentation in Microscopy Images*), 4 kişilik ekip rol tablosu, ortam kurulum adımları (`requirements.txt`), veri klasörü yerleşimi ve ortak Google Drive link alanı ile temiz bir `README.md` başlat.

### 5.3 İngilizce Final Rapor Şablonunu Aç
- [ ] Ekibin ortak kullanacağı yerde (Overleaf LaTeX veya Google Docs) İngilizce rapor dokümanını aç ve 10 ana bölüm başlığını ekle:
  1. Introduction & Project Objective
  2. Dataset & Exploratory Data Analysis *(Üye 1 bugün bulduğu sayıları buraya not edebilir)*
  3. Data Partitioning & Preprocessing Pipeline
  4. Methodology & Model Architectures
  5. Experimental Results
  6. Qualitative Results & Error Analysis
  7. Demonstration & Reproducibility
  8. Limitations & Conclusion
  9. Individual Contribution Table
  10. References & Acknowledgements

---

## Bölüm 6: Gün 1 Bitiş Kontrolü (Definition of Done)

Gün 1'i kapatmadan önce şu **6 maddenin tamamına tik** atabilmelisin:
- [ ] GitHub reposu aktif, `.gitignore` çalışıyor, `configs/config.yaml` ve `requirements.txt` commit'lendi.
- [ ] Colab Pro'daki TF/Keras sürümü ve GPU modeli (L4 / T4) not edildi.
- [ ] `data/processed/images/` ve `data/processed/masks/` içinde ~670 adet 3-kanallı RGB görüntü + birebir eşleşen binary `{0, 255}` maske üretildi ve görsel overlay ile doğrulandı.
- [ ] `processed_dsb2018.zip` (~40–60 MB) ortak Google Drive'a yüklendi ve Colab `/content/` altında hızlıca açıldığı test edildi.
- [ ] `src/metrics.py`, `src/losses.py`, `src/models_scratch.py` temel testlerden geçti ve 3 pretrained backbone'un skip katman adları doğrulandı.
- [ ] `experiments/experiment_log.csv` ve İngilizce rapor şablonu açıldı; herkes gün sonu kendi branch'ine `git push` yaptı.

---

> **Yarın (Gün 2) Seni Ne Bekliyor?**  
> Üye 1 görüntüleri kontrast/modalite gruplarına ayırıp **stratified 70/15/15 `splits.csv`** dosyasını kilitleyecek ve `dataset.py` (senkron görüntü+maske augmentation & nearest-neighbor maske resize) yazılacak; ardından tüm 5 modelde 1-batch sanity check yapılacak. Gün 1 bittiğinde haber ver, Gün 2 checklist'ini hazırlayalım!
