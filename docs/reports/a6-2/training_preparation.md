# RoadGuard — A6.2 RTX 3050 (4 GB VRAM) Eğitim Hazırlık ve Konfigürasyon Önerileri

> [!IMPORTANT]
> Bu doküman yalnızca **A6.3 eğitim aşaması için hazırlık ve donanım önerileri** içerir. A6.2 kapsamında **hiçbir model eğitimi yapılmamış**, mevcut üretim ağırlığı (`models/weights/rdd2022-yolov8s.pt`) ve üretim ayarları (`imgsz=640`, `conf=0.35`, `iou=0.45`) **değiştirilmemiştir**.

## 1. A6.1 Gerçek Donanım Ölçümlerinden Çıkarımlar

A6.1 raporunda (`docs/reports/a6-1/evaluation_report.md`) **NVIDIA GeForce RTX 3050 4GB Laptop GPU** (`4095.56 MB` VRAM) üzerinde yalnızca çıkarım (inference, `batch=1`) sırasında ölçülen bellek ve hız değerleri:

| `imgsz` | Ort. Çıkarım (ms) | Sürekli FPS | Peak Çıkarım VRAM (MB) |
|---:|---:|---:|---:|
| 416 | 8.94 | 111.84 | 94.74 |
| 640 | 12.75 | 78.44 | 106.01 |
| 800 | 17.74 | 56.38 | 115.09 |
| 960 | 24.04 | 41.60 | 128.79 |

Çıkarım sırasında VRAM kullanımı ~106 MB düzeyinde olsa da **eğitim (training)** sırasında ileri/geri yayılım aktivasyon tensörleri, optimizer durumları (`AdamW`/`SGD`), mosaic birleştirilmiş görüntüler ve gradyan haritaları bellek tüketimini çarpan etkisiyle artırır. 4 GB VRAM sınırında Windows WDDM masaüstü GPU paylaşımı (~400–700 MB sistem rezervasyonu) da dikkate alındığında, kullanılabilir eğitim VRAM bütçesi pratikte **~3.2–3.4 GB** seviyesindedir.

## 2. Mimari Karşılaştırması: YOLOv8s vs YOLOv8n

| Özellik | `yolov8s` (Mevcut Temel) | `yolov8n` (Alternatif Hafif) | A6.3 Karşılaştırma Önerisi |
|---|---|---|---|
| **Parametre Sayısı** | `11,137,148` (`11.1M`) | ~`3.2M` | Önce mevcut `rdd2022-yolov8s.pt` üzerinden fine-tune baz çizgisi alınmalı; hız veya VRAM darboğazı görülürse `yolov8n` kıyaslanmalı |
| **Çıkarım Hızı (`640`)** | `78.44 FPS` (`12.75 ms`) | Daha yüksek FPS (deneyle ölçülecek) | Üretimde RTX 3050 üzerinde `yolov8s` zaten gerçek zamanlı (>60 FPS) çalışmaktadır |
| **Eğitim VRAM Riski (4 GB)** | Orta–Yüksek (`batch` <= 4 gerekir) | Düşük (`batch` 8–16 kolayca sığar) | `yolov8s` ile `batch=2..4` + `amp=True` önerilir |
| **Küçük Nesne / Pothole Kapasitesi** | Daha zengin özellik piramidi | Daha düşük kapasite | Pothole recall iyileştirmesi ana hedef olduğundan `yolov8s` birincil adaydır |

## 3. Önerilen Deney Konfigürasyonları (A6.3 İçin)

### Öneri A — Birincil Başlangıç Konfigürasyonu (`imgsz=640`, Küçük Batch + AMP)
```yaml
model: models/weights/rdd2022-yolov8s.pt  # ince ayar başlangıcı (üretim dosyasının üzerine yazmadan runs/ içine çıktı)
imgsz: 640
batch: 4
nbs: 64            # Ultralytics nominal batch size; gradyan biriktirme ile efektif batch 64 davranışı korur
amp: true          # FP16 karma duyarlıklı eğitim (~%40-50 aktivasyon VRAM tasarrufu)
workers: 2         # Windows + 4 GB VRAM + RAM baskısını düşürmek için
cache: false       # 38k görseli RAM/diskte önceden önbelleğe alıp taşmayı önlemek için
mosaic: 1.0
close_mosaic: 10   # Son 10 epoch'ta mosaic kapatarak gerçek sahne kutu hassasiyetini artırma
```

### Öneri B — Küçük Pothole Odaklı Yüksek Çözünürlük Deneyi (`imgsz=800`)
Küçük veya uzak çukurlar (`pothole`) 640 çözünürlükte piksel kaybına uğruyorsa yalnızca ikinci deney olarak test edilmelidir:
* **`imgsz=800`, `batch=2`, `amp=True`, `nbs=64`, `cache=False`**
* Not: `800x800`, `640x640` çözünürlüğe göre piksel ve aktivasyon belleğini **~1.56x** artırdığından `batch=4` 4 GB VRAM'de `CUDA out of memory` riski taşır; `batch=2` ile başlanmalıdır.

### Öneri C — Pothole Sınıf Dengesizliğini Azaltma Stratejisi
* RDD2022 etiketli eğitim kümesinde `D40` (`pothole`) tüm kutuların yalnızca **%11.90**'ını (`D00` karşısında `3.98x` daha az) oluşturur.
* A6.3 eğitiminden önce veri düzeyinde: yalnızca `pothole` içeren görüntüleri kontrollü çoğaltma (`oversampling`) veya negatif arka plan (`empty label`) dengesini bozmadan yerel asfalt çukur örnekleri ekleme denenmelidir.
* `val` kümesinde her `confidence` eşiği (`0.15`–`0.50`) ayrı ölçülmeli; **`test` split'i hiçbir eğitim veya eşik seçimi adımına dahil edilmemelidir**.

## 4. CUDA Out-Of-Memory (OOM) Durumunda Güvenli Müdahale Adımları

RTX 3050 4 GB VRAM üzerinde eğitim sırasında `torch.cuda.OutOfMemoryError` alınırsa sırasıyla şu güvenli adımlar uygulanmalıdır:

1. **Çakışan GPU Süreçlerini Durdur:** Eğitim başlamadan önce çalışan `VisionWorker`, tarayıcı donanım hızlandırma sekmeleri veya ek PyTorch oturumları kapatılmalıdır.
2. **Batch Boyutunu Düşür (`nbs=64` Sabit Tutarak):** `batch=4 -> batch=2` (gerekirse `batch=1`); Ultralytics gradyan biriktirmeyi (`accumulate = max(round(nbs / batch), 1)`) otomatik ölçekler.
3. **AMP Doğrulaması:** `amp=True` etkin olduğundan emin olun (FP32 eğitim 4 GB karta sığmayabilir).
4. **Bellek Parçalanmasını Azalt:** Komut öncesi ortam değişkeni ayarlayın:
   `$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"`
5. **Önbellek ve Worker Sınırla:** `cache=False`, `workers=2` (veya `workers=0` tek süreç yükleme).
6. **Mosaic ve Çözünürlük Düşürme:** `imgsz=800` OOM veriyorsa `imgsz=640`'a dönün; sorun sürerse `mosaic=0.5` veya `yolov8n` modeline geçin, ya da tam 38k RDD2022 eğitimi için daha yüksek VRAM'li bulut/üniversite GPU'su (ör. 16 GB+ VRAM) kullanın.

## 5. Bölme Disiplini (Veri Sızıntısı Önleme)

* Resmî RDD2022 `test/` görüntüleri etiketsiz olduğundan **kullanılmaz**.
* Etiketli veriden `prepare_rdd2022.py` ile oluşturulan `train` (%70), `val` (%15), `test` (%15) ayrımı SHA256 tekilleştirme sonrası sabit `seed=42` ile üretilir.
* **Kural:**
  * `train`: Yalnızca model ağırlık güncellemesinde kullanılır.
  * `val`: Epoch seçimi, erken durdurma (`patience`), `yolov8s` vs `yolov8n` ve `confidence_threshold` seçiminde kullanılır.
  * `test`: Hiperparametreler ve eşik tamamen dondurulduktan sonra **yalnızca bir kez** final başarım raporlaması için çalıştırılır.
