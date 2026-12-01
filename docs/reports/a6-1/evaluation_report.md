# RoadGuard — A6.1 Model Performans Analizi ve Değerlendirme Raporu

**Oluşturulma Zamanı (UTC):** `2026-12-01T14:24:49.083797+00:00`

---

## 1. Model Bilgileri

- **Ağırlık Dosyası:** `C:\Users\ASUS\OneDrive\Masaüstü\goruntuProje2\models\weights\rdd2022-yolov8s.pt`
- **Model Kaynağı:** `dronefreak/rdd2022-yolov8s`
- **Dosya Boyutu / SHA256:** `21.48 MB` / `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55`
- **Mimari / Parametre:** `DetectionModel` (`11137148` parametre, `23` katman)
- **Sınıf Sıralaması (`model.names`):** `{0: 'longitudinal_crack', 1: 'transverse_crack', 2: 'alligator_crack', 3: 'pothole'}` (YAML uyumu: `True`)
- **Üretim Giriş / NMS / Eşik Ayarları:** `imgsz=640`, `conf=0.35`, `iou=0.45`, `device=auto` (çözümlenen: `cuda:0`)
- **Checkpoint Eğitim Kaynağı:** `train_args={'task': 'detect', 'model': 'yolov8s.pt', 'data': '/home/neural_debugger/Downloads/datasets/ObjectDetectionDatasets/RDD2022/yolo_dataset/data.yaml', 'epochs': 50, 'batch': 16, 'imgsz': 640, 'optimizer': 'Adam', 'lr0': 0.001, 'iou': 0.7, 'mosaic': 1.0, 'fliplr': 0.5}`
- **Lisans Notu:** Ultralytics ve dronefreak/rdd2022-yolov8s AGPL-3.0 lisanslıdır (ticari/SaaS dağıtımda kaynak paylaşım yükümlülüğü veya Enterprise lisans gereksinimi doğrulanmalıdır; docs/licenses.md).

## 2. Veri Seti Bilgileri

> [!WARNING]
> Depoda etiketli RDD2022 data.yaml bulunmadı (--data verilmedi). Veri seti sağlandığında mAP50, Precision, Recall, Confusion Matrix ve confidence threshold taraması otomatik olarak hesaplanacaktır.

- **Önerilen Yapı:** Veri sızıntısını önlemek amacıyla `data/datasets/rdd2022/` altında bağımsız `train/`, `val/` ve `test/` dizinleri oluşturulmalı ve her bölümleme öncesi `dataset_audit.py` SHA256 çakışma taraması çalıştırılmalıdır.

## 3. Genel ve Sınıf Bazlı Metrikler

Etiketli `val`/`test` veri seti sağlanmadığı için Precision, Recall, mAP50, mAP50-95, Confusion Matrix ve PR Curve henüz üretilmemiştir.

## 4. Pothole Özel Değerlendirmesi

Etiketli doğrulama verisi olmadan Pothole Precision/Recall/FP/FN raporu üretilmez.

## 5. Confidence Threshold Karşılaştırması

Hedef eşikler (`0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50`) için karşılaştırma etiketli veri seti sağlandığında çalıştırılacaktır.

## 6. RTX 3050 GPU Performans Testi

- **Cihaz / GPU:** `cuda:0` (`NVIDIA GeForce RTX 3050 4GB Laptop GPU`, toplam VRAM: `4095.56 MB`)
- **Model Yükleme Süresi:** `101.58 ms`
- **Test Görseli / Eşik:** `rdd2022_showcase.jpg` (`conf=0.35`, `iou=0.45`)

| `imgsz` | Soğuk İlk Kare (ms) | Ort. Süre (ms) | p50 (ms) | p95 (ms) | Sürekli FPS | Peak VRAM (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 416 | 2425.53 | 8.94 | 8.51 | 12.17 | 111.84 | 94.74 |
| 640 | 73.66 | 12.75 | 12.75 | 14.36 | 78.44 | 106.01 |
| 800 | 63.03 | 17.74 | 17.47 | 19.34 | 56.38 | 115.09 |
| 960 | 66.63 | 24.04 | 23.27 | 27.95 | 41.6 | 128.79 |

## 7. Tespit Edilen Zayıflıklar

- Projede etiketli RDD2022 doğrulama/test veri seti henüz bulunmadığından mAP50, Precision, Recall ve Pothole F1 ölçümleri çalıştırılamamıştır.
- Üretim varsayılan confidence eşiği 0.35 olarak ayarlıdır; küçük veya düşük kontrastlı çukurlarda (pothole) recall düşebilir (ör. showcase görselinde pothole güven skoru 0.28 olarak ölçülmüştür).
- Mevcut model YOLOv8s (11.1M parametre) olup AGPL-3.0 lisansına tabidir ve checkpoint eğitim kaynağı harici genel RDD2022 verisine dayanmaktadır (yerel asfalt koşullarına ince ayar yapılmamıştır).

## 8. Önerilen İyileştirme Yöntemleri

- 1. Etiketli RDD2022 doğrulama/test veri setini (ve yerel yol hasarı etiketlerini) `data/datasets/` altına yerleştirip `run_evaluation --data <data.yaml>` ile gerçek mAP50, Recall ve Pothole Confusion Matrix baz çizgisini çıkarın.
- 2. `confidence_threshold` analiz sonuçlarına göre Pothole recall/FP dengesini en iyi veren eşiği (ör. 0.20–0.25 aralığı ile karşılaştırmalı) belirleyin.
- 3. Pothole kaçırmalarını azaltmak için yerel kamera/video açılarından toplanan örneklerle A6.2'de sınıf dengeli artırma (mosaic, hard-negative mining) veya YOLOv8s fine-tuning uygulayın.
- 4. RTX 3050 4 GB VRAM üzerinde gerçek zamanlı video akışı için `imgsz=640` veya daha yüksek FPS gerekiyorsa A6 karşılaştırmasında `yolov8n` / FP16 etkisini ölçün.
