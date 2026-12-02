# RoadGuard — A6.3 Sıfır-Eğitim Baseline Model Değerlendirmesi

**Oluşturulma Zamanı (UTC):** `2026-12-01T18:42:12.275595+00:00`
**Değerlendirilen Ağırlık:** `models/weights/rdd2022-yolov8s.pt` (eğitim / fine-tuning **yapılmamıştır**)
**SHA256:** `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55`
**Veri Seti:** `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\data.yaml`

---

## 1. A6.3.1 Ön Kontrol ve Değerlendirme Yapılandırması

| Bileşen / Parametre | Doğrulanmış Değer |
|---|---|
| **Model Mimarisi / Parametre** | `DetectionModel` (`YOLOv8s`), `11,137,148` parametre (fused `72` katman, `11,127,132` param, `28.4 GFLOPs`) |
| **Ultralytics / PyTorch / CUDA** | `ultralytics==8.4.223`, `torch==2.6.0+cu124`, `CUDA 12.4` |
| **GPU Donanımı** | `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`3290.2 MB` boş / `4095.6 MB` toplam VRAM) |
| **Sınıf Eşlemesi (`0..3`)** | `{0: 'longitudinal_crack', 1: 'transverse_crack', 2: 'alligator_crack', 3: 'pothole'}` |
| **Veri Seti Bölümleri** | `train: 21,662`, `validation (val): 4,641`, `internal_test (test): 4,641` (Toplam `30,944`) |
| **Değerlendirme Ayarları** | `imgsz=640`, `iou=0.45` (NMS), `batch=8`, `workers=2`, `device=cuda:0` |
| **Kullanılan Eşik Rejimleri** | 1) **Standart mAP / Eğri Ölçümü:** `conf=0.001, iou=0.45` · 2) **RoadGuard Üretim Noktası:** `conf=0.35, iou=0.45` |
| **F1 Hesaplama Formülü** | `F1 = 2 × Precision × Recall / (Precision + Recall)` |

> [!NOTE]
> Ultralytics `model.val()` standart `mAP@50`, `mAP@50-95`, `PR Curve` ve `F1 Curve` değerlerini tüm güven eşiklerinden entegre edebilmek için `conf=0.001` varsayılanıyla çalışır; RoadGuard'ın gerçek üretim davranışı (`conf=0.35`, `iou=0.45`) ise ayrıca ikinci bir koşu ile ölçülmüştür. İstatistikler [baseline_metrics.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_metrics.json), [class_metrics.csv](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/class_metrics.csv) ve [evaluation_config.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/evaluation_config.json) dosyalarındadır.

---

## 2. A6.3.2 Original Baseline Genel Sonuçları (`validation` & `internal_test`)

| Küme | Değerlendirme Modu (`conf` / `iou`) | Görsel | Kutu (GT) | Precision | Recall | F1 Score | mAP@50 | mAP@50-95 | TP | FP | FN | Inference Hızı (ms/görsel) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `validation` | Standart (`0.001 / 0.45`) | 4,641 | 6,931 | `0.5079` | `0.4497` | `0.4770` | **`0.4804`** | **`0.2536`** | 5,313 | 117,314 | 1,618 | `14.124` |
| `validation` | Üretim (`0.350 / 0.45`) | 4,641 | 6,931 | `0.5889` | `0.3703` | `0.4547` | `0.3320` | `0.1920` | 2,944 | 1,070 | 3,987 | `14.666` |
| `internal_test` | Standart (`0.001 / 0.45`) | 4,641 | 6,653 | `0.5012` | `0.4616` | `0.4806` | **`0.4850`** | **`0.2548`** | 5,064 | 112,569 | 1,589 | `14.991` |
| `internal_test` | Üretim (`0.350 / 0.45`) | 4,641 | 6,653 | `0.5878` | `0.3674` | `0.4522` | `0.3332` | `0.1925` | 2,815 | 1,020 | 3,838 | `14.778` |

* **`validation` ve `internal_test` tutarlılığı:** İki bağımsız tutma kümesi neredeyse özdeş performans sergilemektedir (`mAP@50 = 0.4804` vs `0.4850`; üretim `F1 = 0.4547` vs `0.4522`). Bu durum bölme dağılımının istatistiksel olarak kararlı olduğunu gösterir.

---

## 3. Sınıf Bazında Performans Karşılaştırması

### 3.1 Standart Değerlendirme (`conf=0.001, iou=0.45`)

| Küme | Sınıf | ID | Precision | Recall | F1 | AP@50 | AP@50-95 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `validation` | `longitudinal_crack` | 0 | `0.6508` | `0.5652` | `0.6050` | `0.6059` | `0.3301` | 3,048 | 63,860 | 542 |
| `validation` | `transverse_crack` | 1 | `0.6628` | `0.6014` | `0.6306` | `0.6214` | `0.3037` | 1,282 | 24,905 | 183 |
| `validation` | `alligator_crack` | 2 | `0.7001` | `0.6259` | `0.6609` | **`0.6929`** | `0.3799` | 924 | 19,065 | 140 |
| `validation` | `pothole` | 3 | **`0.0179`** | **`0.0062`** | **`0.0092`** | **`0.0016`** | **`0.0007`** | 59 | 9,484 | 753 |
| `internal_test` | `longitudinal_crack` | 0 | `0.6470` | `0.5936` | `0.6192` | `0.6238` | `0.3398` | 2,848 | 60,654 | 496 |
| `internal_test` | `transverse_crack` | 1 | `0.6222` | `0.6228` | `0.6225` | `0.6274` | `0.3178` | 1,218 | 23,975 | 171 |
| `internal_test` | `alligator_crack` | 2 | `0.7161` | `0.6229` | `0.6663` | **`0.6876`** | `0.3613` | 948 | 18,575 | 134 |
| `internal_test` | `pothole` | 3 | **`0.0197`** | **`0.0072`** | **`0.0105`** | **`0.0012`** | **`0.0004`** | 50 | 9,365 | 788 |

### 3.2 RoadGuard Üretim Ayarı (`conf=0.35, iou=0.45`)

| Küme | Sınıf | Precision | Recall | F1 | AP@50 | AP@50-95 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `validation` | `longitudinal_crack` | `0.7599` | `0.4716` | `0.5820` | `0.4238` | `0.2520` | 1,690 | 538 | 1,900 |
| `validation` | `transverse_crack` | `0.7594` | `0.4696` | `0.5803` | `0.4078` | `0.2204` | 687 | 219 | 778 |
| `validation` | `alligator_crack` | `0.8080` | `0.5338` | `0.6429` | `0.4959` | `0.2954` | 562 | 141 | 502 |
| `validation` | `pothole` | **`0.0282`** | **`0.0062`** | **`0.0102`** | **`0.0005`** | **`0.0003`** | **5** | **172** | **807** |
| `internal_test` | `longitudinal_crack` | `0.7689` | `0.4827` | `0.5931` | `0.4403` | `0.2616` | 1,606 | 493 | 1,738 |
| `internal_test` | `transverse_crack` | `0.7494` | `0.4867` | `0.5901` | `0.4306` | `0.2395` | 672 | 230 | 717 |
| `internal_test` | `alligator_crack` | `0.8097` | `0.4954` | `0.6147` | `0.4618` | `0.2686` | 533 | 129 | 549 |
| `internal_test` | `pothole` | **`0.0233`** | **`0.0048`** | **`0.0080`** | **`0.0003`** | **`0.0001`** | **4** | **168** | **834** |

---

## 4. Teknik Yorum ve Kök Neden Bulgusu (`pothole` Neden Sıfıra Yakın?)

1. **Çatlak sınıfları güçlü ve tutarlıdır:** İlk 3 sınıf (`alligator_crack` AP50 `0.6929`, `transverse_crack` `0.6214`, `longitudinal_crack` `0.6059`) ortalama **`0.6401` AP@50** üretmektedir. Üretim eşiği `conf=0.35` seviyesinde keskinlik yüksektir (`P = 0.76–0.81`), ancak recall `0.47–0.53` bandına düşmektedir.
2. **Kritik `pothole` (ID `3`) bulgusu (`AP@50 = 0.0016` / `TP=5, FP=172, FN=807`):**
   * `pothole` genel `mAP@50`'yi `~0.64`'ten `0.48`'e tek başına aşağı çekmektedir.
   * Bu sonucun yalnızca "düşük confidence" sorunu olup olmadığını test etmek amacıyla `rdd2022-yolov8s.pt` ağırlığı ham RDD2022 XML etiketleri (`D40`, `D44`, `D50`, `Repair`) ve gömülü checkpoint metadata'sı üzerinden ayrıca incelenmiştir:
     * **Doğrudan kanıtlananlar:**
       1. `D40` (`pothole`) sınıfında çok düşük `AP@50` (`0.0016` val / `0.0012` internal test) ve Recall (`0.0062` val / `0.0072` internal test @`conf=0.001`; üretimde `TP=5/812` val, `4/838` internal test). Gerçek `D40` içeren birçok `India` ve `Norway` görselinde (örn. `India_000027.jpg`, `Norway_000005.jpg`, `Norway_000010.jpg`–`000153.jpg`) sınıf `3` için **hiç tahmin üretilmemektedir (`[]`)**.
       2. Ham RDD2022 `Repair`, `D43`, `D44` ve `D50` örneklerinde `0.60–0.93` güvenle sınıf `3` tahminleri üretilmektedir (örn. `China_Drone_000029.jpg` GT=`['Repair']` -> tahmin `(3, 0.93)`; `Japan_000002.jpg` GT=`['D43','D50','D50','D50']` -> 4 adet sınıf `3`; `Japan_000014.jpg` GT=`['D00','D44','D44']` -> `(3, 0.83), (3, 0.74)`).
       3. Checkpoint metadata'sında eğitim kaynağının harici `dronefreak/DetectionBench` deposu olduğu (`data='/home/neural_debugger/Downloads/datasets/ObjectDetectionDatasets/RDD2022/yolo_dataset/data.yaml'`) ve `train_args` içinde `cls_remap=True` bayrağının aktif olduğu kayıtlıdır.
     * **Kanıtlanmamış güçlü hipotez:** Üçüncü parti checkpoint orijinal eğitim veri setinin sınıf eşleme betiğini veya dış `data.yaml` içeriğini barındırmadığından kesin eğitim geçmişi belgesel olarak doğrulanamamaktadır; ancak yukarıdaki doğrudan bulgular ışığında en güçlü teknik hipotez, sınıf `3`'ün eğitim sırasında `Repair`, `D43`, `D44` ve `D50` gibi etiketlerle eşleştirilmiş olabileceğidir.
   * **Sonuç:** Üretim modelindeki pothole kaçırmalarının kök nedeni yalnızca `conf=0.35` eşiği değil, mevcut `rdd2022-yolov8s.pt` ağırlığının sınıf `3` çıktısının `D40` yerine `Repair`/`D43`/`D44`/`D50` yapılarında aktive olmasıdır. Bu durum A6.4 aşamasında temiz `D00/D10/D20/D40` veri setimizle fine-tuning yapılmasını zorunlu kılmaktadır.

> [!NOTE]
> **Tutarlılık ve Metrik Tanımı Notu (A6.3.6):** `model.val(conf=0.35)` ile [error_analysis.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_analysis.md) içindeki `model.predict(conf=0.15)` boru hatları arasındaki `TP/FP/FN` sayı farkları (`2,944/1,070/3,987` vs `2,704/853/4,227`), `conf=0.001` vs `conf=0.35` AP entegrasyon etkisi ve `pothole` kanıt sınırı [baseline_consistency_audit.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_consistency_audit.md) raporunda ayrıntılı olarak doğrulanmıştır.

---

## 5. Üretilen Grafikler ve Matrisler

* Validation Standart (`conf=0.001`):
  * [confusion_matrix.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/confusion_matrix.png)
  * [normalized_confusion_matrix.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/normalized_confusion_matrix.png)
  * [pr_curve.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/pr_curve.png)
  * [f1_curve.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/f1_curve.png)
  * [precision_recall_curve.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/precision_recall_curve.png)
* Validation Üretim (`conf=0.35`): [prod_val_confusion_matrix.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/prod_val_confusion_matrix.png), [prod_val_normalized_confusion_matrix.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/prod_val_normalized_confusion_matrix.png)
* Internal Test (`conf=0.001` & `0.35`): [internal_test_confusion_matrix.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/internal_test_confusion_matrix.png), [internal_test_normalized_confusion_matrix.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/internal_test_normalized_confusion_matrix.png), [internal_test_pr_curve.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/internal_test_pr_curve.png), [internal_test_f1_curve.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/internal_test_f1_curve.png), [prod_internal_test_confusion_matrix.png](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/prod_internal_test_confusion_matrix.png)
