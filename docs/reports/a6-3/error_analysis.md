# RoadGuard — A6.3.4 Görsel ve İstatistiksel Hata Analizi Raporu

**İncelenen Küme:** `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\images\val` (`4,641` görsel, `6,931` ground-truth bounding box)
**Parametreler:** Üretim eşiği `conf=0.35`, yakın-kaçırma eşiği `low_conf=0.15`, NMS `iou=0.45`, eşleştirme `IoU >= 0.50`, `imgsz=640`
**Ham Özet Dosyası:** [error_analysis_summary.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_analysis_summary.json)

---

## 1. Genel Hata Dağılımı (`conf >= 0.35` vs `0.15–0.35`)

| Ölçüt | Sayı | Açıklama |
|---|---:|---|
| Değerlendirilen Görsel | **4,641** | Orijinal `validation` kümesi (1,759 boş arka plan dahil) |
| Toplam Ground-Truth (GT) Kutu | **6,931** | Dört hedef RoadGuard sınıfı |
| Üretim Tahmini (`conf >= 0.35`) | **3,624** | — |
| Düşük Güvenli Tahmin (`0.15 <= conf < 0.35`) | **3,572** | — |
| Doğru Tespit (`TP`, aynı sınıf + IoU >= 0.50) | **2,704** | GT kutularının `%39.01`'i üretim eşiğinde yakalandı |
| Yanlış Pozitif (`FP`, GT ile eşleşmeyen tahmin) | **853** | — |
| Yanlış Sınıflandırma (`Misclassification`, IoU >= 0.50 farklı sınıf) | **67** | Doğru yerde tespit edilip yanlış sınıf verilenler |
| Düşük Güvende Kurtarılabilen (`0.15 <= conf < 0.35` yakın kaçırma) | **1,168** | Eşik nedeniyle üretimde kaçırılan aynı-sınıf kutular |
| Tam Kaçırma (`conf=0.15` altında bile yakalanamayan `FN`) | **2,992** | GT kutularının `%43.17`'si `0.15` eşiğinde bile yok |

### Sınıf Bazında Hata ve Yakın-Kaçırma Tablosu (`IoU >= 0.50` Bire Bir Eşleşme)

| Sınıf | GT | TP (`>=0.35`) | FP (`>=0.35`) | Kaçırılan GT (`FN @0.35`) | `0.15–0.35` Arası Kurtarılan |
|---|---:|---:|---:|---:|---:|
| `longitudinal_crack` | 3,590 | 1,539 | 432 | 2,051 | **670** (`FN`'nin `%32.7`'si) |
| `transverse_crack` | 1,465 | 634 | 163 | 831 | **325** (`FN`'nin `%39.1`'i) |
| `alligator_crack` | 1,064 | 527 | 103 | 537 | **172** (`FN`'nin `%32.0`'ı) |
| `pothole` | 812 | **4** | **155** | **808** | **1** (`FN`'nin yalnızca `%0.12`'si!) |

> **Önemli Çıkarım:** Üç çatlak sınıfında (`longitudinal`, `transverse`, `alligator`) üretim eşiğinde kaçırılan kutuların **%32–%39**'u `0.15–0.35` güven bandında zaten tespit edilmektedir (eşik ayarına yanıt verir). Buna karşın `pothole` sınıfında `808` kaçırmanın yalnızca **1** tanesi `0.15–0.35` bandındadır. **Doğrudan kanıtlananlar:** `D40` (`pothole`) üzerinde `AP@50` (`0.0016`) ve Recall (`0.0062`) çok düşüktür; ham RDD2022 `Repair`, `D43`, `D44` ve `D50` örneklerinde sınıf `3` tahminleri (`155` yanlış pozitifin ana kaynağı) yüksek güvenle üretilmektedir ve checkpoint metadata'sında `dronefreak/DetectionBench` kaynağı ile `cls_remap=True` kaydı bulunmaktadır. **Kanıtlanmamış güçlü hipotez:** Orijinal eğitim veri setinin sınıf eşlemesi checkpoint içinden kesin doğrulanamamakla birlikte, sınıf `3`'ün eğitim sırasında `Repair`, `D43`, `D44` ve `D50` gibi etiketlerle eşleştirilmiş olabileceği değerlendirilmektedir.
>
> **Metodoloji Notu (A6.3.6):** Bu rapordaki sayılar `model.predict(conf=0.15)` boru hattı ve `match_predictions_for_image` (`misclassification` ayrı sayaç) çıktısıdır; `model.val(conf=0.35)` ile arasındaki `TP/FP/FN` farklarının tam mutabakatı için [baseline_consistency_audit.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_consistency_audit.md) dosyasına bakınız.

---

## 2. Yanlış Sınıflandırma Çiftleri (`IoU >= 0.50`, `conf >= 0.35`)

Toplam **67** yanlış sınıflandırmanın en sık görülenleri:
* `alligator_crack -> longitudinal_crack`: **20** (ağ çatlaklarının kısmi çizgi gibi algılanması)
* `longitudinal_crack -> transverse_crack`: **14** (kamera perspektifi / eğik çatlak yönü)
* `longitudinal_crack -> alligator_crack`: **10** (yoğun boyuna çatlak kümeleri)
* `alligator_crack -> transverse_crack`: **5**
* `pothole -> longitudinal_crack`: **5**, `pothole -> alligator_crack`: **4**, `alligator_crack -> pothole`: **4**
* `transverse_crack -> longitudinal_crack`: **3**, `transverse_crack -> pothole`: **1**, `longitudinal_crack -> pothole`: **1**

---

## 3. Boyut, Kalabalıklık ve Aydınlatma Koşullarına Göre Recall Analizi

### 3.1 Nesne Boyutu (Normalize Kutu Alanına Göre)

| Boyut Grubu | GT Kutu | TP (`>=0.35`) | Recall (`@0.35`) | Yorum |
|---|---:|---:|---:|---|
| `small` (alan < `%1`) | 2,931 | 658 | **`0.2245`** | Uzak/ince çatlaklar `640x640` altında ciddi detay kaybediyor |
| `medium` (`%1`–`%5`) | 2,534 | 1,089 | **`0.4298`** | Orta seviye |
| `large` (alan >= `%5`) | 1,466 | 957 | **`0.6528`** | Yakın ve belirgin hasarlarda güçlü tespit |

### 3.2 Birbirine Yakın / Kalabalık Nesneler

| Yoğunluk Grubu | GT Kutu | TP (`>=0.35`) | Recall (`@0.35`) | Yorum |
|---|---:|---:|---:|---|
| `isolated` (<4 GT ve örtüşme IoU < 0.10) | 3,665 | 1,773 | **`0.4838`** | Tekil hasarlarda yüksek tespit |
| `crowded_or_overlapping` (>=4 GT veya IoU >= 0.10) | 3,266 | 931 | **`0.2851`** | Çoklu/örtüşen çatlaklarda NMS (`iou=0.45`) ve yoğun sahne karmaşası nedeniyle **%19.9 puanlık** recall düşüşü var |

### 3.3 Aydınlatma / Gölge ve Hava Koşulu Değerlendirmesi

*(Not: RDD2022 XML etiketlerinde yağmur/gece/ıslak asfalt metaverisi bulunmadığından ortalama gri parlaklık düzeyi ölçülebilir vekil metrik olarak kullanılmıştır.)*

| Parlaklık Grubu (Ortalama Luma) | GT Kutu | TP (`>=0.35`) | Recall (`@0.35`) | Yorum |
|---|---:|---:|---:|---|
| `dark_shadow` (`luma < 75`) | 179 | 52 | **`0.2905`** | Karanlık/gölgeli asfalt sahnelerinde kontrast düşüşü nedeniyle belirgin recall kaybı |
| `normal` (`75 <= luma <= 170`) | 5,993 | 2,326 | **`0.3881`** | Ana dağılım |
| `bright_glare` (`luma > 170`) | 759 | 326 | **`0.4295`** | Yüksek kontrastlı aydınlık sahneler en yüksek recall değerine sahip |

---

## 4. Görsel Hata ve Başarı Örnekleri (`docs/reports/a6-3/error_samples/`)

*(Yeşil kutu: GT, Turkuaz: Tahmin `conf >= 0.35`, Turuncu: Düşük güvenli tahmin `0.15–0.35`. Orijinal veri setine dokunulmadan küçültülmüş görselleştirmeler olarak kaydedildi.)*

| Sınıf | Tür | Kaynak Görsel | Ortalama Luma | Ölçüm Notu | Görsel Dosya |
|---|---|---|---:|---|---|
| `longitudinal_crack` | Başarılı | `Norway_004025.jpg` | 188.9 | `TP conf=0.875, IoU=0.95` | [longitudinal_crack_success_Norway_004025.jpg](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_samples/longitudinal_crack_success_Norway_004025.jpg) |
| `longitudinal_crack` | Başarısız | `Norway_007081.jpg` | 148.6 | `misses=16, miscls=0, fp=2` | [longitudinal_crack_failure_Norway_007081.jpg](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_samples/longitudinal_crack_failure_Norway_007081.jpg) |
| `transverse_crack` | Başarılı | `China_Drone_000543.jpg` | 157.8 | `TP conf=0.832, IoU=0.83` | [transverse_crack_success_China_Drone_000543.jpg](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_samples/transverse_crack_success_China_Drone_000543.jpg) |
| `transverse_crack` | Başarısız | `Japan_006025.jpg` | 116.7 | `misses=6, miscls=0, fp=1` | [transverse_crack_failure_Japan_006025.jpg](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_samples/transverse_crack_failure_Japan_006025.jpg) |
| `alligator_crack` | Başarılı | `India_007999.jpg` | 128.8 | `TP conf=0.892, IoU=0.79` | [alligator_crack_success_India_007999.jpg](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_samples/alligator_crack_success_India_007999.jpg) |
| `alligator_crack` | Başarısız | `Japan_011903.jpg` | 136.7 | `misses=4, miscls=0, fp=0` | [alligator_crack_failure_Japan_011903.jpg](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_samples/alligator_crack_failure_Japan_011903.jpg) |
| `pothole` | Başarılı | `Japan_012309.jpg` | 59.1 | `TP conf=0.408, IoU=0.67` | [pothole_success_Japan_012309.jpg](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_samples/pothole_success_Japan_012309.jpg) |
| `pothole` | Başarısız | `Norway_004891.jpg` | 123.1 | `misses=9, miscls=0, fp=0` | [pothole_failure_Norway_004891.jpg](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_samples/pothole_failure_Norway_004891.jpg) |
