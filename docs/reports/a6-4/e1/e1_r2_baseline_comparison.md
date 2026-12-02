# RoadGuard — E1 r2 vs A6.3 Baseline Karşılaştırma Raporu (`validation` Kümesi)

**Değerlendirilen Kontrol Noktası:** `C:\RoadGuardData\runs\finetune\E1_baseline_finetune_r2\weights\best.pt` (Epoch `15`)
**Karşılaştırılan Baseline:** [baseline_evaluation.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_evaluation.md) / [baseline_metrics.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_metrics.json)
**Protokol:** A6.3 ile bire bir aynı `Ultralytics model.val()` (`split="val"`, `4,641` görsel, `6,931` GT kutu, `imgsz=640`, `iou=0.45`, `batch=8`, `device=cuda:0`). **A6.3.6 [baseline_consistency_audit.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_consistency_audit.md) uyarınca yalnızca `model.val()` sonuçları birbirleriyle karşılaştırılmıştır; `internal_test` kesinlikle kullanılmamıştır.**

---

## 1. Genel Validation Performansı Karşılaştırması (`imgsz=640, iou=0.45`)

| Rejim | Model | Precision | Recall | F1 | mAP@50 | mAP@50-95 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Standart (`conf=0.001`)** | A6.3 Baseline | `0.5079` | `0.4497` | `0.4770` | **`0.4804`** | **`0.2536`** | 5,313 | 117,314 | 1,618 |
| **Standart (`conf=0.001`)** | **E1 r2 (`best.pt`)** | **`0.5379`** | **`0.4886`** | **`0.5121`** | `0.4675` | `0.2106` | **5,722** | 125,118 | **1,209** |
| — *Fark (`E1 r2 - Baseline`)* | — | **`+0.0300`** | **`+0.0389`** | **`+0.0351`** | `-0.0129` | `-0.0430` | `+409` | `+7,804` | `-409` |
| **Üretim (`conf=0.35`)** | A6.3 Baseline | `0.5889` | **`0.3703`** | **`0.4547`** | `0.3320` | `0.1920` | **2,944** | 1,070 | 3,987 |
| **Üretim (`conf=0.35`)** | **E1 r2 (`best.pt`)** | **`0.6918`** | `0.3190` | `0.4367` | `0.2599` | `0.1317` | 2,379 | **991** | 4,552 |
| — *Fark (`E1 r2 - Baseline`)* | — | **`+0.1029`** | `-0.0513` | `-0.0180` | `-0.0721` | `-0.0603` | `-565` | **`-79`** | `+565` |

---

## 2. Sınıf Bazında Karşılaştırma

### 2.1 Standart Rejim (`conf=0.001, iou=0.45, imgsz=640`)

| Sınıf (ID) | Baseline `AP@50` | **E1 r2 `AP@50`** | `AP@50` Fark | Baseline `AP@50-95` | **E1 r2 `AP@50-95`** | Baseline `P / R / F1` | **E1 r2 `P / R / F1`** |
|---|---:|---:|---:|---:|---:|---|---|
| `longitudinal_crack` (`0`) | `0.6059` | `0.5271` | `-0.0788` | `0.3301` | `0.2622` | `0.6508 / 0.5652 / 0.6050` | `0.5600 / 0.5343 / 0.5468` |
| `transverse_crack` (`1`) | `0.6214` | `0.5300` | `-0.0914` | `0.3037` | `0.2252` | `0.6628 / 0.6014 / 0.6306` | `0.5810 / 0.5556 / 0.5680` |
| `alligator_crack` (`2`) | `0.6929` | `0.5059` | `-0.1870` | `0.3799` | `0.2368` | `0.7001 / 0.6259 / 0.6609` | `0.5441 / 0.5714 / 0.5574` |
| **`pothole` (`3`)** | `0.0016` | **`0.3070`** | **`+0.3054`** | `0.0007` | **`0.1181`** | `0.0179 / 0.0062 / 0.0092` | **`0.4663 / 0.2931 / 0.3599`** |

### 2.2 RoadGuard Üretim Noktası (`conf=0.35, iou=0.45, imgsz=640`)

| Sınıf (ID) | Baseline `P / R / F1` | **E1 r2 `P / R / F1`** | Baseline `TP / FP / FN` | **E1 r2 `TP / FP / FN`** | `TP` Fark | `FP` Fark |
|---|---|---|---|---|---:|---:|
| `longitudinal_crack` (`0`) | `0.7599 / 0.4716 / 0.5820` | `0.7266 / 0.3702 / 0.4905` | `1,690 / 538 / 1,900` | `1,322 / 507 / 2,268` | `-368` | **`-31`** |
| `transverse_crack` (`1`) | `0.7594 / 0.4696 / 0.5803` | `0.7441 / 0.3454 / 0.4718` | `687 / 219 / 778` | `505 / 175 / 960` | `-182` | **`-44`** |
| `alligator_crack` (`2`) | `0.8080 / 0.5338 / 0.6429` | `0.6413 / 0.3966 / 0.4901` | `562 / 141 / 502` | `419 / 239 / 645` | `-143` | `+98` |
| **`pothole` (`3`)** | `0.0282 / 0.0062 / 0.0102` | **`0.6552 / 0.1638 / 0.2621`** | `5 / 172 / 807` | **`133 / 70 / 679`** | **`+128`** | **`-102`** |

---

## 3. Kritik Bulgular ve Hedef Kontrolü

1. **`pothole` (Sınıf 3) Atılımı:**
   * `val AP@50` **`0.0016` -> `0.3070`** (`+0.3054`, E1 `>= 0.25` hedefini aştı) ve `Recall@0.001` **`0.0062` -> `0.2931`** düzeyine yükseldi.
   * Üretim eşiği `conf=0.35` altında `pothole TP` sayısı **`5`'ten `133`'e** (`26.6x`) çıkarken, yanlış pozitifler (`FP`) **`172`'den `70`'e (`-%59.3`)** düştü ve `pothole Precision` **`0.0282` -> `0.6552`** oldu. Buna karşın `conf=0.35` `pothole Recall` hâlâ **`0.1638`** düzeyindedir (`679 / 812` kaçırma).
2. **Diğer 3 Çatlak Sınıfında Gerileme (Koruma Eşiği Aşıldı):**
   * A6.4.1 stratejisinde konulan `<= 0.03` kayıp sınırı her 3 çatlak sınıfında aşılmıştır: `longitudinal_crack` **`-0.0788`**, `transverse_crack` **`-0.0914`**, `alligator_crack` **`-0.1870`** `AP@50` kaybetti. Bu nedenle genel `mAP@50` (`0.4804 -> 0.4675`, `-0.0129`) henüz baseline'ın üzerine çıkamamıştır (her ne kadar makro `Precision/Recall/F1` @`0.001` iyileşmiş ve üretim `Precision@0.35` `+0.1029` artmış olsa da).
   * **Olası Teknik Nedenler:** (a) Eğitimde `imgsz=512` kullanılıp değerlendirmenin `imgsz=640`'ta yapılması ince/küçük çatlak (`alligator`, `longitudinal`) detaylarında ölçek uyumsuzluğu yaratmıştır; (b) `freeze=0, lr0=0.0005` AdamW güncellemesi baseline ağırlıklarını `4.40x` sınıf dengesizliği altında hızlıca kaydırmıştır; (c) Epoch 15 hâlâ yükseliş trendindeyken (`best_epoch=15`) eğitim sona ermiştir.

---

## 4. Karar: **`E1 KISMEN BAŞARILI`**

E1 altyapı açısından sıfır hatayla tamamlanmış ve **`pothole` tespitini sıfır noktasından gerçek çalışır seviyeye (`0.3070 AP@50`, `0.6552 Precision@0.35`) taşımıştır**; ancak ilk 3 çatlak sınıfındaki gerileme ve `pothole Recall@0.35 = 0.1638` nedeniyle tek başına üretim adayı değildir. Kullanıcı onayı sonrası E2/E3 adımlarında hem `pothole` recall'ı hem de çatlak sınıflarının `>= 0.60 AP@50` korunması hedeflenmelidir.
