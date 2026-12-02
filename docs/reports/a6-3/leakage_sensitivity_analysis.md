# RoadGuard — A6.3.3 Split Leakage Duyarlılık Analizi

**Oluşturulma Zamanı (UTC):** `2026-12-01T18:42:12.275595+00:00`
**Model:** `models/weights/rdd2022-yolov8s.pt` (`imgsz=640`, `iou=0.45`, `batch=8`, `device=cuda:0`)

---

## 1. Deney Tasarımı ve Veri İzolasyonu

* A6.2.2.1 analizinde belirlenen çapraz-split yakın kopya adaylarının baseline metriklerini ne ölçüde etkilediğini görmek için **orijinal `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo` veri setine ve orijinal baseline sonuçlarına hiç dokunulmadan** ayrı bir değerlendirme deneyi yapılmıştır.
* Dışarıda bırakma listeleri `C:\RoadGuardData\RDD2022\prepared\a6_3_leakage_eval\` altında geçici `.txt` yol listeleri (`val_leakage_sensitive.txt`, `internal_test_leakage_sensitive.txt`) olarak üretilmiştir; hiçbir görsel silinmemiştir.

### Benzersiz Görsel Bazlı Hariç Tutma Kriteri
Aday çift sayısına değil, **benzersiz hedef split görsel kimliklerine** göre filtreleme yapılmıştır (`same_country=true`, `dHash Hamming <= 6`, `64x64 gri ölçekli Pearson r >= 0.85` ve `MAE <= 20.0`):

| Küme | Orijinal Görsel | İlişkili Yüksek Riskli Çift Sayısı | Hariç Tutulan Benzersiz Görsel | Kalan Temiz Alt Küme | Dışlanma Oranı |
|---|---:|---:|---:|---:|---:|
| `validation` | 4,641 | 826 (`vs train`) | **420** | **4,221** | %9.05 |
| `internal_test` | 4,641 | 992 (`vs train/val`) | **472** | **4,169** | %10.17 |

*(Not: Bu 420 ve 472 görsel, metadata olmadığı için kesin sekans sızıntısı olarak etiketlenmeyen ancak yüksek piksel korelasyonlu yakın-sahne adayı olan görsellerdir.)*

---

## 2. Original Baseline vs Leakage-Sensitive Baseline Karşılaştırması

### 2.1 Standart Değerlendirme (`conf=0.001, iou=0.45`)

| Küme | Deney | Görsel | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Fark (`mAP@50` / `mAP@50-95`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `validation` | **Original Baseline** | 4,641 | `0.5079` | `0.4497` | `0.4770` | **`0.4804`** | **`0.2536`** | referans |
| `validation` | **Leakage-Sensitive** | 4,221 | `0.5013` | `0.4481` | `0.4732` | **`0.4762`** | **`0.2514`** | **`-0.0042` / `-0.0022`** |
| `internal_test` | **Original Baseline** | 4,641 | `0.5012` | `0.4616` | `0.4806` | **`0.4850`** | **`0.2548`** | referans |
| `internal_test` | **Leakage-Sensitive** | 4,169 | `0.5000` | `0.4624` | `0.4805` | **`0.4828`** | **`0.2515`** | **`-0.0022` / `-0.0033`** |

### 2.2 Üretim Çalışma Noktası (`conf=0.35, iou=0.45`)

| Küme | Deney | Precision | Recall | F1 | mAP@50 | Fark (`F1` / `mAP@50`) |
|---|---|---:|---:|---:|---:|---|
| `validation` | Original Baseline | `0.5889` | `0.3703` | `0.4547` | `0.3320` | referans |
| `validation` | Leakage-Sensitive | `0.5858` | `0.3664` | `0.4508` | `0.3259` | `-0.0039` / `-0.0061` |
| `internal_test` | Original Baseline | `0.5878` | `0.3674` | `0.4522` | `0.3332` | referans |
| `internal_test` | Leakage-Sensitive | `0.5894` | `0.3636` | `0.4497` | `0.3283` | `-0.0025` / `-0.0049` |

### 2.3 Sınıf Bazında `AP@50` Karşılaştırması (`conf=0.001`)

| Sınıf | Val Original AP@50 | Val Sensitive AP@50 | Test Original AP@50 | Test Sensitive AP@50 |
|---|---:|---:|---:|---:|
| `longitudinal_crack` | `0.6059` | `0.6001` (`-0.0058`) | `0.6238` | `0.6189` (`-0.0049`) |
| `transverse_crack` | `0.6214` | `0.6145` (`-0.0069`) | `0.6274` | `0.6214` (`-0.0060`) |
| `alligator_crack` | `0.6929` | `0.6884` (`-0.0045`) | `0.6876` | `0.6895` (`+0.0019`) |
| `pothole` | `0.0016` | `0.0017` (`+0.0001`) | `0.0012` | `0.0013` (`+0.0001`) |

---

## 3. Yorum ve Karşılaştırılabilirlik Sınırları

1. **Çok düşük sızıntı duyarlılığı (`< 0.005` mAP farkı):** Yüksek riskli 420 doğrulama ve 472 iç-test görseli dışarıda bırakıldığında dahi `mAP@50` yalnızca `0.0022–0.0042` puan oynamıştır. Mevcut üretim modeli zaten bu split'ler üzerinde fine-tune edilmediği için split'ler arası şişme yoktur.
2. **Karşılaştırılabilirlik Sınırı:** Hariç tutulan görsellerin büyük bölümü düz/tekrarlayan yol perspektifi taşıyan `Norway` ve `India` karelerinden oluştuğu için iki küme özdeş örneklem büyüklüğüne sahip değildir (`4,641` vs `4,221`/`4,169`). Bu nedenle:
   * **Ana referans ölçüt:** **Original Baseline**'dır ve değiştirilmemiştir.
   * **A6.4 Fine-Tuning Önerisi:** İleride `train` üzerinde yeniden eğitim yapıldığında, modellerin gerçek genelleme gücünü doğrulamak için hem `Original Validation/Internal Test` hem de `Leakage-Sensitive (4,221 / 4,169)` metrikleri birlikte takip edilmelidir.
