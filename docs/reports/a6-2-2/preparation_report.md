# RoadGuard — A6.2.2 RoadGuard YOLO Veri Seti Hazırlama Raporu

**Oluşturulma Zamanı (UTC):** `2026-12-01T16:17:44.357703+00:00`
**Kaynak:** `C:\RoadGuardData\RDD2022\extracted\RDD2022`
**Çıktı (`data.yaml`):** `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\data.yaml`
**Seed / Eşlenmeyen Sınıf Politikası:** `seed=42`, `unmapped_policy=exclude`, `phash_threshold=6`

## 1. Dönüştürme, Bütünlük ve Filtreleme Özeti

| Kategori / Sayaç | Sayı | Açıklama |
|---|---:|---|
| Atlanan Resmî Kör Test (`blind_test_images`) | 9,035 | Etiketsiz olduğu için eğitime ve `internal_test` içine alınmadı |
| Eksik XML (`missing_xml_images`) | 0 | Tüm etiketli görsellerin XML karşılığı doğrulandı |
| Bozuk Görsel (`corrupt_images`) | 0 | PIL `verify()` + boyut kontrolü temiz |
| Bozuk XML (`corrupt_xml_files`) | 0 | Tüm XML dosyaları hatasız ayrıştırıldı |
| SHA256 Tekrarı (`duplicate_sha256_images`) | 1 | Split öncesinde tekilleştirilerek sızıntı önlendi |
| Geçersiz Bounding Box (`invalid_boxes`) | 1 | Sınır dışı/geçersiz kutu elendi |
| Hariç Tutulan Karışık Etiketli Görsel (`excluded_mixed_unmapped_images`) | 4,546 | Varsayılan `exclude` politikası ile arka plan yanlılığını önlemek için dışlandı |
| Hariç Tutulan Yalnızca Eşlenmeyen Görsel (`excluded_unmapped_only_images`) | 2,894 | Sahte negatif (clean background) oluşmasını önlemek için dışlandı |
| Korunan Yalnızca Desteklenen Görsel (`supported_only_images`) | 19,220 | `{D00, D10, D20, D40}` etiketleriyle dönüştürüldü |
| Korunan Temiz Arka Plan Görsel (`clean_background_images`) | 11,724 | Gerçek boş `.txt` negatif örneği olarak korundu |
| **Hazırlanan Benzersiz Görsel (`prepared_unique_images`)** | **30,944** | **`train` (21,662) + `validation` (4,641) + `internal_test` (4,641)** |

### Eşlenmeyen Ham XML Etiketleri (`unmapped_classes_logged`)

| Ham Etiket | Kutu Sayısı | Politika |
|---|---:|---|
| `D44` | 5,057 | Sessizce silinmedi; içeren görseller hariç tutuldu |
| `D50` | 3,581 | Sessizce silinmedi; içeren görseller hariç tutuldu |
| `Repair` | 1,046 | Sessizce silinmedi; içeren görseller hariç tutuldu |
| `D43` | 793 | Sessizce silinmedi; içeren görseller hariç tutuldu |
| `D01` | 179 | Sessizce silinmedi; içeren görseller hariç tutuldu |
| `D11` | 45 | Sessizce silinmedi; içeren görseller hariç tutuldu |
| `Block crack` | 3 | Sessizce silinmedi; içeren görseller hariç tutuldu |
| `D0w0` | 1 | Sessizce silinmedi; içeren görseller hariç tutuldu |

## 2. `train` / `validation` / `internal_test` ve Sınıf Dağılımı

* `internal_test`, resmî etiketsiz RDD2022 `test/` kümesi değildir; etiketli havuzdan ayrılmış %15'lik iç test kümesidir (`is_official_rdd2022_test: false`).

| Split | Klasör | Görsel | Boş Etiket | `longitudinal_crack` (`0`) | `transverse_crack` (`1`) | `alligator_crack` (`2`) | `pothole` (`3`) | Toplam BBox | Pothole Payı |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | `images/train` | 21,662 | 8,207 | 16,483 | 6,794 | 5,058 | **3,669** | 32,004 | %11.46 |
| `validation` | `images/val` | 4,641 | 1,759 | 3,590 | 1,465 | 1,064 | **812** | 6,931 | %11.72 |
| `internal_test` | `images/internal_test` | 4,641 | 1,758 | 3,344 | 1,389 | 1,082 | **838** | 6,653 | %12.60 |
| **Toplam** | — | **30,944** | **11,724** | **23,417** | **9,648** | **7,204** | **5,319** | **45,588** | **%11.67** |

### Ülke Bazlı Dağılım

| Ülke | `train` | `validation` | `internal_test` | Toplam |
|---|---:|---:|---:|---:|
| `Norway` | 5,713 | 1,224 | 1,224 | 8,161 |
| `India` | 4,656 | 998 | 996 | 6,650 |
| `Japan` | 3,449 | 738 | 740 | 4,927 |
| `United_States` | 3,362 | 719 | 723 | 4,804 |
| `Czech` | 1,981 | 425 | 423 | 2,829 |
| `China_Drone` | 1,273 | 273 | 273 | 1,819 |
| `China_MotorBike` | 1,228 | 264 | 262 | 1,754 |

### Katmanlaştırma (Stratification) Sapmaları (`stratification_diagnostics`)
* En yüksek hedef oran sapması (`max_observed_deviation`): **`0.0102`** (`pothole`: `%68.98 / %15.27 / %15.75`, `alligator_crack`: `0.0023`, `transverse_crack`: `0.0060`, `longitudinal_crack`: `0.0072`).

## 3. Grup Split, SHA256 ve Perceptual Hash (`dHash`) Bulguları

* **Grup Metaverisi:** Kaynak dosya adlarında, alt dizinlerde veya XML etiketlerinde güvenilir sekans/çekim grubu bilgisi tespit edilmedi (`group_metadata_detected: false`, `cross_split_group_violations: 0`).
* **SHA256 Kesin Kopya:** Hazırlık öncesinde 1 kesin kopya ayıklandı; split sonrası split'ler arası SHA256 kopyası **`0`**.
* **dHash Yakın Kopya Adayları (`hamming_distance <= 6`):** **`3,956`** çift split'ler arasında aday olarak raporlandı (otomatik silme yapılmadı; örneklerde `China_Drone` gökyüzü/tepeli drone asfalt çekimleri ve ardışık yol kareleri görülmektedir).
