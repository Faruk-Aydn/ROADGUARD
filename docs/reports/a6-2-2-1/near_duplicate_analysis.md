# RoadGuard — A6.2.2.1 Near-Duplicate ve Split Leakage Son Kontrol Raporu

**Analiz Zamanı (UTC):** `2026-12-01T16:44:32.218501+00:00`
**İncelenen Veri Seti:** `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo` (salt-okunur denetim; hiçbir dosya silinmedi/değiştirilmedi)
**Referans Raporlar:** `docs/reports/a6-2-2/dataset_quality_report.json`, `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\preparation_summary.json`

---

## 1. Gerçek Disk Dosya Sayıları ve Rapor Uzlaştırması

Disk üzerindeki tüm görsel (`images/`) ve YOLO etiket (`labels/`) dosyaları yeniden sayılmış ve önceki raporlarla bire bir doğrulama yapılmıştır:

| Split | Disk Görsel | Disk Etiket (`.txt`) | `dataset_quality_report.json` | `preparation_summary.json` | Uyum |
|---|---:|---:|---:|---:|---|
| `train` | 21,662 | 21,662 | 21,662 (`train`) | 21,662 (`train`) | %100 |
| `validation` | 4,641 | 4,641 | 4,641 (`val`) | 4,641 (`validation`) | %100 |
| `internal_test` | 4,641 | 4,641 | 4,641 (`test`) | 4,641 (`internal_test`) | %100 |
| **Toplam** | **30,944** | **30,944** | **30,944** | **30,944** | **Eşit (`matches_exact: true`)** |

---

## 2. SHA256 Kesin Kopya Doğrulaması

Tüm `30,944` görsel üzerinde SHA256 özeti yeniden hesaplanmıştır:

* **Split içi SHA256 tekrarı:** `train: 0`, `validation: 0`, `internal_test: 0`
* **Split arası SHA256 kesini sızıntısı:**
  * `train <-> validation`: **`0`**
  * `train <-> internal_test`: **`0`**
  * `validation <-> internal_test`: **`0`**
* **Sonuç:** Bayt düzeyinde kesin kopya sızıntısı **`0`**'dır. Hazırlama öncesi tespit edilen `1` adet ham kopya `prepare_rdd2022.py` tarafından tekilleştirilmiştir.

---

## 3. `--phash-threshold` Bayrağı Kaynak Kod Denetimi (`dHash` vs `pHash`)

Kaynak kod ([dataset_audit.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/dataset_audit.py) ve [run_dataset_audit.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/run_dataset_audit.py)) doğrudan incelenmiştir:

* CLI bayrağının adı `--phash-threshold` (varsayılan `6`) olmasına karşın, arkasında gerçekte çalıştırılan fonksiyon `compute_dhash64` (**64-bit Difference Hash — dHash**) algoritmasıdır (DCT tabanlı `pHash` değildir).
* `compute_dhash64`, görüntüyü `9x8` gri ölçeğe indirgeyip yatay komşu piksel farklarından (`pixels[:, 1:] > pixels[:, :-1]`) 64 bitlik imza üretir; `run_dataset_audit.py` yardım metninde de `(dHash 64-bit)` olarak belirtilmiştir.
* `audit_yolo_dataset` fonksiyonu `near_duplicate_candidates_across_splits` sayacında **yalnızca farklı split'ler arasındaki** çiftleri tarar (`train<->val`, `train<->test`, `val<->test`); aynı split içindeki `dHash` benzerliklerini bu sayaç içerisine katmaz.
* **Not:** Bu aşamada gereksiz kod değişikliği yapılmamıştır; ancak sonraki temizlikte CLI bayrağının `--dhash-threshold` şeklinde adlandırılması/eşanlamlı eklenmesi okunabilirliği artıracaktır.

---

## 4. `3,956` dHash Adayının Split İçi / Split Arası ve Çift Dağılımı

* `dataset_quality_report.json`'da raporlanan **`3,956`** çiftin **tamamı farklı split'ler arasındadır**:

| Karşılaştırma Çifti | Aday Sayısı (`dHash <= 6`) | Pay (%) |
|---|---:|---:|
| `train <-> validation` | **1,716** | %43.38 |
| `train <-> internal_test` | **1,873** | %47.35 |
| `validation <-> internal_test` | **367** | %9.28 |
| **Toplam Split Arası Aday** | **3,956** | **%100** |

* **Karşılaştırma İçin — Aynı Split İçi `dHash <= 6` Çiftleri (önceki raporda sayılmayan):**
  * `train` içi: **`4,422`** çift (`d=0: 80`, `d=1: 127`, `d=2: 194`, `d=3: 318`, `d=4: 616`, `d=5: 1,117`, `d=6: 1,970`)
  * `validation` içi: **`179`** çift (`d=0: 2`, `d=1: 13`, `d=2: 10`)
  * `internal_test` içi: **`185`** çift (`d=0: 2`, `d=1: 1`, `d=2: 8`)
  * **Toplam split içi:** **`4,786`** çift (`train`+`val`+`internal_test` genelinde toplam `8,742` `dHash <= 6` çifti).

### Split Başına Etkilenen Benzersiz Görsel Oranları

| Split | Aday Çiftlerde Yer Alan Benzersiz Görsel | Split Toplamı | Etkilenme Oranı |
|---|---:|---:|---:|
| `train` | 1,787 | 21,662 | **%8.25** |
| `validation` | 652 | 4,641 | **%14.05** |
| `internal_test` | 672 | 4,641 | **%14.48** |

> Bu bulgu önemlidir: `validation` kümesinin **%85.95**'i ve `internal_test` kümesinin **%85.52**'si split'ler arası hiçbir `dHash <= 6` adayında yer almamaktadır.

---

## 5. Hamming Mesafesi Dağılımı (`0..6`)

| Hamming Mesafesi | `train<->validation` | `train<->internal_test` | `validation<->internal_test` | Toplam (`3,956`) |
|---:|---:|---:|---:|---:|
| **0** | 41 | 13 | 3 | **57** (%1.44) |
| **1** | 70 | 35 | 6 | **111** (%2.81) |
| **2** | 87 | 81 | 16 | **184** (%4.65) |
| **3** | 123 | 156 | 37 | **316** (%7.99) |
| **4** | 221 | 266 | 52 | **539** (%13.62) |
| **5** | 407 | 440 | 89 | **936** (%23.66) |
| **6** | 767 | 882 | 164 | **1,813** (%45.83) |

* Adayların **`%69.49`**'u (`2,749 / 3,956`) sınır değerleri olan `Hamming = 5` ve `6` mesafesinde yoğunlaşmaktadır; en kritik `Hamming = 0..1` çiftleri ise **`168`** adettir (`57 + 111`, yani adayların `%4.25`'i).

---

## 6. Aynı Sahne vs Benzer Yol Dokusu Ayrımı (İkincil Piksel Analizi)

Yalnızca `dHash` tekdüze asfalt karelerinde (özellikle havadan dik çekilen `China_Drone` veya ülkeler arası görüntülerde) sahte eşleşme verebildiğinden, **`3,956` çiftin tamamında** `64x64` gri ölçekli ikincil piksel karşılaştırması (`MAE [0..255]` ve `Pearson r`) çalıştırılmıştır:

| Risk Kategorisi | Ölçüt | `train<->val` | `train<->internal_test` | `val<->internal_test` | Toplam |
|---|---|---:|---:|---:|---:|
| **Yüksek Risk (Muhtemel Aynı Sahne / Ardışık Kare)** | Aynı ülke + `r >= 0.85` + `MAE <= 20` | 827 | 824 | 168 | **1,819** (%45.98) |
| **Orta Risk (Benzer Yol Sahnesi)** | Aynı ülke + `0.70 <= r < 0.85` + `MAE <= 30` | 450 | 491 | 97 | **1,038** (%26.24) |
| **Düşük Risk (Genel Yol Dokusu / Farklı Ülke Çakışması)** | Farklı ülke (`335` çift) veya düşük korelasyon (`764` çift) | 439 | 558 | 102 | **1,099** (%27.78) |

### Ülke Bazlı Dağılım (Öne Çıkanlar)
* **En yüksek aday yoğunluğu:** `India<->India` (`1,244`, yüksek risk `602`), `Norway<->Norway` (`1,168`, yüksek risk `658`), `China_Drone<->China_Drone` (`621`, ancak `322` tanesi düşük korelasyonlu tekdüze asfalt çakışması, yalnızca `159` yüksek risk), `China_MotorBike<->China_MotorBike` (`401`, yüksek risk `268`), `Czech` (`78`), `United_States` (`70`), `Japan` (`39`).
* **Farklı ülkeler arası çakışma (`335` çift):** Örneğin `China_Drone<->India` (`165`), `China_Drone<->China_MotorBike` (`37`), `India<->United_States` (`37`) — bunlar fiziksel olarak aynı kare olma ihtimali sıfır olan salt `dHash` doku çakışmalarıdır.
* Somut örnek çiftler için bkz. [sample_candidate_pairs.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-2-2-1/sample_candidate_pairs.md).

---

## 7. `group_metadata_detected=false` Bulgunun Anlamı

* RDD2022 kaynak arşivlerindeki görsel dosya adları yalnızca `<Country>_<6_hane>.jpg` biçimindedir ve VOC XML dosyalarında `<sequence>`, `<video_id>`, `<trip_id>` veya sürüş oturumu alanı **bulunmamaktadır**.
* Bu nedenle `prepare_rdd2022.py` sahte grup uydurmak yerine `group_metadata_detected: false` döndürmüştür.
* Bunun bilimsel anlamı şudur: Bazı ülkelerde (`Norway`, `India`, `China_MotorBike`, `China_Drone`) aynı sürüş sekansından veya sabit drone/kamera noktasından art arda çekilmiş ancak farklı dosya numaraları almış kareler farklı split'lere düşebilmektedir (`1,819` yüksek riskli çift bunu doğrulamaktadır, örn. `Norway_005493.jpg` vs `Norway_005373.jpg`: `d=0`, `r=0.9892`).

---

## 8. A6.3 Değerlendirmesine Geçiş Kararı ve Gerekçe

**Karar: A6.3 Model Baseline Değerlendirmesi İçin UYGUN (`CONDITIONAL GO`)**

1. **A6.3 Baseline (Mevcut `rdd2022-yolov8s.pt` Ölçümü) Güvenlidir:**
   * A6.3'ün ilk adımı olan mevcut üretim ağırlığının (`dronefreak/rdd2022-yolov8s`) doğrulama ölçümü için `train<->val` split sızıntısı bu ağırlığı eğitmemiş olduğumuzdan baseline `mAP50`/`Recall`/`Pothole` skorunu yapay şişirmez (not: `dronefreak` checkpoint'inin kendisinin harici RDD2022 üzerinde eğitilmiş olması ayrı, zaten bilinen bir durumdur).
   * Tüm görseller ve etiketler diskte bire bir doğrulanmış (`30,944` görsel, `0` bozuk dosya, `0` SHA256 kesin kopya, `%100` sınıf sırası uyumu), `validation` (`4,641`) ve `internal_test` (`4,641`) katmanları hazırdır.
2. **İleri Fine-Tuning İçin Dikkat Notu:**
   * İleride `train` split'i üzerinde yeni model eğitimi (fine-tuning) yapıldığında, `validation` ve `internal_test` kümelerinin yaklaşık `%8–%14` arasındaki bir bölümü (`652 / 4,641` ve `672 / 4,641` benzersiz görsel aday kümesi; yüksek riskli çiftler `827` ve `824`) eğitimdeki çok yakın/ardışık yol sahnelerine benzeyebilir.
   * Bu risk nedeniyle **hiçbir görsel otomatik silinmemeli**, ancak fine-tuning değerlendirmesinde metriklerin yalnızca genel `validation` skoruyla değil, gerekirse bu `high_risk` adaylarının dışlandığı temiz alt küme üzerindeki duyarlılık ölçümüyle birlikte raporlanması önerilir.
