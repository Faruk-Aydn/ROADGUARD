# RoadGuard — A6.2.2 Veri Seti Kalite ve Split Güvenilirliği Raporu

**Oluşturulma Zamanı (UTC):** `2026-12-01T16:24:08.995270+00:00`
**Veri Seti Durumu:** `audited`

## 1. Split Adlandırma ve İzolasyon Sözleşmesi

- **`train` (%70):** Yalnızca model eğitimi için kullanılır.
- **`validation` (%15):** Epoch seçimi, model karşılaştırması (`yolov8s` vs `yolov8n`) ve `confidence_threshold` ayarı için kullanılır.
- **`internal_test` (%15):** Etiketli RDD2022 `train` havuzundan SHA256/grup izolasyonu ile ayrılan iç test kümesidir (`data.yaml` içinde `test: images/internal_test`). Resmî RDD2022 kör `test/` kümesi **değildir** ve eğitim/hiperparametre optimizasyonunda kullanılmaz.

## 2. Veri Sızıntısı ve Grup Kontrolü Mekanizmaları

- **SHA256 (Kesin Kopya):** Tam bayt eşleşmeleri hazırlıkta tekilleştirilir ve denetimde `duplicate_images_across_splits` / `duplicate_images_within_splits` olarak raporlanır.
- **Perceptual Hash (`dhash_64`):** Farklı çözünürlük veya JPEG sıkıştırmasına sahip benzer kareleri yakalamak için Hamming mesafesi `<= 6` eşiğiyle taranır (`etkin: True`). **Otomatik silme yapılmaz (`auto_delete: False`)**; yalnızca manuel inceleme adayı olarak raporlanır.
- **Çekim Grubu / Sekans İzolasyonu:** `prepare_rdd2022.py` sırasıyla XML etiketlerini (`<group>`, `<sequence>`, `<video_id>`, `<trip_id>`), alt dizin yapısını ve `seq/video/trip/clip` dosya ön eklerini kontrol eder. Grup bulunursa tüm grup atomik olarak tek split'e atanır; grup bilgisi yoksa raporda açıkça belirtilir.
- **Çok Etiketli Katmanlaştırma (Stratification):** Bir görsel/grup birden fazla hasar sınıfı içerdiğinde en nadir sınıfa öncelik verilir (`pothole > alligator_crack > transverse_crack > longitudinal_crack`). Her split sonundaki gerçek kutu dağılımı `stratification_diagnostics` alanında hedef oran sapmalarıyla ölçülür.

## 3. Gerçek Veri Seti Ölçüm Sonuçları

- **YAML:** `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\data.yaml`
- **Toplam Görsel / BBox:** `30944` / `45588`
- **Bozuk Görsel:** `0`
- **SHA256 Split İçi / Split Arası Kesin Kopya:** `0` / `0`
- **dHash Benzerlik Adayı (Manuel İnceleme):** `3956` (eşik <= `6`)
- **RoadGuard Sınıf Uyumu:** `True`

| Split | Görsel | Boş Etiket | Bozuk Görsel | Bozuk Satır | Toplam BBox |
|---|---:|---:|---:|---:|---:|
| train | 21662 | 8207 | 0 | 0 | 32004 |
| val | 4641 | 1759 | 0 | 0 | 6931 |
| test | 4641 | 1758 | 0 | 0 | 6653 |

### Perceptual Hash (dHash) Benzerlik Adayları

| Split A | Görsel A | Split B | Görsel B | Hamming Mesafesi |
|---|---|---|---|---:|
| train | `China_Drone_000032.jpg` | val | `China_Drone_001809.jpg` | 1 |
| train | `China_Drone_000034.jpg` | val | `China_Drone_000645.jpg` | 6 |
| train | `China_Drone_000034.jpg` | val | `China_Drone_001384.jpg` | 6 |
| train | `China_Drone_000034.jpg` | val | `China_Drone_001599.jpg` | 6 |
| train | `China_Drone_000034.jpg` | val | `China_Drone_001766.jpg` | 5 |
| train | `China_Drone_000034.jpg` | val | `China_Drone_002178.jpg` | 5 |
| train | `China_Drone_000040.jpg` | val | `China_Drone_000645.jpg` | 1 |
| train | `China_Drone_000040.jpg` | val | `China_Drone_001384.jpg` | 1 |
| train | `China_Drone_000040.jpg` | val | `China_Drone_001599.jpg` | 1 |
| train | `China_Drone_000040.jpg` | val | `China_Drone_001766.jpg` | 0 |
| train | `China_Drone_000040.jpg` | val | `China_Drone_002178.jpg` | 0 |
| train | `China_Drone_000047.jpg` | val | `China_Drone_000645.jpg` | 1 |
| train | `China_Drone_000047.jpg` | val | `China_Drone_001384.jpg` | 1 |
| train | `China_Drone_000047.jpg` | val | `China_Drone_001599.jpg` | 1 |
| train | `China_Drone_000047.jpg` | val | `China_Drone_001766.jpg` | 0 |
| train | `China_Drone_000047.jpg` | val | `China_Drone_002178.jpg` | 0 |
| train | `China_Drone_000062.jpg` | val | `China_Drone_001405.jpg` | 4 |
| train | `China_Drone_000062.jpg` | val | `China_Drone_001773.jpg` | 3 |
| train | `China_Drone_000066.jpg` | val | `China_Drone_000645.jpg` | 1 |
| train | `China_Drone_000066.jpg` | val | `China_Drone_001384.jpg` | 1 |
| train | `China_Drone_000066.jpg` | val | `China_Drone_001599.jpg` | 1 |
| train | `China_Drone_000066.jpg` | val | `China_Drone_001766.jpg` | 0 |
| train | `China_Drone_000066.jpg` | val | `China_Drone_002178.jpg` | 0 |
| train | `China_Drone_000095.jpg` | val | `China_Drone_000021.jpg` | 6 |
| train | `China_Drone_000095.jpg` | val | `China_Drone_001405.jpg` | 5 |
| train | `China_Drone_000095.jpg` | val | `China_Drone_001773.jpg` | 6 |
| train | `China_Drone_000117.jpg` | val | `China_Drone_000543.jpg` | 3 |
| train | `China_Drone_000117.jpg` | val | `China_Drone_001191.jpg` | 2 |
| train | `China_Drone_000117.jpg` | val | `China_Drone_001935.jpg` | 4 |
| train | `China_Drone_000134.jpg` | val | `China_Drone_001460.jpg` | 3 |
| train | `China_Drone_000140.jpg` | val | `China_Drone_001809.jpg` | 5 |
| train | `China_Drone_000143.jpg` | val | `China_Drone_001349.jpg` | 5 |
| train | `China_Drone_000143.jpg` | val | `China_Drone_001405.jpg` | 4 |
| train | `China_Drone_000143.jpg` | val | `China_Drone_002064.jpg` | 6 |
| train | `China_Drone_000144.jpg` | val | `China_Drone_000645.jpg` | 2 |
| train | `China_Drone_000144.jpg` | val | `China_Drone_001384.jpg` | 0 |
| train | `China_Drone_000144.jpg` | val | `China_Drone_001599.jpg` | 2 |
| train | `China_Drone_000144.jpg` | val | `China_Drone_001766.jpg` | 1 |
| train | `China_Drone_000144.jpg` | val | `China_Drone_002178.jpg` | 1 |
| train | `China_Drone_000159.jpg` | val | `China_Drone_001138.jpg` | 6 |
| train | `China_Drone_000166.jpg` | val | `China_Drone_000313.jpg` | 4 |
| train | `China_Drone_000169.jpg` | val | `China_Drone_001332.jpg` | 5 |
| train | `China_Drone_000169.jpg` | val | `China_Drone_002276.jpg` | 6 |
| train | `China_Drone_000173.jpg` | val | `China_Drone_001399.jpg` | 5 |
| train | `China_Drone_000173.jpg` | val | `China_MotorBike_000946.jpg` | 5 |
| train | `China_Drone_000179.jpg` | val | `China_Drone_001809.jpg` | 0 |
| train | `China_Drone_000183.jpg` | val | `China_Drone_000274.jpg` | 6 |
| train | `China_Drone_000197.jpg` | val | `China_Drone_000975.jpg` | 5 |
| train | `China_Drone_000236.jpg` | val | `China_Drone_000176.jpg` | 5 |
| train | `China_Drone_000236.jpg` | val | `China_Drone_001185.jpg` | 4 |

## 4. Hazırlık Özeti (`preparation_summary.json`)

- **Eşlenmeyen Sınıf Politikası:** `exclude`
- **Grup Metaverisi Tespiti:** `False` — Kaynak dosya adlarında, alt dizinlerde veya XML metaverisinde güvenilir çekim grubu/sekans bilgisi bulunamadı; görseller tekil birim olarak bölündü ve sızıntı kontrolü SHA256 + dHash ile desteklendi.
- **Split Arası Grup İhlali:** `0`
- **Maks. Katmanlaştırma Oran Sapması:** `0.0102`

