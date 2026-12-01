# RoadGuard — A6.2.1 Veri Seti Dönüştürücü ve Split Güvenilirliği Raporu

**Oluşturulma Zamanı (UTC):** `2026-12-01T14:43:10.378052+00:00`
**Veri Seti Durumu:** `dataset_missing`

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

> [!WARNING]
> Depoda indirilmiş/hazırlanmış RDD2022 (`data.yaml`) bulunmadığı için bu raporda gerçek görsel, kutu, ülke, SHA256 veya dHash sayısı üretilmemiştir.

- Çalışma alanında YOLO formatlı etiketli RDD2022 veri seti (data.yaml) bulunmadı.
- Veri seti büyük (12.36 GB) olduğu için otomatik indirme yapılmadı.
- Önce resmi Figshare/CRDDC kaynağı indirildikten sonra `prepare_rdd2022.py` ile YOLO formatına çevrilip `run_dataset_audit.py --data ...` çalıştırılmalıdır.
