# RoadGuard — A6.2 Veri Seti Denetim Raporu

**Oluşturulma Zamanı (UTC):** `2026-12-01T14:36:03.763424+00:00`
**Denetim Durumu:** `dataset_missing`

## 1. Taranan Dizinler ve Beklenen Sınıf Şeması

- **Taranan Dizin:** `C:\Users\ASUS\OneDrive\Masaüstü\goruntuProje2\data\datasets`
- **Taranan Dizin:** `C:\Users\ASUS\OneDrive\Masaüstü\goruntuProje2\training\datasets`
- **Beklenen RoadGuard Sınıfları:**
  - `0`: `longitudinal_crack`
  - `1`: `transverse_crack`
  - `2`: `alligator_crack`
  - `3`: `pothole`

## 2. Denetim Sonucu

> [!WARNING]
> Depoda etiketli RDD2022 (`data.yaml`) veri seti bulunmadığından görsel/etiket istatistiği üretilmemiştir.

- Çalışma alanında YOLO formatlı etiketli RDD2022 veri seti (data.yaml) bulunmadı.
- Veri seti büyük (12.36 GB) olduğu için otomatik indirme yapılmadı.
- Önce resmi Figshare/CRDDC kaynağı indirildikten sonra `prepare_rdd2022.py` ile YOLO formatına çevrilip `run_dataset_audit.py --data ...` çalıştırılmalıdır.
