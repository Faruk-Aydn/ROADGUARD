# RoadGuard — A6.2.2 Arşiv Doğrulama ve Çıkarma Raporu

**Oluşturulma Zamanı (UTC):** `2026-12-01T15:37:46.818871+00:00`
**Çıkarma Dizini:** `C:\RoadGuardData\RDD2022\extracted\RDD2022`
**Korunan Arşiv Dizini:** `C:\RoadGuardData\RDD2022\raw\` ve `C:\RoadGuardData\RDD2022\raw\countries\`

## 1. İki Katmanlı Arşiv Yapısı ve Güvenlik Kontrolleri

* Resmî Figshare ana arşivi (`RDD2022_released_through_CRDDC2022.zip`, `13,264,172,619` bayt) içinde sıkıştırılmamış olarak **7 adet ülke ZIP arşivi** yer almaktadır (`uncompressed_total_bytes: 13,264,171,649`).
* Hem ana arşiv hem de 7 ülke arşivi üzerinde:
  * `ZipFile.testzip()` ile tüm girdilerin CRC32 sağlaması (`crc_test_passed: true`) doğrulandı.
  * Path traversal (`..`, mutlak yol, sürücü harfi) denetimi uygulandı.
  * Kontrolsüz üzerine yazma koruması etkinleştirildi; orijinal ana ZIP `raw/` altında, çıkarılan 7 ülke ZIP'i ise `raw/countries/` altında korundu.

## 2. Ülke Arşivi Bazlı CRC ve Dosya Dağılımı

| Ülke Arşivi | ZIP Boyutu (Bayt) | CRC | Toplam Dosya | Görsel Sayısı | XML Sayısı | `train` Dosyası | `test` Dosyası (Etiketsiz) |
|---|---:|---|---:|---:|---:|---:|---:|
| `China_Drone.zip` | 160,193,541 | `PASS` | 4,802 | 2,401 | 2,401 | 4,802 | 0 |
| `China_MotorBike.zip` | 192,030,116 | `PASS` | 4,454 | 2,477 | 1,977 | 3,954 | 500 |
| `Czech.zip` | 257,117,218 | `PASS` | 6,367 | 3,538 | 2,829 | 5,658 | 709 |
| `India.zip` | 526,709,145 | `PASS` | 17,371 | 9,665 | 7,706 | 15,412 | 1,959 |
| `Japan.zip` | 1,072,598,857 | `PASS` | 23,639 | 13,133 | 10,506 | 21,012 | 2,627 |
| `Norway.zip` | 10,611,186,814 | `PASS` | 18,362 | 10,201 | 8,161 | 16,322 | 2,040 |
| `United_States.zip` | 444,335,958 | `PASS` | 10,810 | 6,005 | 4,805 | 9,610 | 1,200 |
| **Toplam** | **13,264,171,649** | **7/7 PASS** | **85,805** | **47,420** | **38,385** | **76,770** | **9,035** |

* Çıkarma sonrası kalan disk boş alanı: **`74.51 GB`**.
