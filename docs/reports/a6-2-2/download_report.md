# RoadGuard — A6.2.2 RDD2022 İndirme Raporu

**Oluşturulma Zamanı (UTC):** `2026-12-01T15:17:49.586088+00:00`
**Veri Seti Kök Dizini (OneDrive Dışı):** `C:\RoadGuardData\RDD2022`

## 1. Resmî Kaynak ve Lisans

* **Veri Seti:** `RDD2022 - The multi-national Road Damage Dataset released through CRDDC'2022`
* **Resmî Figshare DOI:** `10.6084/m9.figshare.21431547.v1` (`https://api.figshare.com/v2/articles/21431547`)
* **Lisans:** `CC BY 4.0`

## 2. Disk Durumu (OneDrive Dışı Doğrulama)

| Aşama | `C:\` Toplam (GB) | `C:\` Kullanılan (GB) | `C:\` Boş Alan (GB) |
|---|---:|---:|---:|
| İndirme Öncesi | 475.42 | 364.56 | **110.86** |
| İndirme Sonrası | 475.42 | — | **98.26** |
| Açma Sonrası | 475.42 | — | **74.51** |
| YOLO Hazırlama Sonrası | 475.42 | 417.21 | **58.21** |

* `C:\RoadGuardData\RDD2022` yolunun OneDrive dışında olduğu `ensure_safe_target_root` ile doğrulanmıştır (`outside_onedrive: true`).

## 3. İndirilen Resmî Dosyalar ve MD5 Doğrulaması

| Dosya | Beklenen Boyut (Bayt) | Gerçek Boyut (Bayt) | Figshare MD5 | Durum | Yeniden Deneme |
|---|---:|---:|---|---|---:|
| `RDD2022_released_through_CRDDC2022.zip` | 13,264,172,619 (`12.35 GB`) | 13,264,172,619 | `b62bd51d2ffcfaa76c60f234f0cc2bb3` | `downloaded_verified` | 0 |
| `File_List_CRDDC_RDD2022.txt` | 3,250,534 | 3,250,534 | `08993a6e2bca4a841c2f37b526e52d96` | `downloaded_verified` | 0 |
| `Directory_Structure_CRDDC_RDD2022.txt` | 1,161 | 1,161 | `96dadd450b1122b9c798fac54207ea04` | `downloaded_verified` | 0 |
| `label_map.pbtxt` | 127 | 127 | `1c2f8cabf4217798538989ebe203db2e` | `downloaded_verified` | 0 |

* İndirme `.part` geçici dosyası + HTTP `Range` devam mekanizmasıyla (`download_rdd2022.py`) gerçekleştirilmiş, tüm dosyaların boyut ve Figshare `computed_md5` özetleri %100 eşleşmiştir.
