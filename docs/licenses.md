# RoadGuard — Lisans Envanteri ve Doğrulama Durumu

> [!IMPORTANT]
> Bu doküman yalnızca teknik envanter ve beyan edilen lisans bilgilerini listeler; **hukuki görüş veya kesin hukuki yorum içermez**.
> Akademik kullanım, kaynak/ikili dağıtım, ağ üzerinden hizmet sunma (SaaS) ve olası ticari kullanım senaryolarındaki lisans yükümlülükleri, ilgili lisans metinleri üzerinden ve gerektiğinde hukuki danışmanlık alınarak **ayrıca doğrulanmalıdır**.

## Bileşen Bazlı Lisans Tablosu

| Bileşen | Rolü | Beyan Edilen Lisans | Kaynak | Doğrulama Durumu | Notlar |
|---|---|---|---|---|---|
| **Ultralytics (`ultralytics`)** | YOLO çıkarım/takip kütüphanesi | AGPL-3.0 (ayrıca Ultralytics tarafından ticari Enterprise lisansı sunulduğu belirtilir) | Ultralytics GitHub deposu / PyPI paket metadata'sı | Kurulum (A4/A5) sırasında paket metadata'sından teyit edilecek | — |
| **Model ağırlıkları (`dronefreak/rdd2022-yolov8s`, `dronefreak/rdd2022-yolov8n`)** | Ön eğitimli yol hasarı tespit ağırlıkları | AGPL-3.0 (Hugging Face model kartında beyan edilen) | Hugging Face API & model kartı (`dronefreak/rdd2022-yolov8s`, `dronefreak/rdd2022-yolov8n`) | Model kartı API ile doğrulandı; yükümlülükler ayrıca doğrulanmalı | A5'te SHA256 hash değeri kaydedilecek |
| **RDD2022 Veri Seti** | Değerlendirme/doğrulama veri seti | Resmî kaynaktaki lisans metni esas alınacak (Figshare / resmî depo) | `https://github.com/sekilab/RoadDamageDetector` ve Figshare DOI `10.6084/m9.figshare.21431547` | **Henüz doğrulanmadı** (A5'te birincil kaynaktan okunup güncellenecek) | Lisansı incelenmeden veri seti projeye dahil edilmez |
| **Demo / Test Videoları** | Canlı analiz demo ve benchmark videoları | Kullanılacak kaynağa göre değişir | A5'te seçildiğinde belirlenecek | **Henüz seçilmedi** | Lisansı ve kullanım izni belgelenmemiş video kullanılmaz |
| **OpenStreetMap Harita Karoları** | Hasar Haritası altlık haritası | Veri: ODbL; Karo sunucusu kullanım politikası ayrıca geçerlidir | `https://www.openstreetmap.org/copyright` | Başlangıç tespiti | Harita arayüzünde OpenStreetMap atfı zorunlu gösterilecek; kullanım politikası A9'da teyit edilecek |
| **Diğer Python & npm Bağımlılıkları** | Backend, Vision ve Frontend paketleri | Paket başına (MIT, BSD, Apache-2.0 vb.) | Lock dosyaları / paket metadata'ları | A10'da otomatik döküm (`pip-licenses` / npm lisans taraması) ile doğrulanacak | — |

## Aşama Takibi

- **A1:** Bu envanter oluşturuldu.
- **A5:** `ultralytics` paket metadata'sı, RDD2022 birincil lisans metni, indirilen ağırlıkların SHA256 özeti ve test/demo video lisansları bu dosyaya işlenecek.
- **A10:** Tüm Python ve npm bağımlılıklarının tam lisans çıktısı eklenecek.
