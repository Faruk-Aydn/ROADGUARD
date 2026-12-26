# RoadGuard — Lisans Envanteri ve Doğrulama Durumu

> [!IMPORTANT]
> Bu doküman yalnızca teknik envanter ve beyan edilen lisans bilgilerini listeler; **hukuki görüş veya kesin hukuki yorum içermez**.
> Akademik kullanım, kaynak/ikili dağıtım, ağ üzerinden hizmet sunma (SaaS) ve olası ticari kullanım senaryolarındaki lisans yükümlülükleri, ilgili lisans metinleri üzerinden ve gerektiğinde hukuki danışmanlık alınarak **ayrıca doğrulanmalıdır**.

## Bileşen Bazlı Lisans Tablosu

| Bileşen | Rolü | Beyan Edilen Lisans | Kaynak | Doğrulama Durumu | Notlar |
|---|---|---|---|---|---|
| **Ultralytics (`ultralytics==8.4.223`)** | YOLO çıkarım/takip kütüphanesi | AGPL-3.0 (Ultralytics ayrıca ticari Enterprise lisans seçeneği sunmaktadır) | Kurulu paket metadata'sı (`importlib.metadata`) | **Teyit edildi** (`AGPL-3.0`, A4.1/A4.2) | Ticari dağıtım/SaaS notu aşağıdadır |
| **Model ağırlıkları (`dronefreak/rdd2022-yolov8s`)** | Ön eğitimli yol hasarı tespit ağırlıkları | AGPL-3.0 (Hugging Face model kartında beyan edilen) | Hugging Face API & `models/weights/rdd2022-yolov8s.pt` | Model kartı API + SHA256 doğrulandı | SHA256: `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55` |
| **Model ağırlıkları (`dronefreak/rdd2022-yolov8n`)** | A5 benchmark karşılaştırma adayı | AGPL-3.0 (Hugging Face model kartında beyan edilen) | Hugging Face API (`dronefreak/rdd2022-yolov8n`) | Kart bilgisi doğrulandı | A5'te indirilip SHA256 kaydedilecek |
| **RDD2022 Veri Seti** | Değerlendirme/doğrulama veri seti | Resmî kaynaktaki lisans metni esas alınacak | `https://github.com/sekilab/RoadDamageDetector` ve Figshare DOI `10.6084/m9.figshare.21431547` | **Henüz doğrulanmadı** (A5'te birincil kaynaktan okunup güncellenecek) | Lisansı incelenmeden veri seti projeye dahil edilmez |
| **Örnek Test Görseli (`rdd2022_showcase.jpg`)** | A4.2 geliştirici test görseli | `dronefreak/rdd2022-yolov8s` deposu içinde yayımlanan örnek görsel (AGPL-3.0 repo) | Hugging Face `dronefreak/rdd2022-yolov8s` | Yalnızca yerel geliştirme testi (`data/samples/`, Git'e eklenmez) | Üretim demo videosu A5'te seçilecek |
| **Bučko vd. Slovak çukur veri seti (`Potholes_dataset.zip`)** | P4 çukur modeli eğitimi (5 video) + ayrık doğrulama/test videoları | figshare lisans alanı **boş**; yazarlar yalnızca makaleye atıf istiyor | figshare; makale: Bučko vd., "Computer Vision Based Pothole Detection under Challenging Conditions", Sensors 2022, 22(22), 8878, DOI `10.3390/s22228878` | Lisans alanı figshare API'den okundu: boş (2026-12-22) | Akademik kullanım + zorunlu atıf varsayımıyla kullanıldı. Ticari kullanımdan önce yazarlardan yazılı izin alınmalı. Rögar kapağı (sınıf 1) etiketleri atıldı |
| **StreetSurfaceVis v1.0** | P4 parke/arnavut kaldırımı negatifleri + yüzey sınıflandırıcısı (`surface_v1`) eğitimi | CC BY-SA 4.0 | Zenodo (Kapp vd., StreetSurfaceVis, Scientific Data 2025), görüntüler Mapillary | Araştırma departmanı raporunda Zenodo kaydından okundu (2026-12-22); yayın öncesi yeniden kontrol edilecek | Atıf zorunlu; türetilmiş veri setleri (`pothole_v3`, `surface_v1`) dağıtılırsa aynı lisansla (SA) dağıtılmalı. Yalnız yerel `C:/RoadGuardData` altında tutuluyor |
| **Yakın çekim çukur fotoğrafları (Roboflow)** | P3 yakın çekim çukur modelinin eğitimi | CC BY 4.0 | Roboflow Universe `project-ssayl/potholes-detection-d4rma` ve `imacs-pothole-detection-wo8mu/pothole-detection-irkz9` (Hugging Face `keremberke/pothole-segmentation` üzerinden) | Dışa aktarım dosyalarındaki lisans bilgisinden okundu | Atıf zorunlu |
| **Ultralytics `yolo11n-cls.pt`** | Yüzey sınıflandırıcısının başlangıç ağırlıkları | AGPL-3.0 | Ultralytics GitHub assets | Ultralytics ile aynı lisans | Ultralytics AGPL notu bunu da kapsar |
| **OpenStreetMap Harita Karoları** | Hasar Haritası altlık haritası | Veri: ODbL; Karo sunucusu kullanım politikası ayrıca geçerli | `https://www.openstreetmap.org/copyright` | Başlangıç tespiti | Harita arayüzünde OpenStreetMap atfı zorunlu gösterilecek; A9'da teyit edilecek |
| **Diğer Python & npm Bağımlılıkları** | Backend, Vision ve Frontend paketleri | Paket başına (MIT, BSD, Apache-2.0 vb.) | Lock dosyaları / paket metadata'ları | A10'da otomatik döküm (`pip-licenses` / npm lisans taraması) ile doğrulanacak | — |

## Ticari Ürün ve Dağıtım Değerlendirme Notu (AGPL-3.0)

RoadGuard şu an akademik/belediye prototipi olarak geliştirilmektedir; ancak ileride ticari bir ürüne veya SaaS hizmetine dönüşmesi durumunda aşağıdaki teknik ve lisans hususları ayrıca hukuki incelemeden geçirilmelidir:

1. **Ağ üzerinden kullanım (SaaS) ve dağıtım:** `ultralytics` kütüphanesi ve `dronefreak/rdd2022-yolov8*` ağırlıkları AGPL-3.0 ile yayımlanmıştır. AGPL-3.0 koşulları, yazılımın değiştirilmiş/bağlı biçimde ağ üzerinden kullanıcılara sunulması senaryolarında dahi kaynak kod paylaşım yükümlülükleri doğurabilmektedir; bu kapsam hukuki danışmanlıkla doğrulanmalıdır.
2. **Ticari lisans seçeneği:** Kapalı kaynak ticari dağıtım planlanırsa Ultralytics'in sunduğu ticari (Enterprise) lisans koşulları veya açık izinli (MIT/Apache-2.0) alternatif modeller/çıkarım motorları (ör. ONNX Runtime + permissively-licensed tespit mimarisi) değerlendirilmelidir.
3. **Mimari önlem (`BaseDetector`):** RoadGuard görüntü işleme paketi, çıkarım motorunu [BaseDetector](file:///c:/Users/ASUS/OneDrive/Masaüstü/goruntuProje2/vision/roadguard_vision/detectors/base.py) soyut sınıfının arkasında izole eder. Bu sayede ileride ticari geçiş gerekirse yalnızca dedektör sınıfı değiştirilerek tüm takip, olay tekilleştirme, kanıt ve backend katmanları korunabilir.

## Aşama Takibi

- **A1:** İlk envanter oluşturuldu.
- **A4.2:** `ultralytics 8.4.223` (`AGPL-3.0`) teyit edildi, `rdd2022-yolov8s.pt` SHA256 kaydedildi, ticari/dağıtım mimari notu eklendi.
- **A5:** `rdd2022-yolov8n` ağırlığı, RDD2022 birincil veri seti lisansı ve demo/benchmark video lisansları eklenecek.
- **Çukur iyileştirme (2026-12-22):** Bučko Slovak çukur seti, StreetSurfaceVis ve `yolo11n-cls` eklendi.
- **A10:** Tüm Python ve npm bağımlılıklarının tam lisans çıktısı eklenecek.
