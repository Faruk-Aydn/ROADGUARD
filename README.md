# RoadGuard

Kamera, video veya görsel üzerinden yol hasarlarını (çukur ve çatlak) gerçek bir YOLO modeliyle tespit eden; olayları kanıt görselleriyle kaydeden, haritada gösteren ve açıklanabilir bakım önceliği üreten platform.

## Özellikler

| Alan | Durum |
|---|---|
| Görsel ve video yükleyerek analiz (kuyruklu, iptal edilebilir), açıkça etiketli DEMO modu | Çalışıyor |
| Bilgisayar kamerasından canlı analiz (MJPEG ile işlenmiş görüntü, ölçülen FPS ve gecikme, duraklat/devam/durdur) | Çalışıyor |
| ByteTrack takibi ve tekrarlanan tespit filtresi (`event_key` + `ON CONFLICT DO NOTHING`) | Çalışıyor |
| Kanıt görselleri (orijinal, işaretli, küçük resim) yetkili uç noktadan sunulur | Çalışıyor |
| Hasar Tespitleri: filtre, arama, sıralama, sayfalama, CSV dışa aktarma | Çalışıyor |
| Hasar Detayı: durum iş akışı (İncelenecek, Planlandı, Tamamlandı, Geçersiz), notlar, geçmiş | Çalışıyor |
| Bakım iş emri (ekip, planlanan tarih, tahmini/gerçekleşen maliyet) ve Bakım Planı sayfası (geciken işler) | Çalışıyor |
| Aynı noktadaki tespit geçmişi (15 m, öncelikteki tekrar bileşeniyle aynı yarıçap) | Çalışıyor |
| PDF hasar raporu: özet, en öncelikli kanıt görselleri, tespit listesi (Türkçe, filtrelere göre) | Çalışıyor |
| Türkçe kanıt etiketleri; yüklenen görsellerde çukur için TTA | Çalışıyor |
| Yakın çekim çukur modeli (P3) yüklenen görsellerde P1 ile birlikte | Çalışıyor |
| Araçta gerçek zamanlı tespit: telefon kamerası (IP Webcam) + canlı telefon GPS'i (GPSLogger), ~22 FPS | Çalışıyor ([kurulum](docs/arac-surus-kurulumu.md)) |
| Kayıttan gerçek zamanlı oynatma: GPS'li video çekildiği hızda, canlı kamera gibi işlenir ("Kayıt tekrarı" etiketiyle) | Çalışıyor ([kullanım](docs/arac-surus-kurulumu.md)) |
| Genel Bakış, Raporlama (Recharts) ve Hasar Haritası (Leaflet + OpenStreetMap) | Çalışıyor |
| GPS: video için GPX izi (tespit başına konum), elle koordinat veya görsel EXIF GPS | Çalışıyor |
| Bakım önceliği: şiddet, büyüklük ve aynı bölgede tekrar tespit (`config/priority.yaml`) | Çalışıyor |
| Model ve Sistem: ağırlık SHA256 doğrulaması, sınıf eşlemesi, worker durumu, son hatalar | Çalışıyor |
| JWT (httpOnly cookie) oturumları, CSRF koruması, giriş denemesi kilidi, ADMIN/OPERATOR rolleri ve kullanıcı yönetimi | Çalışıyor |

## Mimari

```
Tarayıcı (React)  ──HTTP──►  FastAPI (backend/)  ──SQL──►  PostgreSQL 16 (Docker)
      ▲                         │      ▲                         ▲
      │  MJPEG / canlı metrik   │      │ storage/live/s<id>/      │ iş kuyruğu (SKIP LOCKED)
      └─────────────────────────┘      │                          │
                                  Vision worker (backend/app/workers) ── roadguard_vision (vision/)
                                  YOLO + ByteTrack, modeli bir kez yükler, CUDA veya CPU
```

- **API** yüklemeyi doğrular, oturumu kuyruğa alır, sonuçları ve kanıtları yetki kontrolüyle sunar.
- **Worker** ayrı bir süreçtir. Kuyruktan iş alır, modeli bir kez yükler, işlenmiş kareleri `storage/live/` altına yazar ve sonuçları tek bir transaction içinde kaydeder.
- **Kamera** worker'ın çalıştığı bilgisayara bağlı olmalıdır. Windows'ta kamera Docker konteynerine aktarılamadığı için API ve worker Docker dışında çalışır.

Ayrıntılar: [docs/architecture.md](docs/architecture.md), [docs/a5-integration-architecture.md](docs/a5-integration-architecture.md).

## Kurulum (Windows PowerShell)

Gereksinimler: Python 3.11+, Node.js 22+, Docker Desktop. GPU kullanmak için NVIDIA sürücüsü ve CUDA destekli PyTorch gerekir.

```powershell
Copy-Item .env.example .env              # parolaları ve JWT_SECRET_KEY'i değiştirin
Copy-Item frontend\.env.example frontend\.env
docker compose up -d db                  # geliştirme veritabanı
.\scripts\setup.ps1                      # .venv + backend + vision[inference] + npm
cd backend
..\.venv\Scripts\alembic.exe upgrade head  # şema
..\.venv\Scripts\python.exe -m app.db.seed # .env'deki SEED_ADMIN_* ile yönetici oluşturur
cd ..
```

Model ağırlığı `models/weights/rdd2022-yolov8s.pt` konumunda olmalıdır. Bu dosya Git'e eklenmez ([scripts/download_model.py](scripts/download_model.py)). Ağırlığın SHA256 değeri [vision/configs/model_classes.yaml](vision/configs/model_classes.yaml) ile doğrulanır. Ağırlık yoksa sistem tespit üretmez.

## Veri Seti

Veri setleri bu depoda **yer almaz**; aşağıdaki bağlantılardan indirilir. Hepsi internetteki açık kaynaklardır. Tek istisna, kendi sürüş videomuzdan alınan 161 karedir (5. satır).

| # | Veri seti | Ne için kullanıldı? | Bağlantı |
|---|---|---|---|
| 1 | **RDD2022** (6 ülke, 47.420 yol görüntüsü; boyuna, enine, timsah sırtı çatlak ve çukur) | Hazır çatlak modelinin eğitim verisi; çukur modellerinin eğitimi ve doğrulaması | https://doi.org/10.6084/m9.figshare.21431547 · https://github.com/sekilab/RoadDamageDetector |
| 2 | **Bučko vd. çukur veri seti** (Slovakya, araç içi kamera; gündüz, akşam, gece, yağmur, gün batımı) | Çukur modeli P4'ün eğitimi, doğrulaması ve bağımsız testi | https://figshare.com/articles/figure/Potholes_dataset_with_YOLO_annotations/21214400 |
| 3 | **StreetSurfaceVis** (sokak görüntüleri, yüzey türü etiketli) | Yol yüzeyi sınıflandırıcısı; P4 için hasarsız (negatif) parke örnekleri | https://zenodo.org/records/11449977 |
| 4 | **Yakın çekim çukur fotoğrafları** (Roboflow, CC BY 4.0) | Yalnızca tek fotoğraf yüklemede kullanılan P3 modelinin eğitimi | https://universe.roboflow.com/project-ssayl/potholes-detection-d4rma · https://huggingface.co/datasets/Ryukijano/Pothole-detection-Yolov8 · https://huggingface.co/datasets/keremberke/pothole-segmentation |
| 5 | **Saha sürüşü** (kendi kaydımız, 21 Aralık 2026, Fırat Üniversitesi kampüsü, 1280×720) | P4 için 161 hasarsız parke karesi; ayrıca sahada deneme | İnternette yok; ayrı `VeriSeti` dosyasındadır |

### Çukur modeli P4'ün verisi

| Kaynak | Eğitim | Doğrulama | Bağımsız test |
|---|---:|---:|---:|
| RDD2022 (yalnızca çukur etiketleri) | 5.037 | 4.641 | – |
| Bučko araç videosu | 1.662 | 236 | 201 |
| StreetSurfaceVis (negatif) | 1.500 | – | – |
| Saha sürüşü (negatif) | 161 | – | – |
| **Toplam** | **8.360** | **4.877** | **201** |

- **Etiket biçimi:** YOLO (`sınıf x_merkez y_merkez genişlik yükseklik`, 0–1 arası). Negatif görüntülerin etiket dosyası boştur. Bučko setindeki rögar kapağı etiketleri çıkarılmıştır.
- **Bölme:** Bučko videoları video bazında bölünmüştür; aynı videonun kareleri iki kümeye birden düşmez. Gün batımı videosu yalnızca model seçildikten sonra, bir kez ölçülmüştür.
- **Yüzey sınıflandırıcısı:** eğitimde 16.692 (asfalt 8.320, parke 6.510, toprak 1.862), doğrulamada 776 görüntü. Eğitim sayısına yapay kaput eklenmiş kopyalar dahildir.
- **P3:** 5.037 RDD2022 görüntüsü ve 3.815 yakın çekim fotoğrafı.

### Veriyi hazırlama ve eğitim

İndirilen veriler `C:/RoadGuardData/` altına açılır. Beklenen klasör yolları ilgili betiklerin başında yazar ve parametreyle değiştirilebilir.

```powershell
# Çukur: RDD2022'den tek sınıflı küme -> P1 modeli
.venv\Scripts\python.exe -m scripts.training.build_pothole_specialist
.venv\Scripts\python.exe -m scripts.training.train_rdd2022 --config scripts/training/configs/rdd2022_pothole_specialist.yaml --experiment P1_pothole_specialist_640

# RDD2022 + Bučko + StreetSurfaceVis + saha kareleri -> P4 modeli
.venv\Scripts\python.exe -m scripts.training.build_pothole_v3 --field-negatives <saha karelerinin klasörü>
.venv\Scripts\python.exe -m scripts.training.train_rdd2022 --config scripts/training/configs/pothole_v3_p4.yaml --experiment P4_pothole_v3_640

# Yakın çekim fotoğrafları -> P3 modeli
.venv\Scripts\python.exe -m scripts.training.build_closeup_mix
.venv\Scripts\python.exe -m scripts.training.train_p2_closeup

# Yol yüzeyi sınıflandırma kümesi (YOLO11n-cls, 288 piksel)
.venv\Scripts\python.exe -m scripts.training.build_surface_v1
```

### Model ağırlıkları

Ağırlık dosyaları (`.pt`) da depoda yoktur. Hazır çatlak modeli şu komutla iner ve sistem yalnızca bu modelle de çalışır (`.env` içinde `VISION_FUSION_CONFIG_PATH` boş bırakılır; çukur tespiti bu durumda çok zayıftır):

```powershell
.venv\Scripts\python.exe -m scripts.download_model
```

Çukur modelleri (P1, P3, P4) ve yüzey sınıflandırıcısı yukarıdaki adımlarla eğitilir. Eğitilen dosyanın SHA256 değeri farklı çıkacağı için `vision/configs/` altındaki ilgili değer ve yol güncellenmelidir.

## Çalıştırma

Üç ayrı terminalde:

```powershell
.\scripts\dev-backend.ps1    # http://127.0.0.1:8000/api/docs
.\scripts\dev-worker.ps1     # görüntü işleme worker'ı ($env:VISION_DEVICE="cpu" ile CPU'ya zorlanabilir)
.\scripts\dev-frontend.ps1   # http://localhost:5173
```

## Sunum verisi (DEMO)

Harita ve panoları sunumdan önce doldurmak için örnek yol görsellerini gerçek worker'dan geçirin (worker çalışıyor olmalı):

```powershell
cd backend
..\.venv\Scripts\python.exe -m app.db.load_demo C:\RoadGuardData\RDD2022\prepared\pothole_specialist\images\val --count 40
```

Tespitler gerçek model çıktısıdır. Konumlar ise sunum için Ankara çevresinde kümelenmiş **sentetik** koordinatlardır (`--center`, `--radius-km`, `--spots` ile değiştirilebilir). Bu yüzden oturumlar DEMO olarak kaydedilir, arayüzde "DEMO" etiketiyle gösterilir ve Genel Bakış'ta ayrıca sayılır. Arayüzden de görsel veya videoyu "DEMO olarak işaretle" seçeneğiyle yükleyebilirsiniz.

## Test

```powershell
.\scripts\test-all.ps1
```

Bu betik test veritabanını (`db-test`, port 5433, tmpfs) başlatır. Ardından backend, vision ve eğitim/değerlendirme betiklerinin pytest testlerini, ruff, vitest, eslint ve production build adımlarını çalıştırır. Aynı kontroller GitHub Actions'ta da çalışır ([.github/workflows/ci.yml](.github/workflows/ci.yml)). Backend testleri SQLite değil, gerçek PostgreSQL kullanır.

**Tarayıcı (E2E) testleri:** Gerçek Chromium ile giriş, tüm sayfalar (masaüstü + mobil taşma kontrolü), CSV dışa aktarma, durum değiştirme + not ve harita kontrol edilir. Test kendi backend'ini ve derlenmiş frontend'ini başlatır; yalnızca `_test` ile biten veritabanında çalışır. Dev sunucularını (8000/4173) önce kapatın:

```powershell
.venv\Scripts\python.exe -m pip install -r e2e\requirements.txt; .venv\Scripts\python.exe -m playwright install chromium
cd frontend; npm run build; cd ..
.venv\Scripts\python.exe -m pytest e2e -q
```

## Model

**Araç içi canlı kullanım için önerilen yapılandırma `fusion_v2`** (`VISION_FUSION_CONFIG_PATH=vision/configs/fusion_v2.yaml`): çukur modeli P4 (Bučko araç videosu ve saha negatifleriyle ince ayar) canlı takipte yalnız yol bandını 960 px'te işler, yol yüzeyi sınıflandırıcısı parke taşı üzerinde çatlak alarmlarını susturur. Saha videosunda derin çukurların ikisi de bulundu, parkedeki yanlış alarmlar 11'den 0'a indi. Ayrıntı ve sınırlar: `docs/reports/saha-iyilestirme/README.md`. Aşağıdaki paragraf önceki üretim yapılandırması `fusion_v1`'i anlatır.

Üretimde iki model sınıf bazlı birleştirilir (`VISION_FUSION_CONFIG_PATH=./vision/configs/fusion_v1.yaml`): çatlaklar baseline `rdd2022-yolov8s.pt`'den, çukur ise temiz RDD2022 D40 etiketleriyle eğitilen tek sınıf uzman modelden (`pothole-specialist-p1.pt`) gelir. Eşikler doğrulama kümesinde kalibre edilmiştir. Yüklenen tekil görsellerde buna yakın çekim çukur modeli (`pothole-closeup-p3.pt`, CC BY 4.0 yakın çekim fotoğraflarıyla ince ayar) eklenir ve iki çukur modelinin kutuları NMS ile birleştirilir; canlı kamera/video yalnız P1 kullanır. Ayrıntı: `docs/reports/a6-5/p3_closeup_ensemble.json`.

| Ölçüt (RDD2022 internal_test, 4.641 görsel) | Baseline | **fusion_v1** |
|---|---:|---:|
| mAP@50 | 0.485 | **0.569** |
| Çatlak AP@50 (boyuna / enine / timsah) | 0.62 / 0.63 / 0.69 | 0.62 / 0.63 / 0.69 |
| Çukur AP@50 | 0.001 | **0.335** |
| Uçtan uca hız (RTX 3050, 1280×720) | 56 FPS | **31 FPS** |

Baseline'ın çukur sınıfı farklı RDD kodlarıyla eğitilmiş görünmektedir; analiz ve seçim süreci [docs/reports/a6-5/](docs/reports/a6-5/) altındadır. Ağırlıklar Git'e eklenmez; SHA256 değerleri `vision/configs/model_classes*.yaml` dosyalarında doğrulanır. Tüm metrikler ölçülmüş değerlerdir.

## Bilinen Sınırlamalar

- **Çukur tespiti:** Uzman model çukurlarda yüksek kesinlik sağlar ancak recall sınırlıdır (seçilen eşikte yaklaşık 0.29); küçük/uzak çukurlar kaçabilir. Tespitler bakım personelinin incelemesi içindir.
- **Konum:** Kamera kendi başına GPS sağlamaz. Konum; videoyla birlikte yüklenen GPX izinden (her tespit için video zamanına göre enterpolasyon), elle girilen koordinattan veya görselin EXIF verisinden gelir ve *yaklaşık araç konumudur* (kamera açısı/mesafe düzeltmesi yapılmaz). İzin kapsamadığı anlara ve konumsuz kayıtlara koordinat uydurulmaz; bunlar haritada değil, ayrı listede görünür.
- Sunum akışı: [docs/demo-runbook.md](docs/demo-runbook.md).
- **Canlı kamera:** Aynı anda tek kamera oturumu çalışabilir. Tespitler yaklaşık 15 saniyede bir veritabanına kaydedilir; bu nedenle beklenmedik bir kapanmada en fazla son birkaç saniyelik olay kaybolur.
- **Derinlik ve alan:** Tek RGB görüntüden gerçek derinlik veya alan ölçülemez. Büyüklük puanı, bounding box'ın kareye oranından türetilen göreli bir değerdir.
- **Öncelik puanı** açıklanabilir bir karar destek skorudur; mühendislik değerlendirmesinin yerini tutmaz. Güven skoru önceliğe dahil edilmez.
- İşlenen yüklemeler varsayılan olarak silinir (`DELETE_UPLOADS_AFTER_PROCESSING`); kanıt kareleri saklanır.
- Mobil uygulama kapsam dışıdır.

Lisanslar ve atıflar: [docs/licenses.md](docs/licenses.md).
