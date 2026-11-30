# RoadGuard — Sistem Mimarisi ve Geliştirme Planı

Kaynak şartnameler: `prd.md` (PRD v2.1) ve `prd2.md` (UI/UX Uygulama Talimatları).

## 0. Ortam incelemesi (başlangıç durumu)

| Bileşen | Durum | Etkisi |
|---|---|---|
| Python | 3.11.5 | PRD (3.11+) ile uyumlu |
| Node / npm | 22.15 / 10.9 | Vite + React için yeterli |
| Git | 2.48 | — |
| GPU | RTX 3050 Laptop, 4 GB VRAM | CUDA ile çıkarım/eğitim mümkün; küçük model (n/s) ve küçük batch tercih edilir |
| Docker / PostgreSQL | Kurulum kullanıcı tarafından yapılacak | `docker-compose.yml` ile `db` ve `db-test` hazırlanmıştır |
| Eğitilmiş yol hasarı modeli | A5'te entegre edilecek | Model hazır olana kadar sistem “Model yüklenmedi” der; sahte tespit üretmez |

---

## 1. Nihai proje klasör yapısı

```text
roadguard/
├── backend/                        # FastAPI uygulaması (API + canlı analiz yöneticisi)
│   ├── app/
│   │   ├── main.py                 # App factory, middleware, router bağlama
│   │   ├── api/
│   │   │   ├── deps.py             # DB session, current_user, rol kontrolü
│   │   │   └── v1/                 # auth, dashboard, detections, evidence, live,
│   │   │                           # map, reports, settings, system
│   │   ├── core/                   # config, logging, security (JWT/hash), errors, time(UTC)
│   │   ├── db/                     # base, session, seed
│   │   ├── models/                 # SQLAlchemy ORM modelleri
│   │   ├── schemas/                # Pydantic istek/yanıt modelleri
│   │   └── services/               # priority, detection, export, dashboard, report,
│   │                               # live_manager, event_sink, upload, settings, system
│   ├── migrations/                 # Alembic
│   ├── tests/                      # pytest (api/, services/)
│   ├── alembic.ini
│   └── pyproject.toml
├── config/                         # Merkezi yapılandırmalar (priority.yaml vb.)
├── vision/                         # Bağımsız görüntü işleme paketi (FastAPI'ye bağımlı DEĞİL)
│   ├── roadguard_vision/
│   │   ├── config.py               # PipelineConfig, ModelClassesConfig
│   │   ├── types.py                # Detection, TrackedDetection, FrameMetrics, DamageEvent
│   │   ├── sources/                # base, camera, video_file
│   │   ├── detectors/              # base, yolo_detector, errors
│   │   ├── tracking/               # event_deduplicator (ByteTrack ID → tekil olay)
│   │   ├── pipeline/               # pipeline, annotator, metrics (gerçek FPS/latency)
│   │   └── storage/                # evidence_writer (orijinal, işaretli, küçük resim)
│   ├── configs/                    # model_classes.yaml, bytetrack.yaml
│   ├── tests/
│   └── pyproject.toml
├── training/                       # Model geliştirme (veri dönüştürme, eğitim, değerlendirme)
│   ├── configs/
│   ├── scripts/
│   └── README.md
├── frontend/
│   └── src/
│       ├── app/                    # App, router, providers
│       ├── styles/                 # tokens.css (tek renk/ölçü kaynağı), index.css
│       ├── components/
│       │   ├── layout/             # AppLayout, Sidebar, Header
│       │   ├── ui/                 # Yeniden kullanılabilir tasarım sistemi bileşenleri
│       │   ├── feedback/           # LoadingState, EmptyState, ErrorState
│       │   └── media/              # EvidenceViewer, LiveVideoPlayer
│       ├── features/               # Her ekran kendi klasöründe: page + components + api + hooks
│       │   ├── auth/  dashboard/  live-analysis/  detections/
│       │   └── map/   reports/    system/         settings/
│       ├── services/               # apiClient.ts (merkezi), streamClient.ts (WebSocket)
│       ├── hooks/  lib/  types/
│       └── test/
├── data/samples/                   # Demo videosu (git dışı, lisansı belgelenir)
├── models/weights/                 # *.pt ağırlıkları (git dışı)
├── storage/evidence/  storage/uploads/
├── docs/                           # architecture.md, licenses.md, test-reports/
├── scripts/                        # setup.ps1, dev-backend.ps1, dev-frontend.ps1, test-all.ps1
├── docker-compose.yml
├── .env.example  .gitignore  README.md
└── prd.md  prd2.md
```

**Sapmalar ve gerekçeleri**
- `frontend/src/dashboard`, `detections`… PRD §15'te hem `features/` hem kök seviyede listelenmiş; tekrarı önlemek için tüm ekran modülleri `features/` altında tutulur.
- `training/` klasörü eğitim bağımlılıklarını çalışma zamanı `vision/` paketinden izole etmek için ayrılmıştır.
- `config/` klasörü backend ve vision tarafından okunabilecek merkezi YAML yapılandırmaları (`priority.yaml`) için eklenmiştir.

---

## 2. Teknoloji ve kütüphane listesi

| Katman | Kütüphane | Neden |
|---|---|---|
| Görüntü işleme | Python 3.11, OpenCV, NumPy | Kare okuma, ön işleme, çizim |
| | PyTorch (CUDA wheel) | RTX 3050 üzerinde çıkarım |
| | Ultralytics YOLO (`yolov8n`/`yolov8s`) | PRD zorunluluğu; 4 GB VRAM'e uygun |
| | ByteTrack + `lap` | Takip ve tekrarlı tespit engelleme |
| Backend | FastAPI, Uvicorn, Pydantic v2, pydantic-settings | PRD |
| | SQLAlchemy 2, Alembic, psycopg 3 | PRD; PostgreSQL sürücüsü |
| | PyJWT, pwdlib[argon2] | Token + parola hash |
| | python-multipart | Video yükleme |
| Veritabanı | PostgreSQL 16 | PRD |
| Frontend | React, TypeScript, Vite | PRD |
| | Tailwind CSS v4 (CSS-first `@theme`) | Tokenlar CSS değişkeni olarak tek dosyada |
| | React Router, TanStack Query | Yönlendirme ve sunucu durumu yönetimi |
| | Recharts, Leaflet + react-leaflet, lucide-react, @fontsource/inter | PRD; yerel Inter fontu |
| Test & Kalite | pytest, httpx, ruff, Vitest, React Testing Library, Playwright | Test ve kod standardı |

---

## 3. Sistem mimarisi ve veri akışı

```mermaid
flowchart LR
  subgraph FE["Frontend (React)"]
    UI["Sayfalar"] --> API_C["apiClient"]
    LV["LiveVideoPlayer"] --> WS_C["streamClient"]
  end
  subgraph BE["Backend (FastAPI)"]
    R["/api/v1 routerları"] --> S["Servisler"]
    LM["LiveSessionManager"] --> ES["EventSink"]
    WSE["WS /live/stream"]
  end
  subgraph VI["vision paketi (arka plan iş parçacığı)"]
    SRC["Kaynak: Kamera / Video / Demo"] --> PRE["Ön işleme"] --> DET["YOLO + NMS + eşik"]
    DET --> TRK["ByteTrack"] --> DED["Tekrar filtresi"] --> EV["Kanıt yazıcı"]
    DET --> ANN["Kutu çizimi + metrik"]
  end
  API_C -->|HTTP JSON| R
  WS_C <-->|"JPEG kare + JSON meta"| WSE
  LM --> VI
  ANN --> WSE
  EV --> ES --> DB[("PostgreSQL")]
  EV --> FS[("storage/evidence")]
  S --> DB
```

**Temel kararlar**
1. Görüntü işleme backend sürecinde ayrı bir iş parçacığında (`threading`) çalışır; `vision` paketi FastAPI'den bağımsızdır.
2. Akış tek WebSocket (`/api/v1/live/stream`) üzerinden binary JPEG + text JSON metadata olarak ilerler.
3. Kamera modu yerel makinedeki kamerayı kullandığı için backend/vision native çalışır; Docker yalnızca PostgreSQL içindir.
4. Kamera en güncel kareyi işler (gecikme birikmez), video ise kare atlamadan sırayla işler. FPS/latency `time.perf_counter()` ile gerçek ölçülür.
5. Tekrarlanan tespit kontrolü: ByteTrack izi en az N kare eşik üstü görülünce olay olur (`event_key = "s{session_id}-t{track_id}"`, DB `UNIQUE` + `ON CONFLICT DO NOTHING`).
6. Model yoksa `ModelUnavailableError` döner; sahte/rastgele tespit üretilmez.
7. Demo modu gerçek model + hazır örnek video ile çalışır, `source_type = DEMO` olarak işaretlenir.
8. Kimlik doğrulama JWT + httpOnly cookie ile yapılır; zamanlar DB'de UTC (`timestamptz`), arayüzde `Europe/Istanbul` gösterilir.

---

## 4. Veritabanı tasarımı

Ana tablolar: `users`, `model_versions`, `analysis_sessions`, `detections`, `evidence`, `detection_status_history`, `maintenance_records`, `app_settings`, `system_errors`.

Kurallar:
- Durum değişikliği yalnızca servis katmanında ve aynı transaction içinde `detection_status_history` kaydıyla yapılır.
- "İncelendi" işlemi durum değiştirmeden `entry_type = REVIEW_NOTE` kaydı oluşturur.
- Dosyalar diskte, DB'de yalnızca göreli yol saklanır.

---

## 5. Geliştirme aşamaları

- **A1:** Altyapı ve iskelet
- **A2:** Tasarım sistemi + uygulama kabuğu
- **A3:** Veritabanı + kimlik doğrulama
- **A4:** Vision çekirdeği
- **A5:** Model entegrasyonu + YOLOv8n vs YOLOv8s yerel ölçüm ve karşılaştırma
- **A6:** Backend API
- **A7:** Canlı analiz uçtan uca (`LiveSessionManager` güvenlik kurallarıyla)
- **A8:** Dashboard + Tespitler + Detay
- **A9:** Harita + Raporlar + Sistem + Ayarlar
- **A10:** E2E test, responsive, dokümantasyon

---

## 6. Ek teknik kurallar

### 6.1. Model performans karşılaştırması (YOLOv8n vs YOLOv8s)
Aynı test videosu (SHA256 belgeli), 1280×720 kaynak ölçekleme, `imgsz=640`, aynı `conf`/`iou`/`max_det` ve hassasiyet, RTX 3050 4 GB donanımında ilk 30 kare ısınma hariç 3 tekrar koşu ile FPS, inference latency (`perf_counter` + `cuda.synchronize`), VRAM (`max_memory_allocated` + `nvidia-smi`) ve tespit kalitesi ölçülür. YOLOv8s ortalama ≥ 15 FPS ve güvenli VRAM sınırı içindeyse seçilir; aksi halde YOLOv8n seçilir.

### 6.2. Lisanslar
Ayrıntılar `docs/licenses.md` dosyasındadır. Hukuki yorum yapılmaz; akademik kullanım, dağıtım ve ticari kullanım yükümlülükleri ayrıca doğrulanmalıdır.

### 6.3. Canlı analiz güvenliği (`LiveSessionManager`)
Tek aktif oturum (`threading.Lock`), `CameraRegistry` ile cihaz sahipliği, başlatma öncesi model/sınıf/dosya doğrulaması, `stop_event` + `join(timeout=5s)`, `try/finally` garantili kaynak serbest bırakma (`capture.release()` → registry temizliği → bekleyen olaylar → oturum kapatma), duraklatma ve izleyici kopması zaman aşımları (`LIVE_PAUSE_TIMEOUT_S`, `LIVE_NO_VIEWER_TIMEOUT_S`), worker istisnalarında `FAILED` + `system_errors` kaydı.

### 6.4. Öncelik puanı
Merkezi yapılandırma: `config/priority.yaml`. Eksik veri durumunda ağırlıklar mevcut bileşenlere göre normalize edilir; konum önemi MVP'de veri olmadığı için hesaba katılmaz (uydurulmaz). Güven skoru öncelik puanına katılmaz. **Öncelik puanı bir karar destek skorudur; mühendislik sertifikası değildir.**

### 6.5. Test ve veritabanı ayrımı
Geliştirme (`roadguard`, port 5432) ve test (`roadguard_test`, port 5433, `tmpfs`) veritabanları ayrıdır. `TEST_DATABASE_URL` `_test` ile bitmeli ve `DATABASE_URL`'den farklı olmalıdır; SQLite'a sessizce geri dönülmez.

### 6.6. Model sınıf doğrulaması
`vision/configs/model_classes.yaml` dosyası üzerinden SHA256, `model.names` indeks/ad birebir eşleşmesi, `POTHOLE`/`CRACK` eşlemesi ve dört RDD kodu (`D00`, `D10`, `D20`, `D40`) doğrulanmadan canlı analiz başlatılmaz (`503 MODEL_CLASS_MISMATCH`).
