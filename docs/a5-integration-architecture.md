# RoadGuard — A5.1: Backend–Vision Entegrasyon Mimarisi ve Teknik Tasarım

Bu doküman, A1–A4 aşamaları tamamlanmış olan RoadGuard platformunda bağımsız `roadguard_vision` bilgisayarlı görü çekirdeğinin mevcut FastAPI + PostgreSQL 16 + React/TypeScript sistemine güvenli, kararlı ve üretime taşınabilir biçimde entegre edilmesine yönelik teknik mimariyi tanımlar.

> [!NOTE]
> Bu aşama yalnızca mimari inceleme ve teknik tasarım kapsamındadır. A1–A4 kodu değiştirilmemiştir; uygulama geliştirme adımları `docs/a5-implementation-roadmap.md` belgesinde A5.2–A5.5 olarak planlanmıştır.

---

## 1. Mevcut Sistem İncelemesi (A1–A4 Özeti)

Yapılan kaynak kod ve şema incelemesine göre sistemin mevcut durumu aşağıdaki gibidir:

| Katman | Mevcut Bileşenler | Tespit Edilen Kritik Özellikler |
|---|---|---|
| **Backend API (`backend/app/`)** | `main.py`, `api/deps.py`, `api/v1/{auth,system,router}.py`, `core/{config,csrf,errors,logging,security}.py` | JWT `httpOnly` cookie (`roadguard_session`) + double-submit CSRF (`roadguard_csrf` / `X-CSRF-Token`) aktif. `AppError` tabanlı standart hata zarfı mevcut. Dosya yükleme için `python-multipart` henüz `backend/pyproject.toml` içinde yer almıyor. |
| **Veritabanı (`backend/app/models/`, `migrations/0001_initial_schema.py`)** | `users`, `model_versions`, `analysis_sessions`, `detections`, `evidence`, `detection_status_history`, `maintenance_records`, `app_settings`, `system_errors` (9 tablo) | PostgreSQL 16 (`psycopg 3`), deterministik constraint adlandırması (`POSTGRES_NAMING_CONVENTION`), `detections.event_key` üzerinde `UNIQUE` kısıtı ve koordinatlar için kısmi indeks (`ix_detections_lat_lon`) tanımlı. |
| **Öncelik Konfigürasyonu (`config/priority.yaml`)** | `severity_by_class`, `size.area_ratio_cap`, `recurrence`, `levels` | Açıklanabilir karar destek puanı (`0–100`); eksik veri varsa normalize edilir; `confidence` skora katılmaz. |
| **Vision Çekirdeği (`vision/roadguard_vision/`)** | `VisionPipeline`, `YoloRoadDamageDetector`, `ImageSource`, `VideoFileSource`, `CameraSource`, `EventDeduplicator`, `FrameAnnotator`, `MetricsTracker`, `EvidenceWriter`, `run.py` | FastAPI ve SQLAlchemy'den tamamen bağımsız. `rdd2022-yolov8s.pt` SHA256 ve `model_classes.yaml` sınıf doğrulaması yapar; `IMAGE` modunda `track_id=None`, video/kamera modlarında ByteTrack + oturum içi deduplication uygular. |
| **Frontend (`frontend/src/`)** | `services/apiClient.ts`, Auth & Layout kabuğu | `credentials: "include"` ve CSRF header eklemesi hazır; ancak `apiClient.ts` içindeki `requestJson` şu an `init?.body` olduğunda koşulsuz `Content-Type: application/json` ekliyor (dosya yüklemede `FormData` istisnası gerekecek). |
| **Altyapı & Donanım** | `docker-compose.yml`, RTX 3050 4 GB VRAM, Windows dev | Yalnızca PostgreSQL (`db`: 5432, `db-test`: 5433 `tmpfs`) Docker'da çalışır; GPU ve yerel cihaz erişimi için backend/vision native Python ortamında çalışır. |

---

## 2. Worker ve İş Kuyruğu Mimarisi Değerlendirmesi

RoadGuard geliştirme ortamı Windows üzerinde **tek bir RTX 3050 Laptop GPU (4 GB VRAM)** kullanmakta, üretim ortamı ise Linux sunuculara (tek veya çoklu GPU) taşınabilecek şekilde tasarlanmaktadır.

### 2.1 Seçeneklerin Karşılaştırma Matrisi

| Değerlendirme Kriteri | Python `multiprocessing` (API içi) | Thread Tabanlı Worker (API içi) | Redis + RQ | Redis + Celery | PostgreSQL Kuyruğu + **Ayrı Uzun Ömürlü Worker** (Önerilen) | Ayrı HTTP Mikroservis (FastAPI Worker) |
|---|---|---|---|---|---|---|
| **Windows uyumluluğu** | Orta (`spawn` maliyeti yüksek, CUDA handle sorunları) | Yüksek | Düşük (Windows'ta `fork` yok; resmi RQ Windows desteği sınırlı) | Orta (Celery 5+ Windows desteği kısıtlı, `--pool=solo` kısıtlaması) | **Çok Yüksek** (saf Python + `psycopg`, WSL/Redis gerektirmez) | Yüksek |
| **Linux taşınabilirliği** | Yüksek | Yüksek | Yüksek | Yüksek | **Çok Yüksek** (aynı Python süreci `systemd`/container olur) | Yüksek |
| **RTX 3050 CUDA desteği** | Orta (alt süreçlerde tekrarlayan CUDA context yükü) | İyi (ancak GIL/bellek çakışması riski) | Orta | Orta (`prefork` CUDA ile çakışır, `solo` gerekir) | **Çok Yüksek** (worker sürecinde tek CUDA context) | Yüksek |
| **Modelin bellekte 1 kez yüklenmesi** | Zayıf (her işçi/işte yeniden yükleme riski) | Mümkün | Süreç içi korunabilir | `solo` modda evet, `prefork`'ta riskli | **Evet** (worker açılışında 1 kez yüklenir ve sıcak tutulur) | Evet |
| **Eşzamanlı çoklu analiz** | Kötü (2 model 4 GB VRAM'i taşırır -> CUDA OOM) | Riskli (tek GPU'da bellek paylaşımı zor) | Kuyruklanabilir | Kuyruklanabilir | **Kontrollü** (`concurrency=1` GPU başına sıralı işleme) | Senkron HTTP kuyruklamada zayıf |
| **İş iptali (`cancel`)** | Zor (süreç kill VRAM sızdırabilir) | Kolay (`Event`) | Orta (`job.cancel()`) | Orta (`revoke`, Windows'ta sorunlu) | **Çok İyi** (DB `cancel_requested` + `should_stop()` ile güvenli durdurma) | Orta |
| **Hata yönetimi & retry** | Manuel | Manuel (API çöküşünden etkilenir) | İyi | Çok İyi | **Çok İyi** (atomik `status`, `attempt_count`, `system_errors`) | Manuel |
| **Kuyrukta bekleyen işler** | Bellek içi (kaybolur) | Bellek içi (kaybolur) | Redis'te tutulur | Redis'te tutulur | **Kalıcı** (`analysis_sessions` üzerinde ACID garanti) | Harici kuyruk yoksa kaybolur |
| **İş durumunun izlenmesi** | Zor | Kolay | İkinci veri kaynağı senkronizasyonu gerekir | İkinci veri kaynağı gerekir | **Doğrudan** (tek kaynak: PostgreSQL `analysis_sessions`) | Çift state yönetimi |
| **Yeniden başlatma dayanıklılığı** | Zayıf (API restart -> tüm işler ölür) | Zayıf (API restart -> işler kaybolur) | API restart'tan bağımsız | API restart'tan bağımsız | **Çok Yüksek** (API ve Worker ayrı; stale lock geri kazanımı) | Kuyruk yoksa iş kaybolur |
| **Kurulum ve bakım maliyeti** | Düşük | En Düşük | Yüksek (ek Redis servisi + Windows sorunu) | En Yüksek (Redis + Celery + Beat/Flower) | **Düşük** (ek broker yok, mevcut PostgreSQL 16 yeterli) | Orta-Yüksek |
| **Gelecekte çoklu GPU/worker** | Tek makineyle sınırlı | Tek süreçle sınırlı | Yüksek | Çok Yüksek | **Yüksek** (`SKIP LOCKED` ile N makinede N worker çalışabilir) | Load balancer gerekir |

### 2.2 Seçilen Mimari Kararı: PostgreSQL Tabanlı İş Kuyruğu + Bağımsız Uzun Ömürlü Vision Worker

**Neden bu mimari seçildi?**
1. **4 GB VRAM Gerçekliği (RTX 3050):** Aynı anda iki `yolov8s` örneğinin CUDA'ya yüklenmesi bellek taşmasına (`CUDA out of memory`) yol açar. Tek uzun ömürlü worker sürecinde model bir kez GPU'ya yüklenir (`YoloRoadDamageDetector.load()`), işler sırayla işlenir ve süreç kapanana kadar bellek serbest bırakılmaz.
2. **Sıfır Ek Broker ve Tam Windows/Linux Eşitliği:** Proje halihazırda PostgreSQL 16 kullanmaktadır. `SELECT ... FOR UPDATE SKIP LOCKED` kalıbı PostgreSQL'de yerel, ACID garantili bir kuyruk sağlar. Redis gerektirmediği için Windows geliştirme ortamında sorunsuz çalışır, Linux üretimde ise doğrudan `systemd` veya GPU'lu container olarak ölçeklenir.
3. **API ve Süreç İzolasyonu:** Uvicorn/FastAPI yeniden başlatıldığında çalışan analiz düşmez; aksi durumda da (`worker` çökerse) API hizmeti ayakta kalır ve heartbeat zaman aşımıyla iş tekrar kurtarılır.

**Alternatifler neden elendi?**
* **Redis + Celery / RQ:** Windows üzerinde Celery `prefork` ve RQ `fork()` desteği sorunludur; ayrıca PyTorch CUDA context fork sonrasında kararsızlaşır. Küçük/orta ölçekli tek-kuyruk GPU işleri için ekstra Redis operasyon yükü gereksizdir.
* **API İçi Thread / Multiprocessing:** API yeniden başlatıldığında bellek içi kuyruk ve aktif işler kaybolur; ayrıca YOLOv8 + OpenCV ağır CPU/GPU yükünün FastAPI event loop ve HTTP işçileriyle aynı süreçte yaşaması gecikme dalgalanmalarına yol açar.
* **Senkron / HTTP Mikroservis:** Uzun video analizlerinde HTTP timeout riski doğurur ve kendi başına kalıcı iş kuyruğu sağlamaz.

> [!IMPORTANT]
> İleride (A7 canlı kamera akışı aşamasında) düşük gecikmeli WebSocket kare yayını gerektiğinde, yükleme tabanlı analizler yine bu PostgreSQL worker kuyruğunda kalırken canlı kamera yöneticisi yalnızca donanım/kamera kilidini koordine edebilir.

---

## 3. Önerilen Katman Mimarisi

```mermaid
flowchart LR
    subgraph Client["Frontend (React + TanStack Query)"]
        UI["Analiz Yukleme ve Izleme Ekrani"]
    end

    subgraph API["Backend API Process (FastAPI)"]
        APILayer["API Layer (/api/v1/analyses, /detections, /evidence)"]
        AnalysisSvc["Analysis Service (Validasyon, Oturum, Iptal)"]
        StorageL["Storage Layer (Guvenli Upload & Stream)"]
    end

    subgraph DB["PostgreSQL 16"]
        Queue["analysis_sessions (Job Queue: SKIP LOCKED)"]
        DataTables["detections, evidence, detection_status_history, system_errors"]
    end

    subgraph WorkerProc["Bagimsiz Vision Worker Process"]
        WorkerLoop["Vision Worker (Poll, Heartbeat, Stale Lock Recovery)"]
        Adapter["Vision Adapter (Backend <-> roadguard_vision Koprusu)"]
        Persist["Persistence Layer (ON CONFLICT Idempotency, Priority Engine)"]
        subgraph VisionPkg["roadguard_vision Paketi (Sifir FastAPI/DB Bagimliligi)"]
            Pipeline["VisionPipeline + ByteTrack + EventDeduplicator"]
            Writer["EvidenceWriter + MetricsTracker"]
        end
    end

    subgraph Disk["Yerel / Paylasimli Disk (storage/)"]
        Uploads["storage/uploads/"]
        EvidenceFS["storage/evidence/"]
    end

    UI -->|"HTTP Multipart / JSON + Cookie + CSRF"| APILayer
    APILayer --> AnalysisSvc
    AnalysisSvc --> StorageL
    StorageL -->|"SHA256 + Dosya Yazma"| Uploads
    AnalysisSvc -->|"QUEUED Kaydi"| Queue

    WorkerLoop -->|"FOR UPDATE SKIP LOCKED"| Queue
    WorkerLoop --> Adapter
    Adapter --> Pipeline
    Pipeline --> Writer
    Writer -->|"Atomik JPEG Yazma"| EvidenceFS
    Adapter -->|"FrameResult / PipelineSummary"| Persist
    Persist --> DataTables
    Persist -->|"Ilerleme ve Bitis Durumu"| Queue

    APILayer -->|"Yetkili Okuma"| DataTables
    APILayer -->|"Yetkili Stream"| EvidenceFS
```

### 3.1 Katman Sorumlulukları ve Sınırlar

| Katman | Sorumluluğu | Girdi / Çıktı | Bağımlılıklar | Hata Durumları |
|---|---|---|---|---|
| **1. API Layer** (`backend/app/api/v1/`) | HTTP isteklerini karşılar, JWT cookie / CSRF / RBAC kontrolü yapar, Pydantic şemalarına dönüştürür. | **Girdi:** Multipart yükleme veya JSON/query.<br>**Çıktı:** HTTP JSON yanıtı veya authorized `FileResponse`. | FastAPI, `deps.py`, Analysis Service, Storage Layer. | `401`, `403`, `413`, `415`, `422`, `404`, `409`. |
| **2. Analysis Service** (`backend/app/services/analysis_service.py`) | Dosya doğrulamayı orkestre eder, `analysis_sessions` kaydını oluşturur, kuyruk durumunu ve iptal bayrağını yönetir. | **Girdi:** `UploadFile`, kullanıcı, parametreler.<br>**Çıktı:** `AnalysisSession` ORM nesnesi. | SQLAlchemy Session, Storage Layer, ModelVersion doğrulaması. | Aktif model yoksa `503`, geçersiz dosya `415/400`, iptal edilemez durum `409`. |
| **3. Job Queue** (`backend/app/services/job_queue.py`) | `analysis_sessions` üzerinde `QUEUED` işleri atomik olarak kiralar, heartbeat günceller ve bayat kilitleri (`heartbeat_at`) kurtarır. | **Girdi:** `worker_id`, kilit zaman aşımı.<br>**Çıktı:** Kiralanan `AnalysisSession` veya `None`. | SQLAlchemy + PostgreSQL `SKIP LOCKED`. | DB bağlantı kopması -> worker kısa bekleme (`backoff`) ile yeniden dener. |
| **4. Vision Worker** (`backend/app/workers/vision_worker.py`) | Uzun ömürlü döngüyü yürütür; başlangıçta aktif YOLO modelini bir kez belleğe alır; sinyal (`SIGTERM`/`SIGINT`) ve iptal kontrolü yapar. | **Girdi:** Kuyruk işi + sinyal.<br>**Çıktı:** Tamamlanan/başarısız/iptal oturum + `system_errors` kaydı. | Job Queue, Vision Adapter, Persistence Layer, Logging. | CUDA/Model/IO hatalarında oturumu `FAILED` yapar, hatayı `system_errors`'a yazar, bir sonraki işe geçer. |
| **5. Vision Adapter** (`backend/app/services/vision_adapter.py`) | Backend ile bağımsız `roadguard_vision` paketi arasındaki çeviri ve yaşam döngüsü köprüsüdür. | **Girdi:** Dosya yolu, `source_type`, `conf`, callback'ler.<br>**Çıktı:** `PipelineSummary` ve olay listesi. | `roadguard_vision` (dış paket olarak import edilir). | `ModelUnavailableError`, `ModelHashMismatchError`, `SourceOpenError`, `EvidenceWriteError`. |
| **6. Persistence Layer** (`backend/app/services/detection_persistence.py`) | `DamageEvent` nesnelerini `config/priority.yaml` ile puanlar; `detections`, `evidence`, `detection_status_history` ve oturum istatistiklerini yazar. | **Girdi:** `session_id`, `RecordedEvent[]`, metrikler.<br>**Çıktı:** Kaydedilen tespit sayısı. | SQLAlchemy, PriorityService, PostgreSQL `ON CONFLICT`. | Tekil event key çakışmasında sessiz idempotent atlama (`DO NOTHING`); DB hatasında transaction rollback. |
| **7. Storage Layer** (`backend/app/services/storage_service.py`) | Yüklemeleri güvenli UUID yoluna alır, MIME/magic byte/OpenCV doğrulaması yapar, disk kotasını korur ve kanıt yollarını containment kontrolüyle çözer. | **Girdi:** Yükleme akışı veya göreli kanıt yolu.<br>**Çıktı:** Doğrulanmış güvenli mutlak/göreli yol. | `pathlib`, OpenCV header kontrolü, `Settings.resolved_storage_root`. | Path traversal `400/403`, bozuk medya `422`, disk dolu `507/503`. |

> [!CAUTION]
> **Bağımlılık Yalıtımı Kuralı:** `vision/roadguard_vision/` paketi kesinlikle `fastapi`, `sqlalchemy`, `pydantic-settings` veya `backend/app` modüllerini import etmez. İletişim yalnızca Python veri sınıfları (`PipelineConfig`, `DamageEvent`, `PipelineSummary`, `FrameResult`) ve callback arayüzleri üzerinden Vision Adapter katmanında gerçekleşir.

---

## 4. Veritabanı Şema İncelemesi ve Gerekli Değişiklikler

Mevcut [0001_initial_schema.py](file:///c:/Users/ASUS/OneDrive/Masaüstü/goruntuProje2/backend/migrations/versions/0001_initial_schema.py) dosyasında 9 tablo halihazırda oluşturulmuştur:
`users`, `model_versions`, `analysis_sessions`, `detections`, `evidence`, `detection_status_history`, `maintenance_records`, `app_settings`, `system_errors`.

**Yeni bir `jobs` tablosu gerekmez.** `analysis_sessions` tablosu halihazırda oturum kimliği, kaynak, model sürümü, ilerleme (`frames_processed`, `avg_fps`, `avg_latency_ms`), hata metni (`error_message`) ve kullanıcı (`started_by`) bilgilerini tutmaktadır. Ayrı bir `jobs` tablosu oluşturmak yerine `analysis_sessions` üzerinde kuyruk/dosya koordinasyonu için **minimum ek alan ve kısıt güncellemesi** yapılması çift durum senkronizasyonu riskini ortadan kaldırır.

### 4.1 A5.2 Alembic Migration ile Yapılacak Minimum Değişiklikler

1. **`source_type` kısıtlarına `'IMAGE'` eklenmesi:**
   * Mevcut `ck_analysis_sessions_source_type_valid` ve `ck_detections_source_type_valid` yalnızca `('CAMERA', 'VIDEO', 'DEMO')` değerlerine izin vermektedir.
   * `roadguard_vision.types.SourceType` içinde bulunan `IMAGE` modunu desteklemek için her iki kısıt `('IMAGE', 'CAMERA', 'VIDEO', 'DEMO')` olarak güncellenmelidir (`app/models/enums.py` dahil).
2. **`analysis_sessions.status` yaşam döngüsünün genişletilmesi:**
   * Mevcut `ck_analysis_sessions_status_valid`: `('RUNNING', 'PAUSED', 'STOPPED', 'COMPLETED', 'FAILED')`.
   * Kuyruklu analiz akışını desteklemek için mevcut değerler korunarak `('PENDING', 'QUEUED', 'PROCESSING', 'RUNNING', 'PAUSED', 'STOPPED', 'COMPLETED', 'FAILED', 'CANCELLED')` setine genişletilmelidir.
3. **`detections.track_id` alanının `nullable=True` yapılması:**
   * Mevcut şemada `track_id` `NOT NULL` olarak tanımlıdır.
   * Tekil görüntü (`IMAGE`) analizlerinde ByteTrack çalıştırılmadığı ve sahte `track_id` üretilmesi yasak olduğu için (`DamageEvent.track_id: int | None`), `detections.track_id` `nullable=True` yapılmalıdır.
4. **`analysis_sessions` tablosuna kuyruk, giriş dosyası ve iptal alanlarının eklenmesi:**
   * `input_file_path` (`String(500)`, nullable): `storage_root`'a göreli güvenli upload yolu (ör. `uploads/u1/s42/<uuid>.mp4`).
   * `input_sha256` (`String(64)`, nullable): Yüklenen dosyanın bütünlük özeti (aynı kullanıcının aktif/bekleyen yinelenen gönderimlerini yakalamak ve audit için).
   * `total_frames` (`Integer`, nullable): Video toplam kare sayısı (veya görüntü için `1`); ilerleme yüzdesi hesaplaması için.
   * `cancel_requested` (`Boolean`, not null, default `false`): Kullanıcı iptal talebi bayrağı.
   * `locked_by` (`String(120)`, nullable): İşi alan worker kimliği (`hostname:pid`).
   * `locked_at` (`DateTime(timezone=True)`, nullable) ve `heartbeat_at` (`DateTime(timezone=True)`, nullable): Worker kilit ve canlılık zaman damgası.
   * `attempt_count` (`Integer`, not null, default `0`) ve `max_attempts` (`Integer`, not null, default `3`): Kontrollü yeniden deneme sayacı.
   * `created_at` (`DateTime(timezone=True)`, not null, `server_default=now()`) ve `started_at` alanının `nullable=True` yapılması: Kuyruğa alınan iş ile worker'ın işleme başladığı anı doğru ayırmak için.
   * **İndeksler:** Kuyruk sorgularını hızlandırmak için kısmi indeks `ix_analysis_sessions_queue_claim (created_at) WHERE status = 'QUEUED'` ve kullanıcı geçmişi listesi için `(started_by, created_at)`.

---

## 5. Analiz Yaşam Döngüsü, Sıra Akışı ve Idempotency

### 5.1 Oturum Durum Makinesi

```mermaid
stateDiagram-v2
    [*] --> PENDING: "Upload baslatildi / dogrulama"
    PENDING --> QUEUED: "Dosya diske yazildi ve session commit"
    PENDING --> FAILED: "Yukleme / medya dogrulama hatasi"

    QUEUED --> PROCESSING: "Worker SKIP LOCKED ile kiraladi"
    QUEUED --> CANCELLED: "Kullanici kuyrukta iptal etti"

    PROCESSING --> COMPLETED: "VisionPipeline + DB kaydi tamamlandi"
    PROCESSING --> CANCELLED: "cancel_requested=True -> guvenli durus"
    PROCESSING --> FAILED: "Kalici hata (model/bozuk dosya/max_attempts)"
    PROCESSING --> QUEUED: "Stale heartbeat recovery (attempt_count < max_attempts)"
```

### 5.2 Uçtan Uca İşleme Akışı

```mermaid
sequenceDiagram
    actor User as "Kullanici (Web UI)"
    participant API as "FastAPI API + Storage"
    participant DB as "PostgreSQL 16"
    participant Worker as "Vision Worker"
    participant Adapter as "Vision Adapter + VisionPipeline"
    participant FS as "storage/evidence"

    User->>API: "POST /api/v1/analyses (multipart + CSRF + Cookie)"
    API->>API: "MIME/Magic/Boyut/OpenCV dogrula, UUID dosyaya yaz"
    API->>DB: "INSERT analysis_sessions (status=QUEUED)"
    API-->>User: "202 Accepted (session_id, status=QUEUED)"

    loop "Worker Poll Dongusu"
        Worker->>DB: "UPDATE ... WHERE id = (SELECT ... WHERE status=QUEUED FOR UPDATE SKIP LOCKED)"
        DB-->>Worker: "session kaydi (status=PROCESSING)"
    end

    Worker->>Adapter: "run(input_path, session_id, callbacks)"
    loop "Her Kare / Toplu Kayit"
        Adapter->>FS: "EvidenceWriter (orijinal, isaretli, thumbnail)"
        Adapter-->>Worker: "on_frame / RecordedEvent"
        Worker->>DB: "Heartbeat + frames_processed guncelle + cancel_requested kontrol"
    end

    Worker->>DB: "BEGIN: ON CONFLICT DO NOTHING (detections + evidence) -> status=COMPLETED"
    User->>API: "GET /api/v1/analyses/{id} / /results"
    API->>DB: "Yetki (started_by or ADMIN) + sonuc oku"
    API-->>User: "200 OK (tespitler, metrikler, kanit linkleri)"
```

### 5.3 Kritik Senaryoların Yönetimi

1. **Kullanıcı analiz başlatır:** Dosya önce geçici dosyaya akıtılır (streaming chunk okuma + boyut sınırı + SHA256), ardından OpenCV başlık doğrulamasından geçip `storage/uploads/u{user_id}/s{session_id}/` altına taşınır ve tek transaction ile `QUEUED` oturum oluşturulur.
2. **Aynı kullanıcı birden fazla analiz başlatır:** Her istek ayrı `session_id` ile `QUEUED` sırasına girer. Sistem kötüye kullanımı önlemek için kullanıcı başına yapılandırılabilir aktif/kuyruk limiti (ör. `MAX_PENDING_JOBS_PER_USER=5`) uygular; limit aşılırsa `429/409` döner.
3. **Worker işi alır:** `SELECT ... FROM analysis_sessions WHERE status = 'QUEUED' ORDER BY created_at ASC FOR UPDATE SKIP LOCKED LIMIT 1` sorgusu ile yalnızca bir worker tek işi atomik olarak `PROCESSING` durumuna geçirir.
4. **Worker analiz sırasında hata verir:** Yakalanan hata `system_errors` tablosuna (`component='vision_worker'`) kaydedilir; `VisionError` (ör. bozuk dosya, eksik ağırlık) gibi kalıcı hatalarda iş doğrudan `FAILED` yapılır ve `error_message` kullanıcıya güvenli özet olarak yazılır (internal traceback gizlenir).
5. **Kullanıcı analizi iptal etmek ister:** `POST /api/v1/analyses/{id}/cancel` çağrısı iş `QUEUED` ise atomik olarak doğrudan `CANCELLED` yapar; `PROCESSING` ise `cancel_requested = true` işaretler. Worker her N karede (ör. 5 karede) DB'den `cancel_requested` durumunu okur ve `VisionPipeline.run(..., should_stop=...)` ile `EventDeduplicator.finalize()` ve `source.close()` işlemlerini güvenle tetikleyerek durumu `CANCELLED` olarak kapatır.
6. **Backend (API) yeniden başlar:** Worker ayrı bir OS süreci olduğu için çalışan analiz kesintisiz devam eder; `QUEUED` işler PostgreSQL'de korunur.
7. **Worker beklenmedik şekilde kapanır (Crash / OOM):** Yeni başlayan (veya periyodik bakım yapan) worker, `status = 'PROCESSING'` ve `heartbeat_at < now() - STALE_LOCK_TIMEOUT` olan işleri tarar. `attempt_count < max_attempts` ise kilidi temizleyip işi yeniden `QUEUED` durumuna alır; aksi halde `FAILED` olarak kapatıp `system_errors` kaydı atar.
8. **Aynı iş yanlışlıkla iki defa kuyruğa girer:** İstemci `Idempotency-Key` header'ı veya aynı kullanıcının aynı `input_sha256` ile henüz `QUEUED`/`PROCESSING` durumundaki bir işi varsa yeni kayıt açmak yerine mevcut aktif oturum döndürülür (`200/409`). Worker tarafında ise `SKIP LOCKED` iki worker'ın aynı işi almasını engeller.
9. **Analiz tamamlanır fakat DB kaydı sırasında hata oluşur:** Tespitler ve kanıt satırları tek DB transaction içinde yazılır. Hata durumunda transaction rollback edilir; retry çalışsa bile aşağıdaki idempotency katmanı duplicate kayıt oluşmasını engeller.

### 5.4 Veritabanı Idempotency Tasarımı

* `VisionPipeline` deterministik olay anahtarı üretir:
  * Takip modunda (`VIDEO`/`DEMO`/`CAMERA`): `s{session_id}-t{track_id}` (veya yeniden görünme için `-o{occ}`).
  * Tekil görüntü modunda (`IMAGE`): `s{session_id}-f{frame_index}-d{det_index}`.
* `detections.event_key` üzerinde mevcut **PostgreSQL `UNIQUE` kısıtı (`uq_detections_event_key`)** kullanılır.
* Persistence katmanı eklemeleri `postgresql.insert(Detection).values(...).on_conflict_do_nothing(index_elements=["event_key"]).returning(Detection.id)` ile yapar.
* Eğer satır zaten varsa `returning` boş döner; böylece ilişkili `evidence` ve ilk `detection_status_history` (`PENDING`) kaydı da ikinci kez açılmaz.
* `EvidenceWriter` mevcut deterministik dosya adlandırmasıyla aynı olay yeniden yazılmak istendiğinde atomik geçici dosya (`os.replace`) kullanır ve önceki başarılı JPEG dosyalarını bozmaz.

### 5.5 A5.4 Transaction Sınırları ve Kanıt Dosyası Temizliği

* **Tek Atomik Tamamlama Transaction'ı:** `VisionWorker`, çıkarım tamamlandığında kısa bir transaction açarak `analysis_sessions` satırını `WHERE id = :id AND status = 'PROCESSING' AND locked_by = :worker_id FOR UPDATE` ile yeniden doğrular; sahiplik korunuyorsa `DetectionPersistenceService.persist_execution_result(..., commit=False)` ile `detections` (`ON CONFLICT DO NOTHING`), `evidence` ve ilk `detection_status_history` (`changed_by = NULL`, `new_status = 'PENDING'`) satırlarını yazar ve aynı transaction içinde oturumu `COMPLETED` durumuna geçirip tek `commit()` ile kalıcılaştırır.
* **Kısmi Kayıt ve `COMPLETED` Koruması:** Persistence veya commit adımı hata verirse `rollback()` çalışır; hiçbir kısmi `detection`, `evidence` veya `status_history` satırı kalmaz ve oturum `COMPLETED` olmaz (retry / `FAILED` akışına yönlendirilir).
* **Referans Kontrollü Dosya Temizliği:** Veritabanı rollback'i sonrasında `cleanup_unreferenced_files()` yeni oluşturulan aday dosyaları silmeden önce `evidence` tablosunda herhangi bir kayıt tarafından hâlâ referans edilip edilmediklerini sorgular; başka bir oturum veya önceki başarılı bir kayıt tarafından kullanılan dosyalar asla silinmez.

---

## 6. Dosya Yükleme ve Kanıt Güvenliği

| Güvenlik Başlığı | Tasarım Kuralı |
|---|---|
| **İzin Verilen Türler** | Görüntü: `.jpg`, `.jpeg`, `.png`, `.webp`. Video: `.mp4`, `.avi`, `.mov`, `.mkv`. Diğer uzantılar reddedilir (`415`). |
| **Boyut Sınırları** | Konfigürasyona bağlı (`MAX_IMAGE_UPLOAD_MB = 20`, `MAX_VIDEO_UPLOAD_MB = 250`). Streaming chunk okuma sırasında sınır aşılırsa geçici dosya hemen silinir ve `413` dönülür. |
| **MIME ve Gerçek Format Doğrulaması** | Yalnızca `Content-Type` başlığına güvenilmez; dosya başındaki magic byte imzası (`JPEG: FF D8 FF`, `PNG: 89 50 4E 47`, `RIFF/WEBP`, `ISO BMFF ftyp / Matroska EBML / RIFF AVI`) doğrulanır ve OpenCV (`imdecode` veya `VideoCapture`) ile en az 1 geçerli kare/çözünürlük açıldığı teyit edilir. |
| **Dosya Adı & Path Traversal Koruması** | İstemcinin gönderdiği `filename` yalnızca görüntüleme metni (`source_name`, kontrol karakterleri temizlenerek kısaltılmış) için saklanır; diske yazılan dosya adı tamamen sunucu tarafında `uuid4().hex + güvenli_uzantı` olarak üretilir. Tüm okumalarda `Path.resolve().is_relative_to(allowed_root)` kontrolü zorunludur. |
| **Kullanıcı/Oturum Ayrımı & Orijinal Dosya** | Yüklemeler `storage/uploads/u{user_id}/s{session_id}/<uuid>.<ext>`, kanıtlar `storage/evidence/{session_id}/...` altında saklanır. Worker giriş dosyasını yalnızca salt okunur okur, orijinal dosyayı değiştirmez. |
| **Disk Doluluğu ve Temizlik** | Upload ve analiz öncesinde `shutil.disk_usage(storage_root).free` eşiği (`MIN_FREE_DISK_MB = 1024`) kontrol edilir. Başarısız upload'ların geçici parçaları `try/finally` ile silinir. Tamamlanan oturumların ham video yüklemeleri için yapılandırılabilir saklama süresi (`UPLOAD_RETENTION_DAYS`) sonrası temizlik kuralı tanımlanır. |
| **Analiz Sırasında Silinme Koruması** | Backend API ve temizlik görevi, ilişkili oturumu `PENDING`, `QUEUED` veya `PROCESSING` durumundaki bir giriş dosyasını silemez/taşıyamaz. |
| **Kanıt Sunumu** | `storage/` klasörü asla statik dosya olarak dışarı açılmaz (`StaticFiles` yok). Kanıt görselleri yalnızca `/api/v1/evidence/{evidence_id}/{variant}` endpoint'i üzerinden JWT/RBAC/sahiplik doğrulaması sonrası `Cache-Control: private, no-store` ve `X-Content-Type-Options: nosniff` başlıklarıyla sunulur. |

---

## 7. API Sözleşmesi Tasarımı (Planlanan — A5.5)

Tüm uç noktalar mevcut `httpOnly` JWT cookie (`roadguard_session`) kimlik doğrulaması ile korunur; güvenli olmayan `POST` istekleri mevcut `X-CSRF-Token` + `roadguard_csrf` middleware'inden geçer.

| Metot ve URL | Yetki ve Sahiplik | İstek | Başarılı Yanıt | Olası Hata Kodları |
|---|---|---|---|---|
| `POST /api/v1/analyses` | `ADMIN` veya `OPERATOR` (+ CSRF) | `multipart/form-data`: `file`, `source_type` (`IMAGE` \| `VIDEO`), `confidence_threshold` (`0.05..1.0`, opsiyonel), opsiyonel `Idempotency-Key` | `202 Accepted` (veya aktif idempotent tekrarda `200 OK`): `session_id`, `status: "QUEUED"`, `source_type`, `source_name`, `created_at` | `400`, `401`, `403`, `409`, `413`, `415`, `422`, `503` (aktif model yok / disk dolu) |
| `GET /api/v1/analyses` | `ADMIN` tümünü görür; `OPERATOR` yalnızca kendi (`started_by = user.id`) oturumlarını | Query: `status`, `source_type`, `limit`, `offset` | `200 OK`: sayfalı `items[]` (`session_id`, `status`, `frames_processed`, `total_frames`, `detection_count`, zaman damgaları) | `401`, `422` |
| `GET /api/v1/analyses/{session_id}` | `ADMIN` veya oturum sahibi (`started_by == user.id`) | Path: `session_id` | `200 OK`: oturum detayı, ilerleme yüzdesi, `avg_fps`, `avg_latency_ms`, `cancel_requested`, `error_message` | `401`, `403`, `404` |
| `POST /api/v1/analyses/{session_id}/cancel` | `ADMIN` veya oturum sahibi (+ CSRF) | Path: `session_id` | `200 OK`: güncel durum (`CANCELLED` veya `PROCESSING` + `cancel_requested: true`) | `401`, `403`, `404`, `409` (zaten `COMPLETED`/`FAILED`/`CANCELLED`) |
| `GET /api/v1/analyses/{session_id}/results` | `ADMIN` veya oturum sahibi | Path: `session_id`, Query: `damage_type`, `priority_level`, `limit`, `offset` | `200 OK`: oturum özeti + tespit listesi (`DetectionItem[]` + kanıt ID/variant URL'leri) | `401`, `403`, `404` |
| `GET /api/v1/detections/{detection_id}` | `ADMIN` veya ilişkili oturumun sahibi (`OPERATOR` ise `session.started_by == user.id`) | Path: `detection_id` | `200 OK`: tespit tüm alanları (`priority_breakdown`, `bbox`, `raw_class_name`), `evidence` referansları, `status_history` | `401`, `403`, `404` |
| `GET /api/v1/evidence/{evidence_id}/{variant}` | `ADMIN` veya ilişkili oturumun sahibi | Path: `evidence_id`, `variant` (`original` \| `annotated` \| `thumbnail`) | `200 OK`: `image/jpeg`, `Cache-Control: private, no-store`, `X-Content-Type-Options: nosniff` | `400`/`422` (geçersiz variant), `401`, `403`, `404` |
| `GET /api/v1/system/health` *(genişletme)* | Herkese açık (mevcut kontrat korunur, hassas yol sızdırılmaz) | — | `200 OK`: mevcut `database` alanı + `worker` (`status: online\|stale\|offline`, `last_heartbeat_utc`) | Mevcut davranış korunur |

---

## 8. Güvenlik, Kaynak Yönetimi ve Windows/Linux Uyumluluğu

* **RBAC ve Veri İzolasyonu:** `OPERATOR` kullanıcılar yalnızca kendi başlattıkları analizleri (`started_by == current_user.id`) listeleyebilir, iptal edebilir, sonuçlarını ve kanıtlarını görebilir. `ADMIN` tüm oturumları ve sistem sağlığını denetleyebilir. Yetkisiz kaynak erişimlerinde varlık sızdırmamak için tutarlı `403` / `404` politikası uygulanır.
* **Environment ve Secret Hijyeni:** Tüm yollar (`STORAGE_ROOT`, `MODEL_WEIGHTS_PATH`, `MODEL_CLASSES_CONFIG`), kuyruk aralıkları (`WORKER_POLL_INTERVAL_MS`, `WORKER_HEARTBEAT_INTERVAL_S`, `WORKER_STALE_LOCK_SECONDS`) ve sınırlar `Settings` üzerinden `.env` / ortam değişkenlerinden okunur; kod içine sabit yol veya secret yazılmaz.
* **Loglama ve `system_errors`:** Worker mevcut `app/core/logging.py` kırmızılaştırma (redaction) filtresini kullanır; kritik hatalarda DB şifresi veya token sızdırmadan `system_errors` tablosuna kayıt düşer.
* **GPU ve Worker Sağlığı:** Worker başlatıldığında `torch.cuda.empty_cache()` / tek model oturumuyla RTX 3050'nin 4 GB VRAM'ini korur. Worker her polling döngüsünde veya periyodik olarak `app_settings` (`worker_heartbeat` anahtarı) veya özel heartbeat zaman damgası güncelleyerek `GET /api/v1/system/health` üzerinden izlenebilir olur.
* **Windows Geliştirme vs Linux Üretim Eşitliği:**
  * Tüm dosya yolları `pathlib.Path` ile işlenir; DB'de her zaman göreli POSIX yolu (`uploads/...`, `evidence/...`) saklanır.
  * Görüntü okumaları (A4.4'te düzeltildiği üzere) Windows Unicode yollarıyla uyumludur (`np.fromfile` + `cv2.imdecode`).
  * Windows geliştirme ortamında: PostgreSQL Docker'da, FastAPI API (`uvicorn`) ve Vision Worker (`python -m app.workers.vision_worker`) yerel `.venv` içinde iki ayrı terminalde/script ile çalıştırılır.
  * Linux üretim ortamında: API (Gunicorn/Uvicorn) ve Worker (`systemd` servisi veya NVIDIA Container Toolkit kullanan container) aynı PostgreSQL 16 ve paylaşılan `storage/` birimine bağlanır; kod değişikliği gerekmez.
