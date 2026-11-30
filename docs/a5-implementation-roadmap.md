# RoadGuard — A5 Uygulama Yol Haritası (A5.2 – A5.5)

Bu yol haritası, [a5-integration-architecture.md](./a5-integration-architecture.md) dokümanında tasarlanan Backend–Vision entegrasyonunun küçük, doğrulanabilir ve geri alınabilir adımlarla uygulanmasını planlar.

> [!IMPORTANT]
> Her alt aşama kendi birim/entegrasyon testleri (`pytest` gerçek PostgreSQL `roadguard_test` üzerinde) ve `ruff` kontrolleri geçtikten sonra yerel Conventional Commit olarak kaydedilir.

---

## Faz Özeti

| Aşama | Başlık | Ana Çıktı | Ön Koşul |
|---|---|---|---|
| **A5.1** | Mimari Analiz ve Teknik Tasarım | `docs/a5-integration-architecture.md`, `docs/a5-implementation-roadmap.md` | A1–A4 tamamlanmış |
| **A5.2** | Veritabanı Güncellemesi, Depolama ve Kuyruk Servisleri | Alembic migration `0002`, `StorageService`, `AnalysisService`, `JobQueueService` | A5.1 onayı |
| **A5.3** | Vision Adapter ve Uzun Ömürlü Worker | `VisionAdapter`, `python -m app.workers.vision_worker`, sinyal/iptal/stale-lock kurtarma | A5.2 |
| **A5.4** | Priority Engine, Idempotent Kalıcılık ve Kanıt Kaydı | `PriorityService` (`config/priority.yaml`), `DetectionPersistenceService` (`ON CONFLICT DO NOTHING`) | A5.3 |
| **A5.5** | Analiz, Tespit ve Kanıt API Uç Noktaları | `/api/v1/analyses*`, `/detections/{id}`, `/evidence/{id}/{variant}`, worker health, `apiClient` Multipart uyumu | A5.4 |

---

## A5.2 — Backend Analiz Servisleri, Depolama ve İş Kuyruğu

* **Amaç:** Veritabanı şemasını kuyruklu ve tekil-görsel destekli analizler için minimum düzeyde güncellemek; güvenli dosya depolama, analiz oturumu yaşam döngüsü ve PostgreSQL `SKIP LOCKED` iş kuyruğunu geliştirmek.
* **Yapılacak İşler:**
  1. `backend/app/models/enums.py` içine `SourceType.IMAGE` ve `SessionStatus` (`PENDING`, `QUEUED`, `PROCESSING`, `CANCELLED`) değerlerini eklemek.
  2. `backend/app/models/analysis_session.py` ve `detection.py` modellerini güncellemek; yeni Alembic migration `0002_analysis_queue_and_image_support.py` oluşturmak (`track_id` nullable, `analysis_sessions` kuyruk/dosya/iptal alanları ve kısmi kuyruk indeksi).
  3. `backend/app/core/config.py` içine depolama, dosya boyutu/disk limiti ve worker kuyruk ayarlarını eklemek (`STORAGE_ROOT`, `MAX_IMAGE_UPLOAD_MB`, `MAX_VIDEO_UPLOAD_MB`, `MIN_FREE_DISK_MB`, `WORKER_*`).
  4. `StorageService` (magic-byte + OpenCV doğrulama, streaming boyut sınırı, UUID dosya adı, path-traversal koruması, aktif oturum koruma) ve `JobQueueService` (`enqueue`, `claim_next_job` with `SKIP LOCKED`, `update_heartbeat`, `recover_stale_jobs`, `mark_cancel_requested`) yazmak.
  5. `AnalysisService` ile oturum oluşturma, kullanıcı bazlı aktif kuyruk limiti ve iptal kurallarını yazmak.
* **Etkilenecek/Eklenecek Dosyalar:**
  * `backend/app/models/{enums.py,analysis_session.py,detection.py}`
  * `backend/migrations/versions/0002_analysis_queue_and_image_support.py`
  * `backend/app/core/config.py`
  * `backend/app/services/{storage_service.py,job_queue.py,analysis_service.py}`
  * `backend/tests/{db/,services/}` altında yeni testler
* **Bağımlılıklar:** `docker compose --profile test up -d db-test`, `python-multipart` (`backend/pyproject.toml` hazırlığı).
* **Test Senaryoları:**
  * Gerçek PostgreSQL `roadguard_test` üzerinde `alembic upgrade head` ve `downgrade` doğrulaması.
  * Geçerli/geçersiz magic-byte, bozuk görüntü/video, boyut aşımı, path traversal (`../`) ve `IMAGE` `track_id=NULL` kısıt testleri.
  * İki eşzamanlı oturumun aynı `QUEUED` işi yalnızca bir kez alması (`SKIP LOCKED`), bayat heartbeat (`attempt_count < max_attempts`) kurtarma ve kuyruktayken iptal testleri.
* **Tamamlanma Kriterleri:** Tüm yeni ve mevcut backend/vision testleri 0 atlama ile geçer; `ruff check backend vision scripts` temiz çıkar.

---

## A5.3 — Vision Worker ve Adapter Entegrasyonu

* **Amaç:** `roadguard_vision` çekirdeğini FastAPI/SQLAlchemy bağımlılığı eklemeden uzun ömürlü bir Python worker sürecinde çalıştırmak ve RTX 3050 VRAM'ini tek model yüklemesiyle korumak.
* **Yapılacak İşler:**
  1. `VisionAdapter` sınıfını yazmak: aktif `ModelVersion` (veya konfigüre edilen `rdd2022-yolov8s.pt` + `model_classes.yaml`) ile `YoloRoadDamageDetector`'ı bir kez yüklemek, `ImageSource`/`VideoFileSource` ve `VisionPipeline` örneğini bağlamak.
  2. `python -m app.workers.vision_worker` modülünü oluşturmak: tek seferlik model yükleme, polling döngüsü, `on_frame` içinde heartbeat + `frames_processed` + `cancel_requested` kontrolü.
  3. Graceful shutdown (`SIGINT`/`SIGTERM`), stale lock recovery ve hata durumunda `system_errors` kaydı mekanizmasını eklemek.
  4. `worker_heartbeat` durumunu sistem izleme için kaydetmek (`app_settings` veya hafif heartbeat kaydı).
* **Etkilenecek/Eklenecek Dosyalar:**
  * `backend/app/services/vision_adapter.py`
  * `backend/app/workers/{__init__.py,vision_worker.py}`
  * `backend/pyproject.toml` (gerekirse worker girişi ve yerel `roadguard-vision` bağlantısı)
  * `backend/tests/workers/test_vision_worker.py`
* **Bağımlılıklar:** A5.2 ve A4 `roadguard_vision` paketi.
* **Test Senaryoları:**
  * Sahte/gerçek detektör ile worker'ın tek `QUEUED` işi alıp `VisionPipeline` çalıştırması, modeli yeniden yüklememesi.
  * İşleme ortasında `cancel_requested=True` olduğunda oturumun `CANCELLED` olup kaynakların kapatılması.
  * Worker istisnasında `status=FAILED` ve `system_errors` kaydının oluşması; worker çökmesinde başka işlere geçiş veya bayat kilit kurtarma.
* **Tamamlanma Kriterleri:** `roadguard_vision` içinde sıfır backend import'u doğrulanır; CUDA/CPU worker testi ve Ruff temiz geçer.

---

## A5.4 — PostgreSQL Sonuç Kayıtları, Öncelik Skorlama ve Kanıt Yönetimi

* **Amaç:** `VisionPipeline` tarafından üretilen olayları `config/priority.yaml` kurallarına göre puanlamak, PostgreSQL'e duplicate oluşturmadan kaydetmek ve `EvidenceWriter` çıktılarını doğrulamak.
* **Yapılacak İşler:**
  1. `PriorityService` (`backend/app/services/priority_service.py`) yazmak: `config/priority.yaml` dosyasını okuyarak `severity`, `size`, mevcutsa `recurrence` bileşenleriyle normalize edilmiş karar destek skoru ve `priority_breakdown` JSONB üretmek (confidence skorunun katılmadığını test etmek).
  2. `DetectionPersistenceService` (`backend/app/services/detection_persistence.py`) yazmak: PostgreSQL `INSERT ... ON CONFLICT (event_key) DO NOTHING`, `Evidence` satırı ve ilk `DetectionStatusHistory` (`entry_type='STATUS_CHANGE'`, `new_status='PENDING'`) kaydını tek transaction içinde yazmak.
  3. `VisionWorker` iş tamamlama adımını `DetectionPersistenceService` + `AnalysisService.complete_session()` ile bağlamak.
* **Etkilenecek/Eklenecek Dosyalar:**
  * `backend/app/services/{priority_service.py,detection_persistence.py}`
  * `backend/app/workers/vision_worker.py` (sonuç kalıcılığı entegrasyonu)
  * `backend/tests/services/{test_priority_service.py,test_detection_persistence.py}`
* **Bağımlılıklar:** A5.3, `config/priority.yaml`, `EvidenceWriter`.
* **Test Senaryoları:**
  * Eksik GPS verisiyle ağırlık normalizasyonu ve karar destek skorunun aralık (`0–100`) testleri.
  * Aynı `event_key` ile ikinci kez çalıştırmada `detections` ve `evidence` tablolarında duplicate oluşmaması (`ON CONFLICT DO NOTHING`).
  * Transaction içi hata simülasyonunda kısmi `detection` / `evidence` kaydı kalmaması (atomik rollback).
  * Gerçek görüntü/video üzerinde uçtan uca DB + JPEG kanıt doğrulaması.
* **Tamamlanma Kriterleri:** Gerçek PostgreSQL `roadguard_test` üzerinde tüm idempotency ve transaction testleri geçer.

---

## A5.5 — API Üzerinden Analiz Başlatma, Durum İzleme ve Kanıt Sunumu

* **Amaç:** Kullanıcının yükleme, durum takibi, iptal, tespit inceleme ve yetkili kanıt görüntüleme işlemlerini güvenli FastAPI uç noktalarıyla sunmak ve frontend API istemcisini multipart yüklemeye hazır hale getirmek.
* **Yapılacak İşler:**
  1. `backend/pyproject.toml` içine `python-multipart` bağımlılığını eklemek.
  2. Pydantic şemalarını (`backend/app/schemas/analysis.py`, `detection.py`) ve API router'larını (`backend/app/api/v1/{analyses.py,detections.py,evidence.py}`) oluşturup `api/v1/router.py` altına bağlamak.
  3. `GET /api/v1/system/health` yanıtına worker canlılık bilgisi (`worker`) eklemek (mevcut kontratı bozmadan).
  4. `frontend/src/services/apiClient.ts` içindeki `requestJson` fonksiyonunun `FormData` gövdesinde `Content-Type: application/json` dayatmamasını sağlamak (CSRF header korunarak).
* **Etkilenecek/Eklenecek Dosyalar:**
  * `backend/pyproject.toml`
  * `backend/app/schemas/{analysis.py,detection.py}`
  * `backend/app/api/v1/{analyses.py,detections.py,evidence.py,system.py,router.py}`
  * `frontend/src/services/apiClient.ts` (minimal `FormData` desteği)
  * `backend/tests/api/{test_analyses.py,test_evidence.py}`
* **Bağımlılıklar:** A5.2–A5.4.
* **Test Senaryoları:**
  * Kimliksiz (`401`), CSRF eksik (`403`), başka operatörün analiz/kanıtına erişim (`403/404`), admin erişimi (`200`).
  * Görüntü/video yükleme -> `202 QUEUED` -> worker işleme simülasyonu/gerçek koşu -> `GET /analyses/{id}/results` -> `GET /evidence/{id}/annotated` (`Cache-Control: private, no-store`).
  * İptal akışı (`POST /analyses/{id}/cancel`) ve zaten tamamlanmış oturumda `409 Conflict`.
* **Tamamlanma Kriterleri:** Backend/Vision pytest, Ruff ve Frontend build/testlerinin tamamı hatasız geçer.

---

## Riskler ve Azaltma Önlemleri

| Risk | Olası Etki | Azaltma Önlemi |
|---|---|---|
| **RTX 3050 4 GB VRAM yetersizliği** | Büyük videolarda veya eşzamanlı model yüklemede CUDA OOM | Worker `concurrency=1`, model bellekte 1 kez yüklenir, `imgsz=640`, yarı hassasiyet/bellek temizliği opsiyonu ve gerekirse CPU fallback. |
| **Worker ani kapanması (crash / elektrik)** | Oturumun sonsuza dek `PROCESSING` kalması | Periyodik `heartbeat_at` güncellemesi + startup ve poll döngüsünde bayat kilit kurtarma (`attempt_count < max_attempts`). |
| **Büyük video yüklemelerinde API bellek şişmesi** | FastAPI RAM artışı / OOM | Streaming chunk okuma ile diske yazma ve boyut aşımında anında akışı kesme (`413`). |
| **Windows vs Linux yol ve kilitleme farkları** | Türkçe/Unicode yollar veya açık dosya silme hataları | DB'de göreli POSIX yol, `np.fromfile` + `cv2.imdecode`, `source.close()` garantisi ve aktif işte silme engeli. |
| **Yeniden çalıştırmada duplicate kayıt** | Aynı hasarın birden fazla tespit olarak kaydedilmesi | Deterministik `event_key` + PostgreSQL `UNIQUE` + `ON CONFLICT DO NOTHING` + atomik transaction. |
