# RoadGuard

Gerçek zamanlı bilgisayarlı görü, yol hasarı tespiti (çukur ve çatlak), haritalama ve bakım önceliklendirme platformu.

> **Mevcut Durum:** Aşama A1 (Altyapı ve Proje İskeleti) tamamlandı. Veritabanı şeması, kimlik doğrulama, görüntü işleme hattı, model ağırlıkları ve uygulama ekranları sonraki aşamalarda eklenecektir.

## Klasör Yapısı

- `backend/` — FastAPI tabanlı REST & WebSocket API ve oturum yönetimi
- `vision/` — FastAPI'den bağımsız görüntü işleme paketi (`roadguard_vision`)
- `frontend/` — React + TypeScript + Vite + Tailwind CSS v4 arayüzü
- `config/` — Merkezi yapılandırma dosyaları (`priority.yaml`)
- `training/` — Veri seti inceleme ve model eğitim alanı
- `docs/` — Mimari dokümanı (`architecture.md`) ve lisans envanteri (`licenses.md`)
- `scripts/` — Windows PowerShell kurulum, geliştirme ve test betikleri

## Ön Gereksinimler

- **Python** 3.11+
- **Node.js** 22+ ve **npm** 10+
- **Docker Desktop** (yalnızca PostgreSQL 16 ve test veritabanı konteynerleri için; backend ve görüntü işleme yerel kameraya erişebilmek için Windows üzerinde doğrudan çalıştırılır)

## Hızlı Kurulum (Windows PowerShell)

1. Ortam dosyasını oluşturun:
   ```powershell
   Copy-Item .env.example .env
   Copy-Item frontend\.env.example frontend\.env
   ```
   `.env` içindeki `POSTGRES_PASSWORD` ve `DATABASE_URL` parolalarını güncelleyin.

2. PostgreSQL veritabanını başlatın (Docker Desktop kurulduktan sonra):
   ```powershell
   docker compose up -d db
   ```
   Test veritabanı (`roadguard_test`, port 5433, `tmpfs`) için:
   ```powershell
   docker compose --profile test up -d db-test
   ```

3. Python sanal ortamı ve Node bağımlılıklarını kurun:
   ```powershell
   .\scripts\setup.ps1
   ```

## Çalıştırma ve Test

- **Backend geliştirme sunucusu:** `.\scripts\dev-backend.ps1` (http://127.0.0.1:8000/api/v1/system/health)
- **Frontend geliştirme sunucusu:** `.\scripts\dev-frontend.ps1` (http://localhost:5173)
- **Tüm test ve lint kontrolleri:** `.\scripts\test-all.ps1`

## Bilinen Sınırlamalar (A1)

- Henüz eğitilmiş/indirilmiş YOLO ağırlığı bulunmamaktadır (A5 aşamasında entegre edilecektir); sistem model olmadan sahte tespit üretmez.
- PostgreSQL tabloları ve Alembic migration'ları A3 aşamasında oluşturulacaktır. Veritabanı çalışmıyorken `/api/v1/system/health` uç noktası `status: "degraded"` ve `database.status: "unreachable"` döner.
- Lisans bilgileri ve doğrulama durumu için [docs/licenses.md](docs/licenses.md) dosyasına bakın.
