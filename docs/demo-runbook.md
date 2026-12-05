# RoadGuard — Sunum Demo Akışı

Toplam süre ~10 dakika. Tüm sayılar canlı sistemden gelir; hiçbir metrik elle girilmez.

## Sunumdan bir gün önce

1. Docker Desktop'ı açın, `docker compose up -d db`.
2. Üç terminalde: `.\scripts\dev-backend.ps1`, `.\scripts\dev-worker.ps1`, `.\scripts\dev-frontend.ps1`.
3. DEMO verisini yükleyin (bkz. README, "Sunum verisi"):
   `cd backend; ..\.venv\Scripts\python.exe -m app.db.load_demo C:\RoadGuardData\RDD2022\prepared\pothole_specialist\images\val --count 40`
4. Tarayıcıda http://localhost:5173 adresinde giriş yapın, Genel Bakış ve Hasar Haritası'nın dolu olduğunu kontrol edin.
5. Canlı kamera için bilgisayarın kamerasını bir kez deneyin (Analizler → "Kamera ile Canlı Analiz" → Kamerayı Başlat). Yol görüntüsü yoksa telefonda bir yol videosu/fotoğrafı açıp kameraya gösterin.
6. Yönetici parolasını bilmiyorsanız: `cd backend; ..\.venv\Scripts\python.exe -m app.db.reset_password <e-posta>`.

## Sunum sırası

| # | Ekran | Gösterilecek | Söylenecek |
|---|---|---|---|
| 1 | Genel Bakış | Toplam / kritik açık tespit, trend grafiği, DEMO sayısı | "Panolar gerçek kayıtlardan hesaplanır; DEMO verisi ayrıca sayılır." |
| 2 | Analizler | Bir yol görseli yükleme → kuyruk → tamamlandı | "Yükleme kuyruğa girer, ayrı worker GPU'da işler." |
| 3 | Analizler → Kamera | Canlı MJPEG, ölçülen FPS ve gecikme, duraklat/devam/durdur | "FPS ve gecikme ölçülen değerlerdir (RTX 3050'de fusion ~31 FPS)." |
| 4 | Hasar Tespitleri | Filtre (tür, öncelik, durum), sıralama, CSV dışa aktarma | "Aynı hasar ByteTrack ve olay anahtarıyla bir kez kaydedilir." |
| 5 | Hasar Detayı | Kanıt görseli, öncelik açıklaması, durum: İncelenecek → Planlandı, not | "Öncelik = şiddet + büyüklük + tekrar; güven skoru önceliğe girmez." |
| 6 | Hasar Haritası | Kümelenmiş işaretler, tekrar eden noktalar | "Konum GPX / EXIF / elle girilir; uydurulmaz. Bu sunum verisi DEMO." |
| 7 | Raporlama | Tür ve durum dağılımı, zaman serisi | |
| 8 | Model ve Sistem | Ağırlık SHA256 doğrulaması, fusion üyeleri, worker durumu | "Model: baseline çatlaklar + kendi eğittiğimiz çukur uzmanı." |

## Model sonuçları (soru gelirse)

- RDD2022 internal_test (4.641 görsel, tek seferlik ölçüm): mAP@50 **0.485 → 0.569**; çukur AP@50 **0.001 → 0.335**.
- Kök neden: hazır modelin "çukur" sınıfı farklı RDD kodlarıyla eğitilmişti; temiz D40 etiketleriyle uzman model eğitildi. Ayrıntı: `docs/reports/a6-5/`.
- Bilinen sınır: çukur recall'ı ~0.29 (yüksek kesinlik tercih edildi). Bulut GPU'da daha büyük modelle iyileştirme sürüyor.

## Bir şey ters giderse

| Belirti | Çözüm |
|---|---|
| Analiz "Kuyrukta" kalıyor | Worker terminali açık mı? `.\scripts\dev-worker.ps1` |
| Giriş "çok fazla deneme" diyor | 15 dk kilit; ya da backend'i yeniden başlatın |
| Kamera açılmıyor | Başka uygulama (Zoom/Teams) kamerayı kullanıyor olabilir; kapatın |
| Harita boş | Konumlu kayıt yok: `load_demo` komutunu çalıştırın |
