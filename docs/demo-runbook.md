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
| 5b | Hasar Detayı → İş Emri | Ekip + tarih + tahmini maliyet → kaydet (otomatik "Bakım Planlandı"); "Aynı Noktadaki Tespit Geçmişi" kartı | "Aynı çukur 15 m içinde kaç kez görüldüyse burada; öncelikteki tekrar puanı buradan gelir." |
| 5c | Hasar Tespitleri → Bakım Planı | Açık / geciken iş emirleri, toplam tahmini ve gerçekleşen maliyet | "Belediye ekibi işi buradan takip eder; geciken işler kırmızı." |
| 6 | Hasar Haritası | Kümelenmiş işaretler, tekrar eden noktalar | "Konum GPX / EXIF / elle girilir; uydurulmaz. Bu sunum verisi DEMO." |
| 7 | Raporlama | Tür ve durum dağılımı, zaman serisi; **PDF Rapor** indir ve aç | "Filtrelere göre tek tıkla belediyeye gönderilebilir rapor: özet, kanıt görselleri, liste." |
| 8 | Model ve Sistem | Ağırlık SHA256 doğrulaması, fusion üyeleri, worker durumu | "Model: baseline çatlaklar + kendi eğittiğimiz çukur uzmanı." |

## Model sonuçları (soru gelirse)

- RDD2022 internal_test (4.641 görsel, tek seferlik ölçüm): mAP@50 **0.485 → 0.569**; çukur AP@50 **0.001 → 0.335**.
- Kök neden: hazır modelin "çukur" sınıfı farklı RDD kodlarıyla eğitilmişti; temiz D40 etiketleriyle uzman model eğitildi. Ayrıntı: `docs/reports/a6-5/`.
- Yüklenen görsellerde çukur modeli TTA (test zamanı çoğaltma) ile çalışır: val'de eşik 0.15'te F1 **0.381 → 0.419**, recall **0.30 → 0.36**. Canlı kamera/video TTA kullanmaz, FPS değişmez.
- Bulut GPU denemesi (Kaggle T4, yolo11m @1024): çukur AP@50 **0.395** (P1: 0.364, P1+TTA: 0.389) ama ~4 kat yavaş. Kazanç TTA'ya göre 0.006 olduğu için hızlı model + TTA seçildi. Ayrıntı: `docs/reports/a6-5/p1_inference_quickwins.json`.
- Yakın çekim/elde çekilmiş çukur fotoğrafları için yüklenen görsellerde ikinci bir çukur modeli (P3) devrede: yakın çekim testinde recall **0.24 → 0.48**, F1 **0.354 → 0.567**; araç kamerası (RDD) doğrulamasında F1 0.412 → 0.404 (pratikte aynı). P3 tek başına RDD'de geriledi (AP@50 0.364 → 0.309), bu yüzden P1'in yerine değil yanına, yalnız yüklenen görsellerde kullanılıyor. Ayrıntı: `docs/reports/a6-5/p3_closeup_ensemble.json`.
- Bilinen sınır: çukur recall'ı canlıda ~0.30 (yüksek kesinlik tercih edildi).

## Bir şey ters giderse

| Belirti | Çözüm |
|---|---|
| Analiz "Kuyrukta" kalıyor | Worker terminali açık mı? `.\scripts\dev-worker.ps1` |
| Giriş "çok fazla deneme" diyor | 15 dk kilit; ya da backend'i yeniden başlatın |
| Kamera açılmıyor | Başka uygulama (Zoom/Teams) kamerayı kullanıyor olabilir; kapatın |
| Harita boş | Konumlu kayıt yok: `load_demo` komutunu çalıştırın |
