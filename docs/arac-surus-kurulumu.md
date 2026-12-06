# Araçta Gerçek Zamanlı Yol Hasarı Tespiti: Kurulum

Laptop araçta modeli çalıştırır. Android telefon ön cama takılır ve iki işi birden yapar: görüntüyü **IP Webcam** ile, konumu **GPSLogger** ile laptopa gönderir. Laptop ile telefon arasındaki bağlantı telefonun hotspot'udur; mobil veri harcanmaz, trafik yerel ağda kalır.

```
Telefon (ön cam)                       Laptop (araç içinde, RTX GPU)
 IP Webcam  ── video (MJPEG) ──────►  worker: YOLO (çatlak + çukur), ~30 FPS
 GPSLogger  ── konum (1/sn, HTTP) ──►  backend: her tespite o anki konum
                                       tarayıcı: canlı görüntü + GPS durumu + harita
```

## 1. Bir kerelik hazırlık

**Telefona iki uygulama kurun:**
- **IP Webcam** (Pavel Khlebovich, Play Store). Görüntüyü yerel ağa yayınlar.
- **GPSLogger for Android** (mendhak; Play Store veya F-Droid). Konumu her saniye laptopa gönderir.

**`.env` dosyasına GPS token ekleyin.** Bu, telefonun laptopa konum gönderirken kullandığı paroladır. Üretmek için:

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(16))"
```

Çıkan değeri `.env` dosyasına `GPS_INGEST_TOKEN=<değer>` satırı olarak yazın. Bu değeri kimseyle paylaşmayın.

**Veritabanını güncelleyin** (yeni `gps_fixes` tablosu):

```powershell
cd backend; ..\.venv\Scripts\alembic.exe upgrade head; cd ..
```

**Güvenlik duvarında 8000 portunu açın.** Yönetici PowerShell'de bir kez çalıştırın:

```powershell
New-NetFirewallRule -DisplayName "RoadGuard backend 8000" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow -Profile Private,Public
```

## 2. Telefon ayarları

**IP Webcam:**
- Video tercihleri:
  - Çözünürlük **1280x720**
  - Kalite **%60-70**
  - FPS sınırı **30**
  - Yön **yatay** (landscape)
- Şifre ayarları: **kapalı**. Sistem, adreste kullanıcı adı/şifre olan akışları kabul etmez.
- Ekranın kapanmaması için "Prevent going to sleep" seçeneğini açın.
- Ayarlar bitince en alttaki **Start server**'a basın. Ekranda `http://192.168.x.x:8080` gibi bir adres görünür. Akış adresi bunun sonuna `/video` eklenmiş halidir.

**GPSLogger:**
- **Logging details → Log to custom URL** bölümünde:
  - **Allow** açık.
  - **URL** (LAPTOP-IP adımı 3'te bulunur):
    ```
    http://LAPTOP-IP:8000/api/v1/gps/ingest?token=GPS_INGEST_TOKEN&lat=%LAT&lon=%LON&timestamp=%TIMESTAMP&acc=%ACC&spd=%SPD
    ```
  - **HTTP Method:** GET.
- **Performance** bölümünde:
  - **Logging interval** 1 saniye.
  - **Distance filter** 0.
  - **Log GPS/GNSS locations** açık.

## 3. Her sürüşte

1. Telefonda **hotspot**'u açın ve laptopu bu hotspot'a bağlayın.
2. Laptopta Windows'un hotspot ağını "Özel ağ" olarak tanımasına izin verin.
3. Telefonda IP Webcam'de **Start server**'a basın. Ekranda telefonun adresi görünür, örneğin `http://192.168.43.1:8080`.
4. Laptopta üç pencere açın:
   ```powershell
   .\scripts\dev-backend.ps1 -Lan     # telefondan erişilebilir; laptopun IP adresini yazar
   .\scripts\dev-worker.ps1
   .\scripts\dev-frontend.ps1
   ```
   `-Lan` ile başlayan backend, laptopun IP adresini (LAPTOP-IP) ekrana yazar. GPSLogger URL'inde bu adres kullanılır.
5. Telefonda GPSLogger'ı başlatın.
6. Tarayıcıda **Analizler → Kamera ile Canlı Analiz** bölümünü açın.
   - **Kaynak:** "Telefon kamerası (araç)".
   - **Akış adresi:** `http://192.168.43.1:8080/video` (telefonda görünen adres + `/video`).
   - **Kamerayı Başlat**'a basın.
7. Canlı sayfada **Telefon GPS** kartının yeşil yazmasını bekleyin, örneğin "Canlı · 1 sn önce · ±4 m · 38 km/sa". Kart yeşil değilse GPSLogger URL'ini ve güvenlik duvarını kontrol edin.
8. Sürün. Hasarlar canlı görüntüde kutu içinde görünür. Kayıtlar yaklaşık 15 saniyede bir yazılır ve **Harita** sayfası 15 saniyede bir yenilenir.
9. Bitince **Durdur ve Kaydet**'e basın; kalan tespitler de kaydedilir.

## 4. İpuçları

- **Montaj:**
  - Telefonu ön camın ortasına, yolu ufka kadar görecek açıda sabitleyin. Kaputun kadrajı az kaplaması daha iyidir.
  - Modelin eğitildiği RDD2022 verisi de bu açıdan çekilmiştir.
- **Hız:** 30-50 km/sa idealdir. Çok hızlıda küçük çatlaklar bulanıklaşır.
- **Gecikme:** Sistem her an yalnızca en son kareyi işler, böylece gecikme birikmez. Wi-Fi kısa süre koparsa akış otomatik yeniden bağlanır. 15 saniyeden uzun kopmada oturum kapanır; tespitler kaydedilmiş olur.
- **Konum doğruluğu:**
  - Her tespitin konumu, tespit anındaki iki GPS noktası arasından hesaplanır.
  - 10 saniyeden uzun GPS boşluğunda (örneğin tünel) tespit konumsuz kaydedilir; yanlış konum uydurulmaz.
  - ±50 metreden kötü ölçümler kullanılmaz.
- **Isınma ve batarya:** Telefonu şarja takın. Kamera, hotspot ve GPS birlikte telefonu ısıtır; havalandırma ızgarasına yakın bir tutucu iyi olur.
- **Aynı hasar birden çok karede görülürse** takip sistemi onu tek tespit olarak kaydeder.
- **Ön test:** Arabaya binmeden önce aynı kurulumu evde deneyin. Telefonu masaya koyup bir çatlak/çukur fotoğrafına tutmak yeterli; GPS kartı yeşil olmalı ve görüntü akmalı.

## Sorun giderme

| Belirti | Çözüm |
|---|---|
| "Telefon kamerası akışına bağlanılamadı" | Laptop telefonun hotspot'una bağlı mı? IP Webcam'de sunucu açık mı? Adres `/video` ile bitiyor mu? |
| GPS kartı "Henüz konum gelmedi" | Backend `-Lan` ile mi başlatıldı? Güvenlik duvarı kuralı eklendi mi? URL'deki token `.env` ile aynı mı? |
| GPS kartı "Canlı GPS kapalı" | `.env` dosyasında `GPS_INGEST_TOKEN` boş; doldurup backend'i yeniden başlatın. |
| Görüntü akıyor ama geride kalıyor | IP Webcam çözünürlüğünü 1280x720'ye, kaliteyi %60'a düşürün. |
