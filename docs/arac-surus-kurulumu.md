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

## 5. Uzaktan mod: laptop evde/yurtta, telefon arabada

Laptopun araçta olması gerekmez. Telefon, mobil internet üzerinden yurttaki laptopa bağlanır. Yurt ağı dışarıdan doğrudan erişime kapalı olduğu için **Tailscale** kullanılır: ücretsiz bir özel VPN'dir ve iki cihazı nerede olurlarsa olsunlar aynı ağdaymış gibi bağlar. Port yönlendirme gerekmez.

```
Telefon (araç, mobil veri) ── Tailscale ──► Laptop (yurt, şarjda, uyku kapalı)
 IP Webcam  ── H.264 (RTSP) ─────────────►  worker
 GPSLogger  ── konum ─────────────────────►  backend
 Tarayıcı   ◄── arayüz (oturumu başlatmak için)
```

### Bir kerelik

1. **Tailscale kurulumu:** https://tailscale.com adresinden laptopa (Windows), telefona da Play Store'dan kurun. İkisinde de **aynı hesapla** giriş yapın. Her cihaz `100.x.y.z` biçiminde sabit bir adres alır; adresler Tailscale uygulamasında görünür.
2. **Güvenlik duvarı:** Yönetici PowerShell'de arayüz portunu da açın:
   ```powershell
   New-NetFirewallRule -DisplayName "RoadGuard 8000+5173" -Direction Inbound -LocalPort 8000,5173 -Protocol TCP -Action Allow -Profile Private,Public
   ```
3. **Uyku modunu kapatın:** Laptop sürüş boyunca açık kalmalı. Şarja takılıyken uyku modu:
   ```powershell
   powercfg /change standby-timeout-ac 0
   ```
4. **Gecikme düzeltmesi:** `.env` dosyasına `LIVE_STREAM_DELAY_MS=1000` satırını ekleyin. Görüntü laptopa yaklaşık 1 saniye gecikmeyle ulaşır; bu ayar her tespitin konumunu o kadar geriye kaydırarak düzeltir. Düzeltme olmazsa 50 km/sa'te tespitler haritada yaklaşık 14 m ileri kayar.

### Telefon ayarları (uzaktan mod)

**IP Webcam:**
- **Çözünürlük:** 1280x720, mobil veri kısıtlıysa 960x540. **Ses:** kapalı. Ayrıca **"Run in background"** seçeneğini açın.
- **Akış formatı:** Mobil veride MJPEG (`/video`) değil **RTSP/H.264** kullanın; veri kullanımı 5-6 kat azalır.
  - Sunucu açıkken telefonun tarayıcısında `http://127.0.0.1:8080` adresine girin; RTSP adresi orada yazar. Genellikle `rtsp://TELEFON-IP:8080/h264_ulaw.sdp` biçimindedir.
  - Adresi önce laptopta **VLC** ile deneyin (Medya → Ağ Akışını Aç). VLC'de görüntü geliyorsa sistem de alır.

**GPSLogger:** URL'de laptopun **Tailscale adresini** kullanın:
```
http://LAPTOP-100.x:8000/api/v1/gps/ingest?token=GPS_INGEST_TOKEN&lat=%LAT&lon=%LON&timestamp=%TIMESTAMP&acc=%ACC&spd=%SPD
```
- **Performans** ekranında (Türkçe arayüz):
  - **Günlüğe kaydetme aralığı** `1`. Varsayılanı 60 saniyedir.
  - **Mesafe filtresi** `0`.
  - **Doğruluk Filtresi** `0`. Varsayılan 40 m'dir ve kapatılmazsa sinyal zayıfladığında konum gelmez olur; ±50 metreden kötü konumları sistem zaten kendisi eler.
  - **GPS/GNSS** ve **İnternet ağ** konumları açık.
- **Samsung:** GPSLogger, IP Webcam ve Tailscale için **Pil → Kısıtlamasız** seçin ve üçünü **Hiç uyku moduna geçmeyen uygulamalar** listesine ekleyin.
- **IP Webcam → Optional permissions → Allow streaming in background** açık olsun. Kapalıysa tarayıcıya geçince kamera durur.

### Her sürüşte

1. **Yurtta, çıkmadan önce:** Laptop şarjda ve Tailscale açık olsun. Üç pencereyi başlatın:
   ```powershell
   .\scripts\dev-backend.ps1 -Lan
   .\scripts\dev-worker.ps1
   .\scripts\dev-frontend.ps1 -Lan
   ```
2. **Arabada, hareket etmeden önce:**
   1. Telefonda Tailscale'i açın, ardından IP Webcam'de **Start server**'a basın ve GPSLogger'ı başlatın.
   2. Telefonun tarayıcısında `http://LAPTOP-100.x:5173` adresini açıp giriş yapın.
   3. **Analizler → Kamera ile Canlı Analiz** bölümünde **Kaynak** olarak "Telefon kamerası (araç)" seçin.
   4. **Akış adresi** alanına `rtsp://TELEFON-100.x:8080/h264_ulaw.sdp` girin ve **Kamerayı Başlat**'a basın.
   5. Telefon GPS kartı yeşil olunca telefonu tutucuya yerleştirin.
3. **Sürüş sırasında telefona dokunmayın.** Canlı izlemeye gerek yok: tespitler laptopa kaydedilir, haritada sonradan görülür. Canlı görüntüyü telefonda açık tutmak ayrıca veri harcar.
4. **Dönüşte:** Telefondan ya da laptoptan **Durdur ve Kaydet**'e basın.

### Sürüş videosu

Canlı oturumun işlenmiş görüntüsü (tespit kutularıyla) laptopta `storage/recordings/` klasörüne MP4 olarak kaydedilir. Kayıt 5 dakikalık parçalara bölünür; sürüş ortasında bir kopma olursa yalnızca son parça kaybolur. Videolar analiz sayfasındaki **Sürüş Videosu** bölümünden izlenir ve indirilir.
- Kayıt mobil veri harcamaz, çünkü laptopta yapılır. Diskte saatte yaklaşık 4-5 GB yer kaplar.
- Kapatmak için `.env` dosyasına `LIVE_RECORD_VIDEO=false` yazın.
- Ayrıca kutusuz **ham** kamera görüntüsü de kaydedilir: `session_<id>_raw_partNNN.mp4`.
  - Bu dosyalar arayüzde görünmez. Modelleri sahada ölçmek ve yeniden eğitmek için kullanılır, çünkü işlenmiş videodaki kutular ve FPS yazısı değerlendirmeyi bozar.
  - Disk kullanımını yaklaşık iki katına çıkarır. Kapatmak için `LIVE_RECORD_RAW=false` yazın.

### Bilmeniz gerekenler

- **Veri kullanımı:** RTSP/H.264 720p ile saatte yaklaşık **0,7-1,5 GB**. MJPEG kullanılırsa saatte 5 GB'ı geçer.
- **Çekim gücü:** Zayıf çekimde kareler atlanır. 15 saniyeden uzun kopmada oturum kapanır; o ana kadarki tespitler kaydedilmiş olur. Tekrar başlatmak için arabayı durdurup oturumu yeniden açın.
- **Tespit hızı:** Laptop, mobil bağlantının taşıyabildiği kadar kareyi işler; genellikle saniyede 10-20 kare.
- **Konum:** GPS telefonun saatiyle gelir; görüntü gecikmesini `LIVE_STREAM_DELAY_MS` ayarı düzeltir.
- **Model yapılandırması:** Araç içi kullanım için `.env` dosyasına `VISION_FUSION_CONFIG_PATH=vision/configs/fusion_v2.yaml` yazın.
  - Bu yapılandırma çukur modelini görüntünün yol bandında (yükseklik 0,45-0,90) 960 px ile çalıştırır.
  - Parke taşı üzerindeyken çatlak alarmlarını susturur.
  - Yol bandı oturum 55'teki telefon tutucusuna göre seçildi. Telefonu tutucuya benzer açıyla yerleştirin: yol görüntünün alt yarısında, kaput en altta kalsın.
  - Ölçümler: `docs/reports/saha-iyilestirme/README.md`.

## 6. Kayıttan gerçek zamanlı oynatma (yürüyüş veya sürüş kaydı)

Laptop yanınızda değilse ya da mobil veri yetmiyorsa bu yolu kullanın. Telefonla GPS'li video çekin, sonra laptopta videoyu çekildiği hızda oynatın.
- Sistem her kareyi videodaki zamanında işler. İşleme geç kalırsa canlı yayındaki gibi araya giren kareleri atlar.
- İşlenmiş görüntü canlı izlenir. Tespitler oynatma sırasında haritaya düşer; konumlar GPX izinden gelir.
- Bu canlı tespit değil, kaydın gerçek zamanlı hızda tekrarıdır. Oturum arayüzde **KAYIT TEKRARI** etiketiyle görünür. Sunarken de "kayıttan, gerçek zamanlı hızda oynatma" deyin.

### Çekim

1. **GPSLogger:** Ayarlar → Günlük ayrıntıları → **GPX olarak kaydet** açık olsun. Sıklık 1 saniye yeterli.
2. Açık havada **Günlüğü başlat**'a basın. Enlem ve Boylam dolana kadar bekleyin (30 saniye-2 dakika). Kapalı alanda konum gelmez.
3. Konum gelir gelmez telefonun kendi kamera uygulamasında videoyu başlatın: 1080p, 30 FPS, **yatay**.
   - Videoyu konumdan çok sonra başlatırsanız, yüklerken video başlangıç saatini girin. Saat girilmezse video ilk GPS konumu anında başlamış sayılır.
4. Telefonu göğüs hizasında yola doğru tutun: yol görüntünün alt yarısında kalsın. Yürürken telefonu sallamamaya çalışın.
5. Bitince önce videoyu, sonra GPSLogger günlüğünü durdurun.
6. GPX dosyasını GPSLogger'ın sağ alttaki paylaş simgesiyle kendinize gönderin. Samsung'da `Android/data` klasörüne dosya yöneticisiyle ulaşmak zordur. Videoyu da laptopa aktarın (kablo, Drive vb.).

### Laptopta oynatma

1. **Analizler** → yeni analiz → **Video**. Videoyu ve **GPS izi (.gpx)** dosyasını seçin.
2. Gerekirse **Video başlangıç zamanı** alanını doldurun (3. adımdaki not).
3. **Gerçek zamanlı oynat (kayıt tekrarı)** kutusunu işaretleyip başlatın.
4. Analiz sayfasında görüntü **Kayıttan Gerçek Zamanlı Oynatma** başlığıyla akar. **Durdur** o ana kadarki tespitleri saklayıp oturumu tamamlar.

### Bilmeniz gerekenler

- **Yol bandı:** `fusion_v2` çukur modelini görüntünün 0,45-0,90 yükseklik bandında çalıştırır. Yürüyüş görüntüsünde kaput yoktur; telefonu çok dik ya da çok yatık tutarsanız yol bu bandın dışına kayar.
- **Video kaydı:** Oynatma ayrıca işlenmiş video dosyası yazmaz; kaynak zaten sizin videonuzdur. Her tespitin kanıt görselleri yine kaydedilir.
- **Konum:** GPX'te 30 saniyeden uzun boşluk olan anlardaki tespitlere konum atanmaz.

## Sorun giderme

| Belirti | Çözüm |
|---|---|
| "Telefon kamerası akışına bağlanılamadı" | Laptop telefonun hotspot'una bağlı mı? IP Webcam'de sunucu açık mı? Adres `/video` ile bitiyor mu? |
| GPS kartı "Henüz konum gelmedi" | Backend `-Lan` ile mi başlatıldı? Güvenlik duvarı kuralı eklendi mi? URL'deki token `.env` ile aynı mı? |
| Uzaktan modda akışa bağlanılamıyor | Telefonda ve laptopta Tailscale açık mı? Adres `100.` ile mi başlıyor? Adresi VLC ile deneyin. |
| GPS kartı "Canlı GPS kapalı" | `.env` dosyasında `GPS_INGEST_TOKEN` boş; doldurup backend'i yeniden başlatın. |
| Görüntü akıyor ama geride kalıyor | IP Webcam çözünürlüğünü 1280x720'ye, kaliteyi %60'a düşürün. |
