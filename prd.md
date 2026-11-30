# ROADGUARD
## Ürün Gereksinimleri, UI/UX Tasarım ve Yazılım Geliştirme Teknik Şartnamesi

**Doküman sürümü:** 2.1  
**Proje adı:** RoadGuard  
**Proje türü:** Gerçek zamanlı bilgisayarlı görü, yol hasarı tespiti, haritalama ve bakım önceliklendirme platformu  
**Hedef kullanıcı:** Belediyeler, yol bakım ekipleri, teknik personel ve sistem yöneticileri  
**Tasarım dili:** Kurumsal ve profesyonel  
**Tema:** Açık tema  
**Dokümanın amacı:** Antigravity kullanılarak projenin tasarım ve yazılım geliştirme süreçlerinin eksiksiz ve tutarlı biçimde uygulanmasını sağlamak.

---

# 1. PROJE TANIMI VE VİZYONU

## 1.1. Proje özeti

RoadGuard, karayollarındaki fiziksel hasarların kamera, video veya gerçek zamanlı görüntü akışı üzerinden otomatik olarak tespit edilmesini sağlayan bilgisayarlı görü tabanlı bir platformdur.

Sistem; yol üzerindeki çukur ve çatlak gibi hasarları yapay zekâ destekli görüntü işleme yöntemleriyle belirler. Tespit edilen hasarlar kayıt altına alınır, kanıt görüntüleri saklanır, mevcutsa GPS koordinatlarıyla harita üzerinde gösterilir ve bakım önceliği hesaplanır.

Platform yalnızca hasar tespiti yapan bir modelden ibaret değildir. Tespit edilen olayların yönetilmesini, incelenmesini, bakım durumlarının takip edilmesini ve raporlanmasını sağlayan bütünleşik bir yazılım sistemidir.

## 1.2. Projenin temel hedefleri

1. Yol hasarlarını görüntü işleme ile otomatik tespit etmek.
2. Kamera ve video kaynaklarından gerçek zamanlı analiz gerçekleştirmek.
3. Aynı hasarın art arda gelen karelerde tekrar tekrar kaydedilmesini engellemek.
4. Hasarların kanıt görüntülerini saklamak.
5. Tespit tarihi ve mevcutsa GPS koordinatını kaydetmek.
6. Hasarları harita üzerinde görselleştirmek.
7. Hasarların bakım önceliğini açıklanabilir bir puanlama yöntemiyle belirlemek.
8. Belediye personelinin tespitleri inceleyip bakım süreçlerini yönetmesini sağlamak.
9. İstatistiksel raporlar ve analizler oluşturmak.

## 1.3. Hedef kullanıcılar

- Sistem yöneticisi
- Belediye teknik personeli
- Yol bakım ve onarım personeli
- Denetim ve raporlama personeli

## 1.4. MVP kapsamı

İlk sürümde aşağıdaki özelliklerin çalışır durumda olması zorunludur:

- Çukur ve çatlak tespiti.
- Video dosyası üzerinden analiz.
- Bilgisayar kamerasından analiz.
- Gerçek model kullanılarak çıkarım.
- Gerçek zamanlı işlenmiş görüntünün tarayıcıda gösterilmesi.
- Tespitlerin veritabanına kaydedilmesi.
- Kanıt görsellerinin saklanması.
- Tekrarlanan tespitlerin filtrelenmesi.
- Hasar yönetimi ekranı.
- Harita entegrasyonu.
- Bakım öncelik puanlaması.
- Raporlama ve CSV dışa aktarma.

Gelişmiş görüntü segmentasyonu, gerçek fiziksel derinlik ölçümü, mobil uygulama ve çok kullanıcılı gelişmiş yetkilendirme sonraki sürümlere bırakılabilir.

---

# 2. TEKNOLOJİ MİMARİSİ

## 2.1. Önerilen teknoloji yığını

### Görüntü işleme
- Python 3.11+
- OpenCV
- PyTorch
- Ultralytics YOLO
- ByteTrack veya SORT
- NumPy

### Backend
- Python
- FastAPI
- Pydantic
- SQLAlchemy 2
- Alembic

### Veritabanı
- PostgreSQL 16

### Frontend
- React
- TypeScript
- Vite
- Tailwind CSS
- React Router
- Recharts
- Leaflet
- Lucide Icons

### Test ve dağıtım
- Pytest
- Docker
- Docker Compose

## 2.2. Genel sistem mimarisi

Sistemin veri akışı aşağıdaki sırayla çalışmalıdır:

1. Kamera veya video kaynağından görüntü alınır.
2. OpenCV ile görüntü karelere ayrılır.
3. Görüntü ön işleme adımlarından geçirilir.
4. YOLO modeli hasar tespiti gerçekleştirir.
5. Güven eşiği ve NMS uygulanır.
6. Takip algoritması aynı hasarı farklı karelerde takip eder.
7. Tekrarlanan tespitler filtrelenir.
8. Yeni olay için kayıt oluşturulur.
9. Kanıt görüntüsü kaydedilir.
10. Olay backend'e iletilir.
11. PostgreSQL veritabanına kaydedilir.
12. Frontend gerçek zamanlı görüntüyü ve tespit bilgilerini gösterir.
13. Harita ve rapor ekranları güncellenir.

## 2.3. Önemli mimari ilkeler

- Görüntü işleme işlemi backend tarafında yürütülmelidir.
- Frontend yalnızca gerçek model çıktısını göstermelidir.
- Her video karesi veritabanına kaydedilmemelidir.
- Yalnızca yeni ve anlamlı tespitler olay olarak saklanmalıdır.
- Görüntü işleme ve API işlemleri birbirini bloke etmemelidir.
- Uzun süren işlemler asenkron yürütülmelidir.
- Model ağırlıkları yapılandırılabilir bir dosya yolundan yüklenmelidir.
- Model bulunamadığında sahte tespit üretilmemelidir.
- API yolları `/api/v1` altında sürümlendirilmelidir.

---

# 3. VERİ SETİ VE MODEL GELİŞTİRME

## 3.1. Veri setleri

İlk araştırılacak kaynaklar:

- RDD2022: https://github.com/sekilab/RoadDamageDetector
- Pothole-440: https://github.com/Youngjincha/Pothole440
- DeepCrack: https://github.com/yhlleo/DeepCrack
- Crack500: Çatlak segmentasyonu için araştırılacak veri seti.

Veri setlerinin lisansları, etiket yapıları ve kullanım koşulları incelenmeden doğrudan projeye dahil edilmemelidir.

## 3.2. Sınıflandırma

MVP için hedef sınıflar:

- Pothole: Yol çukuru
- Crack: Yol çatlağı

Kullanılan veri setinin gerçek etiketleri incelenmeli ve model sınıf eşlemesi yapılandırılabilir olmalıdır.

Veri setinde bulunmayan bir sınıf varmış gibi davranılmamalıdır.

## 3.3. Model eğitimi

Model geliştirme aşamaları:

1. Veri setini indirme ve inceleme.
2. Etiketleri kontrol etme.
3. Eğitim, doğrulama ve test verilerini ayırma.
4. Görüntü boyutlarını ve etiket formatlarını standartlaştırma.
5. Veri artırma uygulama.
6. YOLO modelini eğitme veya uygun önceden eğitilmiş ağırlıkları ince ayarlama.
7. Model performansını değerlendirme.
8. Ağırlıkları kaydetme.
9. Gerçek zamanlı video üzerinde test etme.

## 3.4. Model değerlendirme metrikleri

- Precision
- Recall
- F1-score
- mAP@50
- mAP@50-95
- Inference latency
- FPS

Ölçülmeyen performans değerleri rapora yazılmamalıdır.

Hedef donanımda 15 FPS veya üzeri performans hedeflenebilir; ancak gerçek sonuç donanım, model boyutu, görüntü çözünürlüğü ve optimizasyona bağlı olarak ölçülmelidir.

## 3.5. Derinlik ve alan ölçümü

Tek bir RGB görüntüsünden santimetre cinsinden gerçek çukur derinliği güvenilir şekilde hesaplanamaz.

Bu nedenle MVP'de gerçek fiziksel derinlik iddiasında bulunulmamalıdır.

İleride derinlik haritası, stereo kamera veya kalibre edilmiş sensörlerle gerçek ölçüm geliştirilebilir.

Benzer şekilde bounding box, hasarın gerçek piksel alanını tam olarak göstermez. Gerçek hasar alanı için segmentasyon modeli gerekir.

---

# 4. GERÇEK ZAMANLI GÖRÜNTÜ İŞLEME

## 4.1. Çalışma modları

Sistem üç farklı kaynak moduna sahip olmalıdır:

### Kamera modu
Bilgisayara bağlı kamera üzerinden görüntü alınır.

### Video modu
Kullanıcı MP4 veya desteklenen bir video dosyası yükler.

### Demo modu
Önceden hazırlanmış örnek video kullanılır. Demo modu arayüzde açıkça belirtilmelidir.

## 4.2. Görüntü akışı

- Video kaynağından kare alınır.
- Model kare üzerinde tespit gerçekleştirir.
- Tespit kutuları görüntü üzerine çizilir.
- Sınıf ve güven skoru eklenir.
- İşlenmiş görüntü frontend'e aktarılır.

MJPEG veya WebSocket kullanılabilir.

Frontend yalnızca olay bilgisi değil, gerçek işlenmiş video görüntüsünü de göstermelidir.

## 4.3. Tekrarlanan tespitlerin engellenmesi

Aynı hasar ardışık karelerde tekrar algılanabilir.

Bunu engellemek için:

- ByteTrack, SORT veya IoU tabanlı takip kullanılmalıdır.
- Aynı takip kimliği belirli bir süre boyunca tek olay olarak ele alınmalıdır.
- Olayın benzersiz `event_key` değeri oluşturulmalıdır.
- Veritabanında benzersiz olay anahtarıyla idempotency sağlanmalıdır.
- Takip sonlandırıldığında veya olay yeniden tanımlandığında kontrollü biçimde yeni kayıt oluşturulmalıdır.

## 4.4. Kanıt görüntüleri

Her kare saklanmamalıdır.

Yeni olay tespit edildiğinde:

- Orijinal görüntü.
- Bounding box işlenmiş görüntü.
- Olay zamanı.
- Hasar sınıfı.
- Güven skoru.

saklanmalıdır.

Görseller dosya sisteminde veya uygun nesne depolama alanında tutulmalı; veritabanında dosya yolu ve metadata saklanmalıdır.

---

# 5. HASAR ÖNCELİKLENDİRME SİSTEMİ

## 5.1. Amaç

Tespit edilen hasarların bakım ekipleri için önem sırasına göre listelenmesini sağlamak.

Bu sistem mühendislik onayı yerine geçen bir güvenlik sertifikası değildir. Açıklanabilir karar destek mekanizmasıdır.

## 5.2. Önerilen puanlama

Aşağıdaki değişkenler kullanılabilir:

- Hasar türü.
- Model güven skoru.
- Hasarın tahmini büyüklüğü.
- Konum bilgisi.
- Aynı bölgede tekrar tespit edilme sıklığı.
- Manuel personel değerlendirmesi.

Örnek ağırlıklar:

- Hasar şiddeti: %35
- Hasar büyüklüğü: %25
- Tekrarlanma sıklığı: %20
- Konum ve kullanım önemi: %20

Puanlama yöntemi yapılandırılabilir olmalıdır.

Örnek sınıflandırma:

- 80–100: Kritik
- 60–79: Yüksek
- 40–59: Orta
- 0–39: Düşük

GPS bulunmayan kayıtlarda konum önemine ilişkin puan otomatik olarak uydurulmamalıdır.

---

# 6. VERİTABANI TASARIMI

## 6.1. Ana tablolar

### users
- id
- name
- email
- password_hash
- role
- created_at

### detections
- id
- event_key
- damage_type
- confidence
- priority_score
- priority_level
- bbox_x
- bbox_y
- bbox_width
- bbox_height
- latitude
- longitude
- detected_at
- source_type
- source_name
- model_version
- status
- created_at

### evidence
- id
- detection_id
- original_image_path
- annotated_image_path
- created_at

### maintenance_records
- id
- detection_id
- status
- description
- assigned_user_id
- updated_at

### detection_status_history
- id
- detection_id
- old_status
- new_status
- changed_by
- description
- changed_at

### model_versions
- id
- name
- version
- weights_path
- metrics
- created_at

## 6.2. Durumlar

- `PENDING`: İncelenecek
- `PLANNED`: Bakım Planlandı
- `COMPLETED`: Tamamlandı
- `INVALID`: Geçersiz Tespit

Durum değişiklikleri geçmiş kaydı oluşturmadan yapılmamalıdır.

## 6.3. Tarih standardı

Tarih ve saatler veritabanında UTC olarak saklanmalı, arayüzde Türkiye yerel saatine uygun gösterilmelidir.

---

# 7. BACKEND API TASARIMI

Önerilen endpoint yapısı:

### Dashboard
- GET `/api/v1/dashboard/summary`
- GET `/api/v1/dashboard/trends`
- GET `/api/v1/dashboard/distribution`

### Detections
- GET `/api/v1/detections`
- GET `/api/v1/detections/{id}`
- PATCH `/api/v1/detections/{id}/status`
- GET `/api/v1/detections/{id}/history`
- GET `/api/v1/detections/export`

### Live analysis
- POST `/api/v1/live/start`
- POST `/api/v1/live/pause`
- POST `/api/v1/live/stop`
- GET `/api/v1/live/status`
- WebSocket `/api/v1/live/stream`

### Map
- GET `/api/v1/map/incidents`

### Reports
- GET `/api/v1/reports/summary`
- GET `/api/v1/reports/trends`
- GET `/api/v1/reports/export`

### System
- GET `/api/v1/system/health`
- GET `/api/v1/system/model`
- GET `/api/v1/system/metrics`

Tüm endpoint'ler uygun HTTP durum kodları, doğrulama ve tutarlı hata yanıtları kullanmalıdır.

---

# 8. UI/UX TASARIM SİSTEMİ

## 8.1. Tasarım vizyonu

RoadGuard arayüzü kurumsal, profesyonel, sade ve teknik açıdan güven veren bir yapıda olmalıdır.

Tasarım:

- Gereksiz animasyonlardan uzak.
- Bilgi yoğunluğunu kontrollü sunan.
- Kolay gezinilebilir.
- Harita ve canlı görüntü alanlarını ön plana çıkaran.
- Masaüstü öncelikli ama mobil uyumlu.

Başka bir ürünün arayüzü birebir kopyalanmamalıdır.

## 8.2. Renk paleti

### Ana renkler

| Token | Hex | Kullanım |
|---|---|---|
| Primary Navy | #14243A | Sidebar |
| Navy Hover | #1D3554 | Menü etkileşimi |
| Primary Blue | #2563EB | Ana butonlar |
| Blue Light | #EFF6FF | Seçili alan |
| Teal | #0D9488 | İkincil vurgu |
| Background | #F4F6FA | Sayfa zemini |
| Surface | #FFFFFF | Kartlar |
| Text Primary | #172033 | Ana metin |
| Text Secondary | #64748B | İkincil metin |
| Border | #E2E8F0 | Kenarlıklar |

### Durum renkleri

| Durum | Hex |
|---|---|
| Kritik | #DC2626 |
| Yüksek | #EA580C |
| Orta | #D97706 |
| Düşük | #16A34A |
| İncelenecek | #2563EB |
| Bakım Planlandı | #7C3AED |
| Tamamlandı | #16A34A |
| Geçersiz | #64748B |

Renkler merkezi token olarak tanımlanmalı, bileşenlerde rastgele renk kodları kullanılmamalıdır.

## 8.3. Tipografi

Font: Inter.

| Kullanım | Boyut | Kalınlık |
|---|---:|---|
| Sayfa başlığı | 24px | 700 |
| Bölüm başlığı | 18px | 600 |
| Kart başlığı | 14px | 600 |
| Normal metin | 14px | 400 |
| Yardımcı metin | 12px | 400 |
| KPI değeri | 28px | 700 |
| Tablo metni | 13px | 400 |

Türkçe karakterler eksiksiz desteklenmelidir.

## 8.4. Yerleşim ölçüleri

- Sidebar: 250px.
- Daraltılmış sidebar: 76px.
- Header: 64px.
- Ana içerik yatay boşluğu: 28px.
- Kart radius: 12px.
- Kart padding: 20px.
- Bileşenler arası boşluk: 16–24px.

## 8.5. Sol navigasyon

Menü koyu lacivert olmalıdır.

Menü sıralaması:

1. Genel Bakış
2. Canlı Analiz
3. Hasar Tespitleri
4. Hasar Haritası
5. Raporlama
6. Model ve Sistem
7. Ayarlar

Menü aktif sayfayı belirgin biçimde göstermelidir.

Alt bölümde kullanıcı profili, sürüm bilgisi ve oturum kapatma bulunmalıdır.

## 8.6. Üst navigasyon

- Sayfa başlığı.
- Breadcrumb.
- Bildirim alanı.
- Sistem bağlantı göstergesi.
- Kullanıcı profili.

Üst navigasyon bütün sayfalarda aynı olmalıdır.

---

# 9. TÜM EKRANLARIN TASARIM VE İŞLEV GEREKSİNİMLERİ

## 9.1. Genel Bakış — Dashboard

Amaç: Sistemin genel durumunu tek bakışta sunmak.

Üst alan:
- Sayfa başlığı.
- Açıklama.
- Tarih aralığı seçici.
- Yenile butonu.

KPI kartları:
1. Toplam tespit.
2. Kritik öncelikli hasar.
3. Bakım planlandı.
4. Tamamlanan bakım.

Grafikler:
- Günlük/haftalık tespit trendi.
- Hasar türü dağılımı.

Alt alan:
- Son tespitler tablosu.
- Kritik olaylar.
- Model ve backend çalışma durumu.

Tüm KPI değerleri gerçek API verilerinden gelmelidir. Örnek veriler varsa DEMO olarak belirtilmelidir.

## 9.2. Canlı Analiz

Bu ekran projenin temel gösterim ekranıdır.

Üst alan:
- Sayfa başlığı.
- Sistem durumu.
- Model adı ve sürümü.

Kaynak seçimi:
- Kamera.
- Video yükleme.
- Demo video.

Ana görüntü:
- Büyük işlenmiş görüntü.
- Bounding box.
- Sınıf etiketi.
- Güven skoru.
- FPS.
- Inference latency.

Sağ panel:
- Anlık toplam tespit.
- Çukur sayısı.
- Çatlak sayısı.
- Son tespitler.

Kontroller:
- Başlat.
- Duraklat.
- Durdur.
- Kaynak seç.
- Video yükle.
- Güven eşiği ayarla.

Video görüntüsü backend'deki gerçek görüntü işleme hattından gelmelidir. MJPEG veya WebSocket kullanılabilir.

Sahte FPS veya sahte tespit üretilmemelidir.

## 9.3. Hasar Tespitleri

Filtreler:
- Hasar türü.
- Öncelik.
- Durum.
- Tarih aralığı.
- Güven skoru.
- Konum.

Tablo sütunları:
- Kanıt görseli.
- Hasar türü.
- Güven skoru.
- Öncelik.
- Tarih.
- Konum.
- Durum.
- İşlem.

Fonksiyonlar:
- Arama.
- Filtreleme.
- Sıralama.
- Sayfalama.
- CSV dışa aktarma.
- Detay sayfasına geçiş.

## 9.4. Hasar Detayı

Sol alan:
- Orijinal kanıt görüntüsü.
- İşaretlenmiş görüntü.
- Varsa video zaman bilgisi.

Sağ alan:
- Tespit ID.
- Hasar sınıfı.
- Güven skoru.
- Öncelik puanı.
- Tarih.
- GPS koordinatı.
- Kaynak bilgisi.
- Model sürümü.

İşlemler:
- İncelendi.
- Bakım Planlandı.
- Tamamlandı.
- Geçersiz Tespit.
- Açıklama ekle.

Her durum değişikliği geçmişe kaydedilmelidir.

## 9.5. Hasar Haritası

Teknoloji: Leaflet + OpenStreetMap.

Yerleşim:
- Yaklaşık %70 harita.
- Yaklaşık %30 filtre ve detay paneli.

İşaretçiler:
- Kritik: Kırmızı.
- Yüksek: Turuncu.
- Orta: Amber.
- Düşük: Yeşil.

Filtreler:
- Tarih.
- Hasar türü.
- Öncelik.
- Durum.

İşaretçiye tıklanınca fotoğraf, hasar türü, tarih, öncelik ve detay bağlantısı gösterilmelidir.

GPS bulunmayan kayıtların koordinatı uydurulmamalıdır. Bunlar ayrı bir listede gösterilmelidir.

## 9.6. Raporlama

KPI:
- Toplam tespit.
- Hasar türü dağılımı.
- Öncelik dağılımı.
- Bakım tamamlanma oranı.

Grafikler:
- Zamana göre tespit.
- Hasar türü.
- Öncelik.
- Durum.
- Konum verisi yeterliyse bölgesel dağılım.

Fonksiyonlar:
- Tarih aralığı seçimi.
- Filtreleme.
- CSV dışa aktarma.

PDF rapor oluşturma sonraki sürüme bırakılabilir.

## 9.7. Model ve Sistem

Gösterilecek bilgiler:
- Model adı.
- Model sürümü.
- Model yüklenme durumu.
- Ağırlık dosyası.
- Sınıf listesi.
- Güven eşiği.
- FPS.
- Ortalama inference süresi.
- Kamera bağlantısı.
- Backend durumu.
- Veritabanı bağlantısı.
- Son hata kayıtları.

Model yüklenmemişse gerçek tespit varmış gibi gösterim yapılmamalıdır.

## 9.8. Ayarlar

- Kullanıcı profili.
- Sistem bilgileri.
- Model güven eşiği.
- Kanıt saklama ayarları.
- Varsayılan kaynak.
- Bildirim tercihleri.
- Oturum kapatma.

Backend tarafından desteklenmeyen ayarlar aktif kontrol gibi sunulmamalıdır.

---

# 10. ORTAK FRONTEND BİLEŞENLERİ

Aşağıdaki bileşenler tekrar kullanılabilir biçimde oluşturulmalıdır:

- AppLayout
- Sidebar
- Header
- StatCard
- DataTable
- StatusBadge
- PriorityBadge
- ConfidenceIndicator
- FilterBar
- DateRangePicker
- SearchInput
- EvidenceViewer
- LiveVideoPlayer
- MapIncidentMarker
- LoadingState
- EmptyState
- ErrorState
- ConfirmDialog
- Pagination
- ToastNotification

Bileşenlerin görsel dili ve davranışı bütün sayfalarda tutarlı olmalıdır.

## 10.1. Buton standartları

- Primary: Mavi dolgu.
- Secondary: Beyaz zemin, gri çerçeve.
- Danger: Kırmızı dolgu.
- Ghost: Şeffaf zemin.
- Disabled: Gri tonlar.

Her butonun gerçek bir işlevi olmalıdır.

## 10.2. Ekran durumları

Her veri odaklı sayfada:
- Loading.
- Empty.
- Error.
- Success.

durumları tasarlanmalıdır.

---

# 11. GPS VE KONUM YÖNETİMİ

Kamera kendi başına GPS sağlamaz.

GPS bilgisi:
- Harici GPS cihazı.
- Telefon GPS'i.
- Araç takip cihazı.
- Konum bilgisi içeren video metadata'sı.

gibi kaynaklardan gelebilir.

GPS bilgisi yoksa konum alanı boş bırakılmalıdır.

Aracın konumu ile hasarın gerçek konumu arasında kamera açısı, mesafe ve zaman farkı olabileceği dikkate alınmalıdır.

Konum bilgisi kesin değilse arayüzde kesin koordinat gibi sunulmamalıdır.

---

# 12. GÜVENLİK VE GİZLİLİK

- Şifreler hash olarak saklanmalıdır.
- API erişimleri doğrulanmalıdır.
- Kullanıcı rolleri kontrol edilmelidir.
- Dosya yüklemelerinde tür ve boyut sınırları uygulanmalıdır.
- Video yüklemelerinde güvenlik kontrolleri yapılmalıdır.
- API hatalarında hassas sistem bilgileri açığa çıkarılmamalıdır.
- Kanıt görsellerinin erişimi kontrol edilmelidir.
- Gereksiz görüntü saklanmamalıdır.
- Loglarda parola veya hassas kimlik bilgileri tutulmamalıdır.

---

# 13. PERFORMANS VE KALİTE GEREKSİNİMLERİ

- Frontend responsive olmalıdır.
- API sayfalama desteklemelidir.
- Görseller gerektiğinde küçültülerek sunulmalıdır.
- Büyük videolar belleğe tamamen yüklenmemelidir.
- Görüntü işleme ve API işlemleri ayrıştırılmalıdır.
- Veritabanı sorguları indekslenmelidir.
- Canlı akış bağlantı kesilmelerini yönetebilmelidir.
- Hatalar loglanmalıdır.
- Ölçülen FPS ve gecikme değerleri gerçek olmalıdır.

---

# 14. TEST STRATEJİSİ

## 14.1. Görüntü işleme testleri

- Model yükleniyor mu?
- Doğru sınıfları tespit ediyor mu?
- Güven skorları doğru aktarılıyor mu?
- Bounding box koordinatları doğru mu?
- Aynı hasar tekrar tekrar kaydediliyor mu?
- Video sonlandığında işlem düzgün kapanıyor mu?

## 14.2. Backend testleri

- API yanıtları.
- Veri doğrulama.
- Kayıt oluşturma.
- Durum güncelleme.
- Olay benzersizliği.
- Dosya saklama.
- Yetkilendirme.

## 14.3. Frontend testleri

- Navigasyon.
- Filtreler.
- Tablolar.
- Sayfalama.
- Detay sayfası.
- Harita işaretçileri.
- Canlı akış.
- Hata durumları.
- Responsive tasarım.

## 14.4. Uçtan uca test

Bir video yüklendiğinde:

1. Video backend'e ulaşmalı.
2. Görüntüler işlenmeli.
3. Hasar tespit edilmeli.
4. İşlenmiş görüntü frontend'de gösterilmeli.
5. Yeni olay veritabanına kaydedilmeli.
6. Kanıt görüntüsü saklanmalı.
7. Tespit listesinde görünmeli.
8. GPS varsa haritada görünmeli.
9. Dashboard verileri güncellenmeli.
10. Bakım durumu değiştirilebilmeli.

---

# 15. ÖNERİLEN PROJE KLASÖR YAPISI

```text
roadguard/
├── backend/
│   ├── app/
│   │   ├── api/v1/
│   │   ├── core/
│   │   ├── db/
│   │   ├── models/
│   │   ├── schemas/
│   │   └── services/
│   ├── migrations/
│   └── tests/
├── vision/
│   ├── sources/
│   ├── detectors/
│   ├── tracking/
│   ├── pipeline/
│   ├── storage/
│   └── tests/
├── frontend/
│   └── src/
│       ├── app/
│       ├── components/
│       ├── features/
│       ├── dashboard/
│       ├── live-analysis/
│       ├── detections/
│       ├── map/
│       ├── reports/
│       ├── settings/
│       ├── hooks/
│       ├── lib/
│       ├── services/
│       └── types/
├── data/
│   └── samples/
├── models/
│   └── weights/
├── storage/
│   └── evidence/
├── docs/
├── scripts/
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

Mevcut repository farklı bir yapıya sahipse çalışan mimari korunmalı ve gereksiz yeniden yazımdan kaçınılmalıdır.

---

# 16. ALTI HAFTALIK GELİŞTİRME PLANI

## 1. Hafta — Proje altyapısı ve veri seti
- Repository incelemesi.
- Geliştirme ortamı.
- Veri setlerinin incelenmesi.
- Etiket kontrolü.
- Veritabanı ve Docker kurulumu.

## 2. Hafta — Model geliştirme
- Veri ön işleme.
- Model seçimi.
- Eğitim veya fine-tuning.
- Performans ölçümü.
- Test görüntüleri.

## 3. Hafta — Gerçek zamanlı görüntü işleme
- Kamera entegrasyonu.
- Video entegrasyonu.
- Bounding box.
- Takip algoritması.
- Tekrarlı tespit engelleme.
- Kanıt görüntüsü.

## 4. Hafta — Backend ve veritabanı
- FastAPI.
- SQLAlchemy.
- API endpoint'leri.
- Olay kaydı.
- Durum yönetimi.
- Canlı veri aktarımı.

## 5. Hafta — Frontend
- Tasarım sistemi.
- Dashboard.
- Canlı analiz.
- Tespit yönetimi.
- Harita.
- Raporlama.

## 6. Hafta — Entegrasyon ve test
- Uçtan uca test.
- Hata düzeltmeleri.
- Performans optimizasyonu.
- Dokümantasyon.
- Sunum demosu.

Bu plan tahmini geliştirme takvimidir. Mevcut donanım, veri seti ve model performansına göre revize edilebilir.

---

# 17. ANTIGRAVITY İÇİN ZORUNLU GELİŞTİRME TALİMATLARI

## 17.1. İlk yapılacak işlem

Kod yazmaya başlamadan önce mevcut repository'yi incele.

Şunları raporla:
- Mevcut klasör yapısı.
- Kullanılan teknolojiler.
- Çalışan modüller.
- Eksik modüller.
- Mevcut hatalar.
- Geliştirme için önerilen sıra.

Mevcut çalışan kodu izinsiz silme veya gereksiz yere yeniden yazma.

## 17.2. Geliştirme yöntemi

Projeyi tek seferde ve kontrolsüz biçimde üretme.

Aşamalar:

1. Repository analizi.
2. Altyapı ve yapılandırma.
3. Tasarım sistemi.
4. Uygulama iskeleti ve navigasyon.
5. Dashboard.
6. Görüntü işleme altyapısı.
7. Backend API ve veritabanı.
8. Canlı analiz.
9. Hasar yönetimi.
10. Harita.
11. Raporlama.
12. Test ve dokümantasyon.

Her aşamanın sonunda test yap ve çalışan çıktıyı doğrula.

## 17.3. Görsel kalite kuralları

- Açık tema zorunludur.
- Kurumsal tasarım zorunludur.
- Koyu lacivert sidebar kullanılmalıdır.
- Ana çalışma alanı açık gri olmalıdır.
- Kartlar beyaz olmalıdır.
- Inter kullanılmalıdır.
- Lucide ikonları kullanılmalıdır.
- Gereksiz gradient kullanılmamalıdır.
- Glassmorphism kullanılmamalıdır.
- Emoji ikon olarak kullanılmamalıdır.
- Bütün ekranlar aynı tasarım sistemine uymalıdır.

## 17.4. Gerçek işlevsellik kuralları

- Statik görsellerle canlı analiz taklit edilmemelidir.
- Sahte model tespiti gerçek tespit gibi gösterilmemelidir.
- Sahte FPS gösterilmemelidir.
- Sahte GPS oluşturulmamalıdır.
- Harita kayıtları gerçek koordinatlara dayanmalıdır.
- Bütün butonlar işlevsel olmalıdır.
- Filtreler gerçekten veriyi filtrelemelidir.
- Grafikler gerçek API verileriyle beslenmelidir.
- Backend bağlantısı olmadan tamamlanmış ürün iddiasında bulunulmamalıdır.

Demo modu kullanılabilir; fakat demo modu olduğu her zaman açıkça belirtilmelidir.

## 17.5. Kod kalitesi

- TypeScript tip güvenliği kullanılmalıdır.
- API çağrıları merkezi servis katmanından yapılmalıdır.
- Bileşenler tekrar kullanılabilir olmalıdır.
- Kod modüler olmalıdır.
- Hatalar kontrollü yönetilmelidir.
- .env.example oluşturulmalıdır.
- Gizli bilgiler repository'ye eklenmemelidir.
- README hazırlanmalıdır.
- Testler yazılmalıdır.

---

# 18. NİHAİ TESLİM KRİTERLERİ

Proje ancak aşağıdaki maddeler doğrulandığında tamamlanmış sayılmalıdır.

### Görüntü işleme
- [ ] Gerçek YOLO modeli çalışıyor.
- [ ] Çukur tespiti çalışıyor.
- [ ] Çatlak tespiti çalışıyor.
- [ ] Kamera modu çalışıyor.
- [ ] Video modu çalışıyor.
- [ ] İşlenmiş görüntü frontend'de görünüyor.
- [ ] Bounding box doğru çiziliyor.
- [ ] Güven skoru gösteriliyor.
- [ ] FPS ve gecikme ölçülüyor.
- [ ] Tekrarlanan tespitler kontrol ediliyor.

### Backend
- [ ] API çalışıyor.
- [ ] PostgreSQL bağlantısı çalışıyor.
- [ ] Olaylar kaydediliyor.
- [ ] Kanıt görselleri saklanıyor.
- [ ] Durum geçmişi tutuluyor.
- [ ] Hata yönetimi mevcut.

### Frontend
- [ ] Dashboard çalışıyor.
- [ ] Canlı analiz çalışıyor.
- [ ] Hasar listesi çalışıyor.
- [ ] Hasar detay ekranı çalışıyor.
- [ ] Harita çalışıyor.
- [ ] Raporlama çalışıyor.
- [ ] Model ve sistem ekranı çalışıyor.
- [ ] Ayarlar ekranı çalışıyor.
- [ ] Responsive tasarım mevcut.
- [ ] Bütün butonlar işlevsel.

### Genel
- [ ] README tamamlandı.
- [ ] Kurulum talimatları mevcut.
- [ ] .env.example mevcut.
- [ ] Testler çalışıyor.
- [ ] Demo ve gerçek çalışma modları ayrılmış.
- [ ] Ölçülmemiş performans iddiaları yok.
- [ ] Bilinen sınırlamalar belgelenmiş.

---

# 19. SON TALİMAT

RoadGuard'ı yalnızca güzel görünen bir yönetim paneli olarak geliştirme.

Bu proje; gerçek zamanlı görüntü işleme, yapay zekâ destekli hasar tespiti, olay yönetimi, coğrafi görselleştirme ve bakım önceliklendirmesini birleştiren çalışan bir yazılım sistemi olmalıdır.

Öncelik sırası:

1. Gerçek ve çalışan görüntü işleme.
2. Güvenilir olay kaydı ve tekrarlı tespit kontrolü.
3. Backend ve veritabanı entegrasyonu.
4. Profesyonel frontend tasarımı.
5. Harita ve raporlama.
6. Test, optimizasyon ve dokümantasyon.

Görsel tasarım ile teknik işlevsellik birbirinden bağımsız düşünülmemelidir.

Önce mevcut repository'yi analiz et ve bulgularını raporla. Ardından yukarıdaki şartnameyi esas alarak aşamalı geliştirmeye başla. Her aşamada çalışan kod, test sonucu ve tamamlanma durumu sun.

**Nihai hedef:** Gerçek bir yol hasarını kamera veya video üzerinden algılayan, bu hasarı kayıt altına alan, haritada gösteren ve bakım önceliği oluşturulmasına yardımcı olan profesyonel bir RoadGuard platformu geliştirmek.
