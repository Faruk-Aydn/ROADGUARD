# RoadGuard — A6.4.2 VRAM Smoke Testi Raporu (RTX 3050 4 GB)

**Tarih:** `2026-12-02`
**Öncül Referans:** [a6-4-1-training-strategy.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-4/a6-4-1-training-strategy.md) (`commit d8e6b16`)
**Test Edilen Ağırlık:** [rdd2022-yolov8s.pt](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/models/weights/rdd2022-yolov8s.pt) (salt okunur kopyalar üzerinden; SHA256 değişmedi: `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55`)

> [!IMPORTANT]
> Bu aşamada **tam veri seti üzerinde eğitim başlatılmamıştır**. Tüm smoke testler yalnızca `%TEMP%` altında geçici 4 görsellik gerçek RDD2022 `pothole` kopyaları üzerinde çalıştırılmış ve test bitiminde geçici dizinler silinmiştir.

---

## 1. Donanım Özellikleri ve Başlangıç Bellek Durumu

| Bileşen / Ölçüt | Doğrulanmış Gerçek Ölçüm |
|---|---|
| **GPU** | `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`Compute Capability 8.6`) |
| **Toplam VRAM (`torch.cuda`)** | `4,095.6 MB` (`nvidia-smi`: `4,096.0 MB`) |
| **Test Öncesi Boş VRAM (`torch.cuda.mem_get_info`)** | **`3,290.2 MB`** (`nvidia-smi` free: `3,675.0 MB`, used: `291.0 MB`, GPU util: `%17`) |
| **Başlangıç GPU Sıcaklığı** | `63°C` (`nvidia-smi`) |
| **Sistem RAM** | Toplam `15.68 GB` · Test başlangıcında boş `6.08 GB` |
| **Yazılım Yığını** | `PyTorch 2.6.0+cu124` · `CUDA 12.4` · `Ultralytics 8.4.223` |
| **Veri Seti Erişimi** | `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo` erişilebilir (`dataset_exists=true`) |

---

## 2. S1 / S2 / S3 Gerçek VRAM Smoke Testi Sonuçları

Her yapılandırma iki tamamlayıcı modda test edilmiştir:
1. **Doğrudan PyTorch Eğitim Adımı (`direct_train_step`):** `model.train()`, gerçek `v8DetectionLoss`, `AdamW`, `torch.amp.GradScaler('cuda')`, `3` forward+loss+backward+optimizer step yinelemesi.
2. **Ultralytics `DetectionTrainer` 4-Görsel Mini-Batch (`ultralytics_trainer_4img`):** Geçici dizinde 4 gerçek `pothole` görseliyle `epochs=1, amp=True, optimizer=AdamW, cache=False, workers=0`, gerçek ağırlık kaydetme ve validation dahil uçtan uca trainer döngüsü (`EMA` + trainer nesneleri dahil).

### 2.1 Doğrudan PyTorch Eğitim Adımı Ölçümleri

*(Kullanılan VRAM sütunları aynı `torch.cuda.mem_get_info(0)` ölçümünden `4,095.6 - free_vram_mb` olarak hesaplanmıştır; `max_memory_allocated` ve `max_memory_reserved` ise PyTorch CUDA allocator sayaçlarıdır.)*

| Test | `imgsz` | `batch` | `AMP` | Başlangıç Kullanılan / Boş VRAM (`MB`) | `max_memory_allocated` (`MB`) | `max_memory_reserved` (`MB`) | Süre (`s`) | GPU Sıcaklığı (`°C`) | Test Sonrası Kullanılan / Boş VRAM (`MB`) | OOM / Durum |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---|
| **S1** | `512` | `1` | `True` | `805.4` / `3,290.2` | **`216.8`** | **`254.0`** | `2.829` | `63 -> 63` | `1,027.4` / `3,068.2` | `False` / **Başarılı** (`loss=13.437`) |
| **S2** | `512` | `2` | `True` | `875.4` / `3,220.2` | **`339.3`** | **`356.0`** | `0.406` | `63 -> 64` | `1,069.4` / `3,026.2` | `False` / **Başarılı** (`loss=13.947`) |
| **S3** | `640` | `1` | `True` | `875.4` / `3,220.2` | **`287.6`** | **`306.0`** | `0.354` | `64 -> 65` | `1,061.4` / `3,034.2` | `False` / **Başarılı** (`loss=13.396`) |

*(Not: İlk test olan S1 süresine CUDA context + model ilk yükleme maliyeti dahildir.)*

### 2.2 Ultralytics `DetectionTrainer` Uçtan Uca 4-Görsellik Mini-Batch Ölçümleri

| Test | `imgsz` | `batch` | `AMP` | Başlangıç Kullanılan / Boş VRAM (`MB`) | `max_memory_allocated` (`MB`) | `max_memory_reserved` (`MB`) | Süre (`s`) | GPU Sıcaklığı (`°C`) | Test Sonrası Kullanılan / Boş VRAM (`MB`) | OOM / Durum |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---|
| **S1** | `512` | `1` | `True` | `877.4` / `3,218.2` | **`377.3`** | **`410.0`** | `5.328` | `65 -> 65` | `1,113.4` / `2,982.2` | `False` / **Başarılı** |
| **S2** | `512` | `2` | `True` | `879.4` / `3,216.2` | **`430.9`** | **`466.0`** | `2.980` | `65 -> 66` | `1,121.4` / `2,974.2` | `False` / **Başarılı** |
| **S3** | `640` | `1` | `True` | `879.4` / `3,216.2` | **`394.6`** | **`438.0`** | `3.092` | `66 -> 66` | `1,113.4` / `2,982.2` | `False` / **Başarılı** |

* Her test sonrasında `gc.collect()` ve `torch.cuda.empty_cache()` ile PyTorch önbelleğinin serbest bırakıldığı doğrulandı (`~2,974–3,068 MB` aralığı boş kaldı; OOM ve kontrolsüz bellek artışı gözlenmedi).
* Sıcaklık testler boyunca `63°C -> 66°C` aralığında kararlı kaldı.

> [!NOTE]
> **PyTorch Allocator Ölçüm Sınırı ve Yorumlama Uyarısı:**
> * `torch.cuda.max_memory_allocated` ve `torch.cuda.max_memory_reserved` değerleri GPU'nun tüm `4 GB` (`4,095.6 MB`) belleğinin toplam kullanımını değil, **yalnızca bu Python/CUDA sürecindeki PyTorch caching allocator tüketimini** ölçer. Windows WDDM/masaüstü görüntüleme yükü, CUDA sürücü bağlamı (`cuBLAS`/`cuDNN`) ve sistem süreçleri bunun dışındaki VRAM'i kullanır (test başlangıcında `~805–879 MB` sistem/bağlam kullanımı mevcuttu).
> * Bu nedenle S2'deki **`466.0 MB` `max_memory_reserved` değeri tüm 4 GB GPU belleğinin toplam kullanımı olarak yorumlanmamalıdır**; cihaz seviyesinde toplam anlık tüketim `~879 MB` (başlangıç kullanılan) + allocator/süreç artışı olarak düşünülmelidir.
> * **Tam Eğitim Garantisi Vermez:** 4 görsellik mini-batch smoke testi yalnızca eğitim döngüsünün açıldığını ve bu mikro ölçekte OOM olmadığını doğrular; `21,662` görselli tam eğitimde aktif `mosaic`, yoğun çoklu nesne içeren batch'ler, `workers=2` DataLoader yükü ve `4,641` görsellik validation aşaması nedeniyle tam eğitim OOM-sizliği için **kesin garanti oluşturmaz**.

---

## 3. Gerçek Ölçümler vs Tam Eğitim İçin Tahmin ve Sınırlamalar

| Konu | Gerçek Ölçülen | Tam Eğitim Tahmini / Sınırlama |
|---|---|---|
| **Eğitim Adımı Peak Reserved VRAM (`S2: 512, b=2`)** | **`466.0 MB`** (Ultralytics 4 görsel, `workers=0`) | Tam `21,662` görselli koşuda **aktif `mosaic` + çoklu GT kutusu** ve `validation` adımı nedeniyle peak reserved VRAM'in **`~0.7–1.4 GB`** bandına çıkması beklenir (**Tahmin**); mevcut `3,290.2 MB` boş VRAM karşısında yine güvenli marj (`> 1.8 GB` pay) sunar. |
| **Çözünürlük `640`, `batch=1` (`S3`)** | **`438.0 MB`** peak reserved | Tam veri setinde dahi rahatça uygulanabilir görünmektedir (**Tahmin**); E3 optimizasyon adayı olarak doğrulanmıştır. |
| **Epoch Başına Süre (`21,662` train + `4,641` val)** | 4 görsellik mini-epoch `2.980–5.328 s` | Tam epoch süresi DataLoader G/Ç + `mosaic` + `4,641` validation dahil **`~8–18 dakika/epoch`** bandında tahmin edilmektedir (**henüz ölçülmemiştir**). |
| **Termal & RAM Sınırı** | GPU `66°C`, Boş RAM `6.08 GB` | Uzun laptop koşularında termal kısılma oluşabileceğinden `cache=false`, `workers=2` (sorunda `0`) ve her epoch checkpoint kaydı önerilir. |

---

## 4. Güvenli Eğitim Yapılandırması Kararı

S2 (`imgsz=512, batch=2, amp=True`) hem doğrudan eğitim adımında (`356.0 MB` reserved) hem de Ultralytics trainer döngüsünde (`466.0 MB` reserved) **OOM olmadan başarıyla geçtiği** için:
* **E1 Adayı:** `imgsz=512`, `batch=2`, `amp=true`, `cache=false`, `workers=2` (Windows'ta worker hatası çıkarsa `0`), `optimizer=AdamW`, `lr0=0.0005`, `lrf=0.05`, `cos_lr=true`, `weight_decay=0.0005`, `warmup_epochs=3.0`, `epochs=15`, `patience=5`, `mosaic=0.5`, `mixup=0.0`, `close_mosaic=5`, `freeze=0`, `seed=42`.
* **Güvenli OOM Yedeği:** Tam veri setinde aktif mosaic sırasında beklenmedik VRAM artışı olursa ilk geri çekilme **`batch=1`** (`S1`), ardından **`imgsz=416, batch=1`** olmalıdır.
* **E3 Adayı Doğrulaması:** S3 (`imgsz=640, batch=1, amp=True`) başarıyla geçtiğinden E3 aşamasında `imgsz=640` donanım açısından uygulanabilir aday olarak korunmuştur.

**Bütünlük Teyidi:** Smoke test sonrası [rdd2022-yolov8s.pt](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/models/weights/rdd2022-yolov8s.pt) SHA256 değeri değişmemiştir (`94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55`) ve hazırlanmış RDD2022 veri setine dokunulmamıştır.
