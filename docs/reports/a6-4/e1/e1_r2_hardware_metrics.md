# RoadGuard — E1 r2 Donanım ve VRAM Telemetri Raporu (`RTX 3050 4 GB`)

**Deney:** `E1_baseline_finetune_r2` (`15 / 15` epoch tamamlandı)
**GPU:** `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`4,096 MiB` toplam VRAM)
**Eğitim Ayarı:** `imgsz=512`, `batch=2`, `workers=2`, `cache=False`, `amp=True`

---

## 1. `nvidia-smi` Sürekli Donanım Telemetrisi (`932` Örnek, 15s Aralık)

| Metrik | Minimum | Ortalama | Maksimum | Not |
|---|---:|---:|---:|---|
| **GPU Sıcaklığı (`°C`)** | `63°C` | `86.3°C` | **`88°C`** | Laptop GPU sürekli yük altında güvenli çalışma sınırında |
| **GPU Kullanımı (`%`)** | — | `%62.8` | `%100` | DataLoader + CPU G/Ç adımlarıyla ortalama `%62.8` |
| **Sistem Geneli Kullanılan VRAM (`MiB`)** | `210 MiB` | `1,135.4 MiB` | **`2,215 MiB`** | Windows masaüstü yükü + Ultralytics trainer dahil toplam cihaz kullanımı |
| **Kalan Boş VRAM (`MiB`)** | **`1,751 MiB`** | — | `3,756 MiB` | Eğitim boyunca en az **`1,751 MiB`** boş bellek payı korundu (`0` OOM) |
| **Ultralytics Konsol `GPU_mem` Sütunu** | `0.516G` (Epoch 1 örneği) | — | `0.734G` (Epoch 12 & 15 örnekleri) | PyTorch CUDA allocator ölçümü (konsol örnekleri; cihaz toplamı `2,215 MiB`'dan farklıdır) |

---

## 2. Zamanlama ve Çıkarım Hızı

* **Toplam Eğitim Süresi:** **`13,752.10 s`** (`3 saat 49 dk 12 sn`)
* **Ortalama Epoch Süresi:** **`916.81 s`** (`15.28 dk/epoch`)
* **Epoch Süre Aralığı:** En hızlı **`772.87 s`** (`12.88 dk`, Epoch 2), en yavaş **`1,319.80 s`** (`22.00 dk`, Epoch 14)
* **Doğrulama Çıkarım Hızı (`val` @ `imgsz=640, batch=8`):**
  * `conf=0.001`: `1.377 ms` preprocess · `15.190 ms` inference · `1.885 ms` postprocess
  * `conf=0.35`: `1.195 ms` preprocess · `14.835 ms` inference · `0.889 ms` postprocess

## 3. Güvenilirlik Gözlemleri

1. **OOM ve Windows DataLoader:** `batch=2, workers=2, cache=False, amp=True` yapılandırması `21,662` eğitim + `4,641` validation görseli boyunca **sıfır OOM** ve **sıfır `spawn` worker hatası** ile tamamlanmıştır.
2. **E2/E3 Donanım Çıkarımı:** En tepe cihaz VRAM kullanımı `2,215 MiB` (`1,751 MiB` boş pay) olduğundan donanım `imgsz=512, batch=2` ile rahattır; olası bir `imgsz=640` denemesinde (`E3`) daha küçük marj nedeniyle `batch=1` (veya önceden masaüstü GPU uygulamalarını kapatarak `batch=2` denemesi) önerilir.
