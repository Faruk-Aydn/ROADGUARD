# RoadGuard — E1 Baseline Fine-Tuning (`E1_baseline_finetune_r2`) Eğitim Raporu

**Tarih:** `2026-12-02`
**Karar:** **`E1 KISMEN BAŞARILI`**
**Deney Klasörü:** `C:\RoadGuardData\runs\finetune\E1_baseline_finetune_r2`
**Önceki Başarısız İlk Deneme (Korundu):** `C:\RoadGuardData\runs\finetune\E1_baseline_finetune` (Epoch 1 başlamadan önce Ultralytics `path: .` çözümleme hatasıyla durdu; silinmedi ve üzerine yazılmadı)
**Ham Yapılandırma & Metrikler:** [e1_r2_training_config.yaml](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-4/e1/e1_r2_training_config.yaml) · [e1_r2_metrics.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-4/e1/e1_r2_metrics.json) · [e1_r2_class_metrics.csv](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-4/e1/e1_r2_class_metrics.csv)

---

## 1. Eğitim Süreci ve Epoch Gelişimi (`results.csv`)

`E1_baseline_finetune_r2`, [a6-4-5-dataset-path-fix.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-4/a6-4-5-dataset-path-fix.md) kapsamında oluşturulan mutlak yollu `resolved_dataset.yaml` üzerinden (`21,662` train, `4,641` val, **`internal_test` tamamen dışlı**) `imgsz=512, batch=2, workers=2, cache=False, amp=True, optimizer=AdamW, lr0=0.0005` ayarlarıyla **15 / 15 epoch** hatasız ve OOM olmadan tamamlanmıştır.

| Epoch | Kümülatif Süre (`s`) | Epoch Süresi (`s`) | `train/box` | `train/cls` | `train/dfl` | `val/box` | `val/cls` | `val/dfl` | `val P@512` | `val R@512` | `val mAP@50 (512)` | `val mAP@50-95 (512)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 797.97 | 797.97 | 1.8202 | 2.3963 | 1.5537 | 1.6884 | 2.0099 | 1.4377 | 0.4930 | 0.3956 | 0.3597 | 0.1708 |
| 2 | 1,570.84 | 772.87 | 1.7053 | 2.1289 | 1.4630 | 1.6713 | 1.9654 | 1.4387 | 0.4821 | 0.3827 | 0.3548 | 0.1749 |
| 3 | 2,346.30 | 775.46 | 1.6908 | 2.0686 | 1.4549 | 1.6619 | 1.9264 | 1.4238 | 0.4614 | 0.3907 | 0.3653 | 0.1756 |
| 4 | 3,244.53 | 898.23 | 1.6714 | 2.0200 | 1.4364 | 1.6544 | 1.9099 | 1.4177 | 0.4757 | 0.4146 | 0.3970 | 0.1906 |
| 5 | 4,176.50 | 931.97 | 1.6668 | 1.9774 | 1.4310 | 1.6347 | 1.9247 | 1.4191 | 0.4416 | 0.4182 | 0.3832 | 0.1888 |
| 6 | 5,115.36 | 938.86 | 1.6497 | 1.9475 | 1.4207 | 1.6353 | 1.9279 | 1.4263 | 0.4755 | 0.4177 | 0.3831 | 0.1842 |
| 7 | 6,066.07 | 950.71 | 1.6338 | 1.9129 | 1.3996 | 1.6426 | 1.8629 | 1.4167 | 0.4774 | 0.4251 | 0.3867 | 0.1879 |
| 8 | 7,018.23 | 952.16 | 1.6238 | 1.8771 | 1.4022 | 1.6234 | 1.8272 | 1.3846 | 0.5076 | 0.4339 | 0.4188 | 0.2073 |
| 9 | 7,986.40 | 968.17 | 1.6111 | 1.8515 | 1.3779 | 1.6214 | 1.8239 | 1.3856 | 0.4943 | 0.4366 | 0.4186 | 0.2068 |
| 10 | 8,830.05 | 843.65 | 1.5994 | 1.8290 | 1.3789 | 1.6120 | 1.8592 | 1.3926 | 0.4948 | 0.4493 | 0.4133 | 0.2018 |
| 11 | 9,620.70 | 790.65 | 1.4897 | 1.6499 | 1.2932 | 1.6072 | 1.7941 | 1.3709 | 0.4785 | 0.4495 | 0.4146 | 0.2063 |
| 12 | 10,398.20 | 777.50 | 1.4755 | 1.6207 | 1.2897 | 1.6020 | 1.7495 | 1.3712 | 0.5093 | 0.4521 | 0.4292 | 0.2135 |
| 13 | 11,381.00 | 982.80 | 1.4777 | 1.6013 | 1.2922 | 1.5991 | 1.7667 | 1.3648 | 0.5116 | 0.4524 | 0.4349 | 0.2161 |
| 14 | 12,700.80 | 1,319.80 | 1.4528 | 1.5758 | 1.2731 | 1.5998 | 1.7520 | 1.3692 | 0.5104 | 0.4593 | 0.4361 | 0.2157 |
| **15** | **13,752.10** | **1,051.30** | **1.4546** | **1.5815** | **1.2757** | **1.5960** | **1.7578** | **1.3634** | **0.5277** | **0.4534** | **`0.4406`** | **`0.2187`** |

* **Gerçekleşen / En İyi Epoch:** `15 / 15` epoch tamamlandı; hem fitness hem `mAP@50` açısından en iyi epoch **`15`** (`mAP@50(512) = 0.4406`, `mAP@50-95(512) = 0.2187`, `val/box_loss = 1.5960`, `val/dfl_loss = 1.3634`).
* **Kümülatif vs Tekil Epoch Süresi Doğrulaması:** `results.csv` `time` sütunu eğitim başlangıcından itibaren **kümülatif geçen süreyi** kaydeder (örn. Epoch 4–6'daki `3,244.53 s`, `4,176.50 s`, `5,115.36 s` kümülatif değerlerdir; tekil epoch süreleri `time[t] - time[t-1]` farkıyla sırasıyla **`898.23 s`**, **`931.97 s`**, **`938.86 s`**'dir). Tüm 15 epoch'un toplamı **`13,752.10 s`** (`3 saat 49 dk 12 sn`, ortalama **`916.81 s/epoch`** = `15.28 dk/epoch`) olup `experiment_metadata.json` (`10:34:59.04Z -> 14:26:31.04Z` = `13,892.0 s`) ve `training.log` (`13:34:59 -> 17:26:31`) duvar saati aralığıyla (başlatma/kayıt süresi dahil) tutarlıdır.
* **`close_mosaic=5` Etkisi:** Epoch 11'de mozaik kapatıldıktan sonra `train/cls_loss` (`1.8290 -> 1.5815`) ve `val/cls_loss` (`1.8592 -> 1.7578`) belirgin düşüş göstermiş; iyileşme eğrisi Epoch 15'e kadar yükselmeye devam etmiştir.

---

## 2. Çıktı Artefaktları ve Bütünlük Doğrulaması

| Dosya | Durum | Boyut (`bayt`) | SHA256 |
|---|---|---:|---|
| `C:\RoadGuardData\runs\finetune\E1_baseline_finetune_r2\weights\best.pt` | Mevcut & Yüklenebilir (`YOLO`) | `22,497,379` | `9d7ae68224f756357fdcf25c8b2df186b3e30de4535f73d8868985b3a6ba0e1b` |
| `C:\RoadGuardData\runs\finetune\E1_baseline_finetune_r2\weights\last.pt` | Mevcut | `22,497,379` | `cf2da02766396c400c98017b54ab19d69d0e6c5f71c756116ed7c34f41463a5e` |
| `results.csv` | Mevcut (`15` epoch satırı) | `2,068` | — |
| `training.log` | Mevcut | `1,620` | — |
| `experiment_metadata.json` | Mevcut (`status: "completed"`, `error: null`) | `2,289` | — |
| `resolved_config.yaml` / `resolved_dataset.yaml` | Mevcut (`test`/`internal_test` yok) | `579` / `184` | — |
| **Baseline [rdd2022-yolov8s.pt](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/models/weights/rdd2022-yolov8s.pt)** | **Değiştirilmedi** | — | `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55` |
| **Orijinal `data.yaml`** | **Değiştirilmedi** | — | `dfb0cd57fe84a133565dc370fb27778ecfbedb7858a1e8ba5fbe3c7094dce8a6` |

* **Sınıf İsimleri Doğrulaması (`best.pt`):** `{0: 'longitudinal_crack', 1: 'transverse_crack', 2: 'alligator_crack', 3: 'pothole'}` — bire bir uyumlu.
* **Hata / OOM Durumu:** Eğitim boyunca `0` CUDA OOM, `0` DataLoader/multiprocessing hatası.
* **`internal_test` İzolasyonu:** Eğitim, validation ve bu değerlendirme boyunca `internal_test` split'i **kesinlikle kullanılmamıştır**.
