# RoadGuard — A6.4.3 E1 Kontrollü Fine-Tuning Öncesi Son Güvenlik Denetimi

**Tarih:** `2026-12-02`
**Genel Sonuç:** **DURUM A — E1 BAŞLATMAYA HAZIR**
**Denetlenen Aşama:** `E1_baseline_finetune` ön güvenlik, API uyumluluğu, veri izolasyonu ve donanım denetimi (**E1 eğitimi henüz BAŞLATILMAMIŞTIR**)

---

## 1. Yönetici Özeti

A6.4.2 aşamasında oluşturulan [train_rdd2022.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py), [rdd2022_yolov8s.yaml](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/configs/rdd2022_yolov8s.yaml) ve [test_train_rdd2022.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/tests/test_train_rdd2022.py) bileşenleri uçtan uca denetlenmiştir:

* **Kritik Hata:** `0` (bulunmadı).
* **API & Yapılandırma:** `ultralytics==8.4.223` `DEFAULT_CFG_DICT` ile `%100` uyumlu (`UNKNOWN_ARGS: []`), tüm YAML parametreleri tanınıyor.
* **Veri & İzolasyon:** `train` (`21,662`), `val` (`4,641`) ve `internal_test` (`4,641`) bütünlüğü doğrulandı; `internal_test` eğitim, validation, early stopping ve örnekleme dışında kilitli.
* **Baseline Güvenliği:** [rdd2022-yolov8s.pt](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/models/weights/rdd2022-yolov8s.pt) SHA256 değeri beklenen `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55` ile bire bir aynı; eğitim çıktıları izole `C:\RoadGuardData\runs\finetune\E1_baseline_finetune` altına yazılacak.
* **Testler & Lint:** Pytest `26 passed in 4.65s`, Ruff `All checks passed!`, `git diff --check` temiz, `--dry-run` çıktı klasörü oluşturmadan doğrulamayı geçti.

---

## 2. Git ve Çalışma Ortamı

| Kontrol | Gözlenen Gerçek Çıktı |
|---|---|
| **`git status -sb`** | `## main...origin/main [ahead 14]` (çalışma ağacı tamamen temiz; ek dosya/değişiklik yok) |
| **Son 5 Commit (`git log -5 --oneline`)** | `6d2ba60 feat(training): add RTX 3050 VRAM smoke tests and A6.4.2 fine-tuning runner`<br>`d8e6b16 docs(eval): add A6.4.1 controlled fine-tuning strategy and dataset pre-audit`<br>`dd8d869 docs(eval): finalize A6.3 baseline evaluation and consistency audit`<br>`9fc475c docs(dataset): add A6.2.2.1 near-duplicate and split leakage analysis`<br>`aaf55c3 feat(dataset): add resilient RDD2022 download, verification, and preparation workflow (A6.2.2)` |
| **Beklenen A6.4.2 Commit Doğrulaması** | `6d2ba604d662f2dd9cb92792aa3e689d2ab84509` (HEAD üzerinde mevcut) |
| **`git diff --check`** | Çıkış kodu `0` (temiz) |
| **Push Durumu** | GitHub'a (`origin/main`) push yapılmamıştır (`ahead 14` yalnızca yerel `main`) |

---

## 3. Eğitim Kodu Güvenlik İncelemesi (`scripts/training/train_rdd2022.py`)

[train_rdd2022.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py) satır satır incelenmiş ve aşağıdaki güvenlik mekanizmaları kaynak kodda doğrulanmıştır:

| Güvenlik Kontrolü | Kaynak Konum | Doğrulanmış Davranış |
|---|---|---|
| **Baseline SHA256 Ön/Son Doğrulaması** | `verify_checkpoint_integrity` ([#L205-L215](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L205-L215)), `execute_training` ([#L496](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L496), [#L591](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L591)) | Eğitim başlamadan hemen önce ve eğitim tamamlandıktan sonra baseline ağırlığın SHA256 değerini doğrular; uyuşmazlıkta `ValueError` ile durur. |
| **Veri Seti & Split Yol Doğrulaması** | `validate_dataset_and_splits` ([#L227-L291](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L227-L291)) | `dataset_yaml` varlığını, `path` kök dizinini ve çözümlenen `train` / `val` klasörlerinin disk üzerinde mevcut olduğunu doğrular. |
| **`internal_test` Yasağı** | `_path_contains_forbidden_test` ([#L218-L224](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L218-L224)), [#L237-L280](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L237-L280) | Hem `train_split` / `val_split` isimlerinde hem çözümlenen dosya yollarında `internal_test` veya `test` geçmesini `ValueError` ile engeller. |
| **Benzersiz Deney Klasörü & Üzerine Yazma Engeli** | `validate_output_paths` ([#L294-L327](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L294-L327)), [#L535](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L535) | `project_dir` veya `experiment_dir` ile `models/weights` çakışmasını reddeder; `experiment_dir.exists()` durumunda `FileExistsError` fırlatır ve mevcut deney klasörünü asla silmez. `mkdir(exist_ok=False)` atomik koruma sağlar. |
| **Ultralytics `exist_ok=True` Kullanımı** | [#L562-L589](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L562-L589) | Yalnızca yukarıdaki `validate_output_paths` + `mkdir(exist_ok=False)` adımlarıyla benzersizliği kesinleşmiş yeni klasör açıldıktan **sonra** `model.train(..., exist_ok=True)` verilir. Bu sayede mevcut bir deneyin üzerine yazılmaz ve Ultralytics'in yeni açılan `E1_baseline_finetune` klasörünü `<experiment>2` diye yeniden adlandırması önlenir. |
| **Hata Yönetimi & Log Koruması** | [#L540-L615](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L540-L615) | İstisna durumunda `experiment_metadata.json` içine `status="failed"` ve hata sınıfı/mesajı yazılır, stack trace `training.log`'a kaydedilir, dosya tanıtıcıları `finally` bloğunda kapatılır. |
| **CUDA Kontrolü** | `check_cuda_and_gpu` ([#L330-L372](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L330-L372)) | GPU hedefi istendiğinde `torch.cuda.is_available()` kontrolü yapar; yoksa anlaşılır `RuntimeError` verir. |
| **Dry-Run Garantisi** | [#L523-L532](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py#L523-L532) | Tüm kontrolleri çalıştırıp özeti yazdırdıktan sonra klasör açmadan, dosya oluşturmadan ve `trainer_factory` çağırmadan döner. |

---

## 4. Ultralytics `8.4.223` API Uyumluluğu

Kurulu `ultralytics==8.4.223` sürümü `ultralytics.cfg.DEFAULT_CFG_DICT`, `BaseTrainer` ve `DetectionTrainer` üzerinden doğrudan sorgulanmıştır:

* **Tanınmayan Parametre Sayısı (`UNKNOWN_ARGS`):** **`[]` (`0` hata)** — `model.train(...)` içine aktarılan `24` argümanın tamamı (`data, imgsz, batch, workers, cache, device, amp, optimizer, lr0, lrf, cos_lr, weight_decay, warmup_epochs, epochs, patience, mosaic, mixup, close_mosaic, freeze, seed, deterministic, project, name, exist_ok`) `DEFAULT_CFG_DICT` içinde bire bir mevcuttur.
* **`freeze=0` Davranışı (`BaseTrainer._setup_train` incelemesi):**
  `freeze=0` verildiğinde `freeze_list = range(0)` (boş) olur ve yalnızca Ultralytics'in kendi dağıtım katmanı olan `always_freeze_names = [".dfl"]` dondurulur; yani `freeze=0`, `freeze=None` ile aynı şekilde tüm backbone/neck/head ağırlıklarını `lr0=0.0005` ile ince ayara açık bırakır.
* **Eğitim Ağırlık İzolasyonu:** Ultralytics `DetectionTrainer`, eğitilen `best.pt` ve `last.pt` ağırlıklarını `Path(project) / name / weights` (`C:\RoadGuardData\runs\finetune\E1_baseline_finetune\weights\`) içine yazar; kaynak `model=models/weights/rdd2022-yolov8s.pt` yalnızca `attempt_load_one_weight` ile okunur, üzerine yazılmaz.

---

## 5. YAML Parametre Doğrulaması ([rdd2022_yolov8s.yaml](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/configs/rdd2022_yolov8s.yaml))

| Parametre | YAML Değeri | Ultralytics `8.4.223` Varsayılanı | Doğrulanmış Anlam ve Uyum |
|---|---:|---:|---|
| `imgsz` | `512` | `640` | Eğitim/val giriş çözünürlüğü (`32` katı) — uyumlu |
| `batch` | `2` | `16` | Batch başına görsel sayısı (`nbs=64` ile gradyan biriktirme) — uyumlu |
| `workers` | `2` | `8` | DataLoader alt işlem sayısı (`RAM` açısından güvenli sınır) — uyumlu |
| `cache` | `false` | `false` | Görüntüleri RAM/disk'e önbelleklemez — uyumlu |
| `amp` | `true` | `true` | CUDA Automatic Mixed Precision (FP16) — uyumlu |
| `optimizer` | `AdamW` | `auto` | PyTorch AdamW optimizer — uyumlu |
| `lr0` | `0.0005` | `0.01` | Başlangıç öğrenme oranı (`fine-tuning` için düşük) — uyumlu |
| `lrf` | `0.05` | `0.01` | Final LR çarpanı (`lr0 * lrf = 2.5e-5`) — uyumlu |
| `cos_lr` | `true` | `false` | Kosinüs LR azaltma eğrisi — uyumlu |
| `weight_decay` | `0.0005` | `0.0005` | Ağırlık sönümleme düzenlileştirmesi — uyumlu |
| `warmup_epochs` | `3.0` | `3.0` | Isınma epoch süresi — uyumlu |
| `epochs` | `15` | `100` | Toplam eğitim epoch sayısı — uyumlu |
| `patience` | `5` | `100` | Early stopping bekleme penceresi (`val` fitness üzerinden) — uyumlu |
| `mosaic` | `0.5` | `1.0` | %50 olasılıkla 4'lü mozaik artırma — uyumlu |
| `mixup` | `0.0` | `0.0` | MixUp kapalı (ince çatlakları bulanıklaştırmamak için) — uyumlu |
| `close_mosaic` | `5` | `10` | Son `5` epoch mozaik kapatılır (`epochs 11–15` temiz asfalt) — uyumlu |
| `freeze` | `0` | `null` | `range(0)` -> ek katman dondurma yok (yalnız `.dfl`) — uyumlu |
| `seed` / `deterministic` | `42` / `true` | `0` / `true` | Tekrarlanabilir tohum ve deterministik çekirdekler — uyumlu |

*(Desteklenmeyen veya yanlış isimlendirilmiş parametre tespit edilmedi.)*

---

## 6. Veri Seti Bütünlüğü (`C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo`)

Canlı `data.yaml` ve split dizin sayımları yeniden doğrulanmıştır:

* **`data.yaml`:** `path: .`, `train: images/train`, `val: images/val`, `test: images/internal_test`, `names: {0: longitudinal_crack, 1: transverse_crack, 2: alligator_crack, 3: pothole}` (`4` sınıf, sıralama doğru).
* **Dosya Sayımları (Beklenen == Ölçülen):**

| Split | Beklenen Görsel / Etiket | Ölçülen Görsel / Etiket | Durum |
|---|---:|---:|---|
| `train` | `21,662` / `21,662` | **`21,662` / `21,662`** | Bire bir uyumlu |
| `val` | `4,641` / `4,641` | **`4,641` / `4,641`** | Bire bir uyumlu |
| `internal_test` | `4,641` / `4,641` | **`4,641` / `4,641`** | Bire bir uyumlu |

*(Not: 30,944 görselin bozuk/eksik dosya ve ham XML çapraz eşleşme kontrolü A6.4.1'de `0` hata olarak doğrulanmış olup o aşamadan bu yana veri setine hiçbir yazma yapılmamıştır.)*

---

## 7. Internal Test İzolasyonu

| Süreç Alanı | Kullanılan Veri | `internal_test` İzolasyon Kanıtı |
|---|---|---|
| **Training Dataset** | `images/train` (`21,662`) | `train_rdd2022.py` hem `train_split` adını hem çözümlenen yolu `_FORBIDDEN_TRAIN_TOKENS = {"internal_test", "test"}` ile reddeder; `data.yaml` içinde `train: images/train` doğrulanmıştır. |
| **Validation Dataset** | `images/val` (`4,641`) | `val_split: "val"` ve `val: images/val` doğrulanmıştır; `BaseTrainer` `val` anahtarını yükler. |
| **Early Stopping (`patience=5`)** | `images/val` fitness skoru | Ultralytics erken durdurması yalnızca her epoch sonunda `self.validator()` (`val` split) metriklerini kullanır. |
| **Hiperparametre Seçimi** | `images/val` | YAML ve E1/E2/E3 protokolü `internal_test` kullanmaz (`internal_test` değerlendirmesi çalıştırılmamıştır). |
| **Augmentation (`mosaic=0.5`)** | `images/train` | Yalnızca eğitim DataLoader'ı üzerinde uygulanır. |
| **Örnek Seçimi / Trainer Kaynağı** | — | `BaseTrainer` ve `DetectionTrainer` kaynak kodu incelemesinde eğitim sırasında `test` / `self.testset` / `internal_test` kullanan **hiçbir** dal yoktur. |

---

## 8. Baseline SHA256 Doğrulaması

* **Dosya:** [models/weights/rdd2022-yolov8s.pt](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/models/weights/rdd2022-yolov8s.pt)
* **Yeniden Hesaplanan SHA256:** `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55`
* **Beklenen SHA256:** `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55` -> **Eşleşti (değişmedi)**.
* **Çıktı İzolasyonu:** E1 çıktı dizini `C:\RoadGuardData\runs\finetune\E1_baseline_finetune` olup `models\weights` ile çakışmamaktadır.

---

## 9. GPU ve VRAM Değerlendirmesi

### Güncel GPU Telemetrisi (Canlı Ölçüm)
* **GPU Adı:** `NVIDIA GeForce RTX 3050 4GB Laptop GPU`
* **PyTorch (`torch.cuda.mem_get_info`):** Toplam `4,095.6 MB` · Kullanılan `805.3 MB` · **Boş `3,290.2 MB`**
* **`nvidia-smi`:** Toplam `4,096 MiB` · Kullanılan `292 MiB` · Boş `3,674 MiB` · Sıcaklık **`62°C`** · Kullanım `%17`
* **Aktif GPU Süreçleri (`nvidia-smi --query-compute-apps`):** Masaüstü/GUI süreçleri aktif (`Antigravity IDE.exe`, `Docker Desktop.exe`, `msedgewebview2.exe`, `WhatsApp.Root.exe`, Windows Shell/Host süreçleri; Windows WDDM altında süreç-bazlı VRAM `[N/A]` raporlanmaktadır).

### OOM Durumunda `batch=2 -> batch=1` Prosedürü ve İzleme
* `S2 (512, batch=2)` mini smoke testte `466.0 MB` PyTorch allocator peak reserved ile geçti; ancak tam `21,662` görselli eğitimde aktif `mosaic` ve yoğun sahneler nedeniyle OOM oluşursa **`batch=1`** (`S1`, `410.0 MB` peak reserved) güvenli geri çekilme seçeneğidir.
* **Önemli Operasyon Notu:** `E1_baseline_finetune` başlatıldığında klasör oluşturulduğu için, eğer ara epoch'ta OOM yaşanırsa mevcut `E1_baseline_finetune` klasörünün üzerine yazmak yerine yeni bir temiz YAML veya yeni deney adı (örn. `E1_baseline_finetune_b1`) ile başlatılmalıdır; güvenlik kilidi eski klasörü koruyacaktır.
* **Eğitim Sırasında Bellek İzleme:**
  1. Ultralytics konsol çıktısındaki `GPU_mem` sütunu her batch adımında anlık PyTorch reserved belleğini (`G`) gösterir.
  2. İkinci bir terminalde `nvidia-smi -l 5` (veya `--query-gpu=timestamp,temperature.gpu,memory.used,memory.free --format=csv -l 5`) çalıştırılarak cihaz düzeyinde toplam VRAM ve sıcaklık izlenmelidir.

---

## 10. Test ve Doğrulama Sonuçları

| Kontrol / Komut | Gerçek Sonuç |
|---|---|
| `.\.venv\Scripts\python.exe -m pytest scripts/training/tests scripts/model_evaluation/tests -q` | **`26 passed in 4.65s`** |
| `.\.venv\Scripts\python.exe -m ruff check scripts/training scripts/model_evaluation` | **`All checks passed!`** |
| `git diff --check` | Çıkış kodu `0` (temiz) |
| `--dry-run` (`--experiment` olmadan) | Çıkış kodu `2` (`--experiment` zorunlu argüman olarak doğrulandı) |
| `--dry-run --experiment E1_baseline_finetune` | Çıkış kodu `0`, `SHA256 VERIFIED`, `Free VRAM: 3290.2 MB / Total: 4095.6 MB`, `[DRY-RUN] All validations passed. Training was NOT started and no files were created.`, `RUN_DIR_EXISTS=False` |

---

## 11. Tespit Edilen Operasyonel Riskler (Kritik Engel Yok)

| Risk | Şiddet | Önlem |
|---|---|---|
| **Tam Veri Setinde Aktif Mosaic + `workers=2` Altında VRAM/RAM Artışı** | Orta | S2 `466.0 MB` allocator tüketimi yalnızca 4 görselliktir; E1'in ilk `1–2` epoch'unda `GPU_mem` ve `nvidia-smi -l 5` izlenmeli, OOM halinde `batch=1` (ve/veya Windows DataLoader sorunu çıkarsa `workers=0`) kullanılmalıdır. |
| **Arka Plan GPU Uygulamaları (Docker Desktop, Edge WebView, WhatsApp)** | Düşük-Orta | Başlangıç `~805 MB` masaüstü yükünü azaltmak için E1 başlatılmadan önce gereksiz GUI/Docker uygulamalarının kapatılması ek VRAM marjı kazandırır. |
| **Laptop Termal Kısılması (`62°C` başlangıç, ~2–3 saat tahmini koşu)** | Düşük-Orta | Havalandırma sağlanmalı; `last.pt` her epoch sonunda Ultralytics tarafından otomatik kaydedilir. |
| **CLI Kullanım Hatırlatması** | Düşük | `train_rdd2022.py` tasarım gereği `--experiment` parametresini zorunlu kılar (`--experiment E1_baseline_finetune` verilmelidir). |

---

## 12. E1 İçin Önerilen Son Yapılandırma

Doğrulanan [rdd2022_yolov8s.yaml](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/configs/rdd2022_yolov8s.yaml) yapılandırması E1 başlangıcı için geçerlidir (herhangi bir düzeltmeye ihtiyaç yoktur):

* `model_checkpoint`: `models/weights/rdd2022-yolov8s.pt` (SHA256 korumalı)
* `dataset_yaml`: `C:/RoadGuardData/RDD2022/prepared/rdd2022_yolo/data.yaml` (`train` / `val`)
* `imgsz=512`, `batch=2` *(OOM olursa `1`)*, `workers=2` *(DataLoader hatasında `0`)*, `cache=false`, `device="0"`, `amp=true`
* `optimizer=AdamW`, `lr0=0.0005`, `lrf=0.05`, `cos_lr=true`, `weight_decay=0.0005`, `warmup_epochs=3.0`, `epochs=15`, `patience=5`
* `mosaic=0.5`, `mixup=0.0`, `close_mosaic=5`, `freeze=0`, `seed=42`, `deterministic=true`
* `project_dir`: `C:/RoadGuardData/runs/finetune` -> **`E1_baseline_finetune`**

Onay verildiğinde kullanılacak hazır komut *(bu denetimde çalıştırılmamıştır)*:

```powershell
.\.venv\Scripts\python.exe scripts/training/train_rdd2022.py --config scripts/training/configs/rdd2022_yolov8s.yaml --experiment E1_baseline_finetune
```

---

## 13. Eğitim Başlatma Onayı Bekleniyor

* **Durum:** **DURUM A — E1 BAŞLATMAYA HAZIR**
* Bu denetim aşamasında **E1 eğitimi başlatılmamış**, hiçbir ağırlık/veri dosyası değiştirilmemiş ve `git commit` / `git push` yapılmamıştır.
* E1 eğitimini başlatmak için kullanıcıdan açık onay beklenmektedir.
