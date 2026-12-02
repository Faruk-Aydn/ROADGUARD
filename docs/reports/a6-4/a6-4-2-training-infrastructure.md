# RoadGuard — A6.4.2 Tekrarlanabilir Fine-Tuning Altyapısı Raporu

**Tarih:** `2026-12-02`
**İlişkili Smoke Test Raporu:** [a6-4-2-vram-smoke-test.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-4/a6-4-2-vram-smoke-test.md)
**Durum:** Eğitim altyapısı hazır, birim testleri ve CLI `--dry-run` doğrulandı; **tam eğitim başlatılmamıştır**.

---

## 1. Oluşturulan Modüller ve Dizin Mimarisi

Mevcut proje yapısı (`scripts/model_evaluation/` yanına temiz ayrım) korunarak eğitim altyapısı `scripts/training/` modülü altında konumlandırılmıştır:

| Dosya | Rol |
|---|---|
| [scripts/training/__init__.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/__init__.py) | Eğitim paket başlangıcı |
| [scripts/training/configs/rdd2022_yolov8s.yaml](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/configs/rdd2022_yolov8s.yaml) | E1 aday hiperparametreleri, checkpoint SHA256 ve yol yapılandırması |
| [scripts/training/train_rdd2022.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py) | Yapılandırma doğrulama, güvenlik kontrolleri, `--dry-run` ve eğitim çalıştırıcısı |
| [scripts/training/tests/__init__.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/tests/__init__.py) | Test paket başlangıcı |
| [scripts/training/tests/test_train_rdd2022.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/tests/test_train_rdd2022.py) | GPU gerektirmeyen mock'lu güvenlik ve metadata birim testleri |

### Deney Çıktı Klasör Yapısı
* YAML içinde `project_dir: "C:/RoadGuardData/runs/finetune"` olarak belirlenmiştir. Bu sayede her deney (`E1_baseline_finetune/`, `E2_pothole_oversampling/`, `E3_resolution_optimization/`) izole alt dizinlere yazılır, OneDrive dosya kilitlemesine takılmaz ve büyük ağırlıklar Git deposuna girmez.
* Gerçek eğitim yapılmadığı için bu klasör altında henüz hiçbir ağırlık veya sahte sonuç oluşturulmamıştır (`RUN_DIR_EXISTS=False`).

---

## 2. YAML Yapılandırması ve CLI Kullanımı

[rdd2022_yolov8s.yaml](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/configs/rdd2022_yolov8s.yaml) dosyası parametreleri Python koduna sabitlemeden tüm eğitim ayarlarını (`model_checkpoint`, `expected_checkpoint_sha256`, `dataset_yaml`, `train_split`, `val_split`, `imgsz=512`, `batch=2`, `workers=2`, `cache=false`, `device="0"`, `amp=true`, `optimizer=AdamW`, `lr0=0.0005`, `lrf=0.05`, `cos_lr=true`, `weight_decay=0.0005`, `warmup_epochs=3.0`, `epochs=15`, `patience=5`, `mosaic=0.5`, `mixup=0.0`, `close_mosaic=5`, `freeze=0`, `seed=42`, `deterministic=true`, `project_dir`) yönetir.

### Örnek `--dry-run` Komutu ve Gerçek Çıktısı

```powershell
.\.venv\Scripts\python.exe scripts/training/train_rdd2022.py --config scripts/training/configs/rdd2022_yolov8s.yaml --experiment E1_baseline_finetune --dry-run
```

Çıktı (gerçek GPU ve gerçek RDD2022 doğrulamasıyla):

```text
=== RoadGuard Fine-Tuning Pre-Flight Summary ===
Mode            : DRY-RUN (no training, no writes)
Checkpoint      : C:\Users\ASUS\OneDrive\Masaüstü\goruntuProje2\models\weights\rdd2022-yolov8s.pt
Checkpoint SHA  : 94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55 (VERIFIED)
Dataset YAML    : C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\data.yaml
Train Split     : train -> C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\images\train
Val Split       : val -> C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\images\val
Experiment Dir  : C:\RoadGuardData\runs\finetune\E1_baseline_finetune
Device / GPU    : 0 | NVIDIA GeForce RTX 3050 4GB Laptop GPU | Free VRAM: 3290.2 MB / Total: 4095.6 MB | PyTorch 2.6.0+cu124 (CUDA 12.4)
Hyperparameters : imgsz=512, batch=2, workers=2, cache=False, amp=True, optimizer=AdamW, lr0=0.0005, lrf=0.05, cos_lr=True, weight_decay=0.0005, warmup_epochs=3.0
Schedule & Aug  : epochs=15, patience=5, mosaic=0.5, mixup=0.0, close_mosaic=5, freeze=0, seed=42, deterministic=True
[DRY-RUN] All validations passed. Training was NOT started and no files were created.
```

---

## 3. Uygulanan Güvenlik Kontrolleri ([train_rdd2022.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py))

1. **YAML Şema ve Aralık Doğrulaması:** Eksik anahtar, sözdizimi hatası, 32'nin katı olmayan `imgsz`, geçersiz SHA256 biçimi ve desteklenmeyen optimizer reddedilir.
2. **Salt-Okunur Baseline & SHA256 Doğrulaması:** Eğitim öncesi (`verify_checkpoint_integrity`) ve eğitim bitiminde baseline checkpoint SHA256 değeri doğrulanır; uyuşmazlıkta çalışma durdurulur.
3. **`internal_test` İzolasyonu:** `validate_dataset_and_splits`, hem `train_split`/`val_split` adında hem de çözümlenen split yollarında `internal_test` veya `test` kullanımını reddeder.
4. **Çakışma ve Üzerine Yazma Koruması:** `validate_output_paths`, çıktı dizininin baseline ağırlık klasörüyle (`models/weights`) çakışmasını engeller, geçersiz deney adlarını (`..`, `/` vb.) reddeder ve mevcut deney klasörünü asla silmez/ezmez (`FileExistsError`).
5. **CUDA / GPU Kontrolü:** `check_cuda_and_gpu`, CUDA yoksa anlaşılır `RuntimeError` verir; eğitim başlamadan önce gerçek boş/toplam VRAM bilgisini yazdırır.
6. **Kayıtlı Deney İzlenebilirliği:** Eğitim modunda izole deney dizini içinde `resolved_config.yaml`, `training.log` ve `experiment_metadata.json` oluşturulur (`--dry-run` modunda hiçbir dosya yazılmaz).

---

## 4. Test ve Kalite Kontrolleri

* **Pytest (`scripts/training/tests` + `scripts/model_evaluation/tests`):** **`26 passed in 4.71s`** (`test_train_rdd2022.py` içindeki 8 test fonksiyonu + `scripts/model_evaluation/tests/` içindeki 18 mevcut test — eksiksiz geçti; hiçbir mevcut test bozulmadı).
* **Ruff (`ruff check scripts/training scripts/model_evaluation`):** **`All checks passed!`**
* **Eğitim Başlatılmama Teyidi:** Tam veri seti üzerinde eğitim ve hiçbir gerçek E1/E2/E3 deneyi çalıştırılmamıştır; `C:\RoadGuardData\runs\finetune\E1_baseline_finetune` dizini mevcut değildir.

---

## 5. A6.4.3 İçin Önerilen Sonraki Adımlar (Onay Beklenmektedir)

1. Kullanıcı onayı sonrası mevcut A6.4.2 altyapı ve rapor değişikliklerinin yerel commit'e alınması.
2. Ardından kullanıcı onayıyla **Deney E1 (`E1_baseline_finetune`)** için `train_rdd2022.py` koşusunun başlatılması (Windows `workers=2` DataLoader davranışı ilk batch'te izlenerek gerekirse `workers=0` ile çalıştırılması) ve bitiminde `validation` (`conf=0.001` & `conf=0.35`) sonuçlarının A6.3 baseline ile karşılaştırılması.
