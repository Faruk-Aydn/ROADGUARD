# RoadGuard — A6.4.5 Veri Yolu Çözümleme Düzeltmesi ve `E1_baseline_finetune_r2` Hazırlığı

**Tarih:** `2026-12-02`
**Önceki Başarısız Deneme (Korundu):** `C:\RoadGuardData\runs\finetune\E1_baseline_finetune`
**Yeni Deney Klasörü:** `C:\RoadGuardData\runs\finetune\E1_baseline_finetune_r2`

---

## 1. İlk Denemenin (`E1_baseline_finetune`) Başarısızlık Nedeni

İlk E1 başlatma denemesi `2026-12-02T10:27:31Z` tarihinde 1. epoch başlamadan önce aşağıdaki Ultralytics `8.4.223` hatasıyla durmuştur (`OOM` değildir; başarısız deney klasörü silinmeden korunmuştur):

```text
RuntimeError: Dataset 'C://RoadGuardData/RDD2022/prepared/rdd2022_yolo/data.yaml' error
Dataset 'C://RoadGuardData/RDD2022/prepared/rdd2022_yolo/data.yaml' images not found,
missing path 'C:\Users\ASUS\OneDrive\Masaüstü\goruntuProje2\images\val'
```

* **Kök Neden:** Orijinal `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\data.yaml` dosyası göreli `path: .` içermektedir. [train_rdd2022.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py) kendi ön doğrulamasında `path: .` değerini `data.yaml` dizinine göre çözüp doğrularken, Ultralytics `8.4.223` `check_det_dataset(...)` bunu mevcut çalışma dizini olan `C:\Users\ASUS\OneDrive\Masaüstü\goruntuProje2` üzerinden çözmeye çalışmıştır.

---

## 2. Uygulanan Güvenli Çözüm (`write_resolved_dataset_yaml`)

Orijinal `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\data.yaml` dosyasına (SHA256: `dfb0cd57fe84a133565dc370fb27778ecfbedb7858a1e8ba5fbe3c7094dce8a6`) ve veri setine **hiç dokunulmadan**, [train_rdd2022.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py) güncellenmiştir:

1. **`validate_dataset_and_splits` Güçlendirmesi:**
   * `resolved_train` ve `resolved_val` yollarının `dataset_root` içinde kaldığı (`is_relative_to`) zorunlu kılındı (kök dışına taşan yollar `ValueError` ile reddedilir).
   * `_verify_split_has_images` ile `train` ve `val` klasörlerinde gerçekten görsellerin bulunduğu doğrulandı.
   * `names` alanının boş olmadığı kontrol edildi ve `internal_test` / `test` yasağı korundu.
2. **`write_resolved_dataset_yaml` Yardımcı Fonksiyonu:**
   * Orijinal `data.yaml` dosyasını salt-okunur okuyup `path` alanını mutlak `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo` yoluna çevirir.
   * Yeni deney klasörü altına (`resolved_dataset.yaml`) **yalnızca `path`, `train`, `val`, `names`** alanlarını yazar; `test` ve `internal_test` alanlarını kesinlikle dışarıda bırakır.
   * Yazılan dosyayı hemen geri okuyarak mutlak `path` bulunduğunu ve `test` / `internal_test` anahtarlarının olmadığını yeniden doğrular.
   * `model.train(data=str(resolved_ds_yaml), ...)` çağrısına yalnızca bu yeni oluşturulan `resolved_dataset.yaml` dosyası geçirilir.

---

## 3. İlk Deneme vs İkinci Deneme (`r2`) Farkı

| Özellik | `E1_baseline_finetune` (İlk Deneme) | `E1_baseline_finetune_r2` (Düzeltilmiş) |
|---|---|---|
| **Ultralytics'e Verilen `data`** | Orijinal `data.yaml` (`path: .`) | Deney içi `resolved_dataset.yaml` (`path` mutlak) |
| **`test` / `internal_test` YAML İçeriği** | Orijinal YAML'da `test: images/internal_test` satırı mevcuttu | `test` ve `internal_test` tamamen dışlandı |
| **Kök Dışı Path & Boş Split Kontrolü** | Yalnızca varlık ve isim kontrolü | Kök içinde kalma (`is_relative_to`) + görsel varlığı kontrolü |
| **Durum** | Epoch 1 başlamadan path hatasıyla durdu (korundu) | Dry-run ve testler geçti; yeni izole klasörle çalıştırılmaya hazır |

---

## 4. Test, Ruff ve Dry-Run Doğrulamaları

* **Pytest (`scripts/training/tests` + `scripts/model_evaluation/tests`):** **`28 passed in 8.59s`** (yeni testler: farklı çalışma dizininde `path: .` çözümlemesi, mutlak `path` doğrulaması, orijinal `data.yaml` SHA256 değişmezliği, `test`/`internal_test` yokluğu, kök dışına kaçan/boş/eksik split reddi, mock eğitimde `resolved_dataset.yaml` kullanımı).
* **Ruff (`ruff check scripts/training scripts/model_evaluation`):** **`All checks passed!`**
* **`--dry-run --experiment E1_baseline_finetune_r2`:** Çıkış kodu `0`, `Dataset Root: C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo (resolved absolute)`, `Internal Test: ISOLATED`, `R2_EXISTS=False`.
* **Bütünlük:** Orijinal `data.yaml` SHA256 (`dfb0cd57fe84a133565dc370fb27778ecfbedb7858a1e8ba5fbe3c7094dce8a6`) ve baseline `rdd2022-yolov8s.pt` SHA256 (`94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55`) değişmedi.
