# RoadGuard — A6.4.1 Kontrollü Fine-Tuning Deney Planı ve Salt-Okunur Teknik Ön İnceleme

**Tarih:** `2026-12-02`
**Referans Baseline Commit:** `dd8d869d7b04400be7af8a86a2e316caf8e81a75` (`main...origin/main [ahead 12]`)
**Kapsam:** Salt-okunur teknik ön inceleme ve deney tasarımı (bu aşamada **model eğitimi / fine-tuning başlatılmamıştır**).

---

## 1. Yönetici Özeti

1. **Git ve Baseline Güvenliği Temiz:** Yerel depo `dd8d869` commit'inde temiz durumdadır; üretim ağırlığı [rdd2022-yolov8s.pt](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/models/weights/rdd2022-yolov8s.pt) beklenen `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55` SHA256 değerini korumaktadır ve ne `.pt` ağırlıkları ne de veri seti Git tarafından izlenmektedir.
2. **Hazırlanmış Veri Seti Etiket Doğruluğu %100 Temiz:** `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo` altındaki `30,944` görsel ve `45,588` bounding box üzerinde yapılan eksiksiz ham XML -> YOLO çapraz denetimi **`0` bozuk etiket, `0` sınıf kayması ve `5,319 / 5,319` bire bir `D40 -> pothole` eşleşmesi** doğrulamıştır. Sınıf `3` (`pothole`) başarısızlığı kendi hazırlanmış veri setimizdeki etiket hatasından kaynaklanmamaktadır.
3. **Sınıf 3 Probleminin Durumu:** Mevcut baseline `pothole` `val AP@50 = 0.0016` ve `conf=0.35` Recall = `0.0062` düzeyindedir; buna karşın ilk 3 çatlak sınıfı ortalama `0.6401` `AP@50` üretmektedir. Ham RDD2022 XML kontrollerinde `rdd2022-yolov8s.pt` ağırlığının sınıf `3` çıktısının `Repair`/`D43`/`D44`/`D50` nesnelerinde tetiklendiği ve checkpoint metadata'sında `dronefreak/DetectionBench` kaynağı ile `cls_remap=True` kaydı bulunduğu **doğrudan kanıtlanmıştır**; orijinal eğitim sırasında sınıf `3`'ün bu etiketlerle eşleştirilmiş olması ise checkpoint orijinal eğitim veri seti betiğini içermediği için **kanıtlanmamış en güçlü teknik hipotez** olarak sınıflandırılmıştır.
4. **RTX 3050 (4 GB) İçin Kontrollü Strateji:** Ölçülen boş VRAM **`3,290.2 MB`** ve kullanılabilir sistem RAM **`6.80 GB`** olduğundan `cache=False`, `amp=True`, `imgsz=512`, `batch=2` (OOM durumunda `batch=1` yedek) ve `workers=2` (Windows sorununda `0`) güvenli başlangıç noktası olarak belirlenmiştir. Bağımsız **E1 (Güvenli Başlangıç)**, **E2 (Pothole Odaklı Örnekleme/Kayıp Dengesi)** ve **E3 (Çözünürlük / İnce Ayar)** deneyleri `train` üzerinde eğitilip yalnızca `validation` üzerinden seçilecek; `internal_test` final model seçilene kadar kilitli tutulacaktır.

---

## 2. Mevcut Sistem, Donanım ve Gerçek Dosya Konumları

### 2.1 Ölçülen Donanım ve Yazılım Ortamı (2026-12-02)

| Bileşen | Ölçülen Değer |
|---|---|
| **İşletim Sistemi / Python** | `Windows-10-10.0.26300-SP0` · Python `3.11.5` (`.venv`) |
| **CPU / Sistem RAM** | `12` mantıksal çekirdek · Toplam **`15.68 GB`** RAM / Boş **`6.80 GB`** |
| **GPU** | `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`Compute Capability 8.6`) |
| **GPU VRAM (Anlık Ölçüm)** | Toplam **`4,095.6 MB`** · Kullanılan `805.3 MB` · Boş **`3,290.2 MB`** |
| **PyTorch / CUDA / Ultralytics** | `torch==2.6.0+cu124` · `CUDA available=True` (`CUDA 12.4`) · `ultralytics==8.4.223` |

### 2.2 Doğrulanmış Proje Dosya Konumları

Görev tanımında `scripts/prepare_rdd2022.py` ve `scripts/dataset_audit.py` olarak anılan modüllerin gerçek konumları `scripts/model_evaluation/` altındadır:

* **Veri Hazırlama ve Denetim Kodları:**
  * [prepare_rdd2022.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/prepare_rdd2022.py)
  * [dataset_audit.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/dataset_audit.py)
  * [run_dataset_audit.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/run_dataset_audit.py)
  * [run_split_integrity_report.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/run_split_integrity_report.py)
* **Değerlendirme ve GPU Benchmark Kodları:**
  * [evaluate_model.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/evaluate_model.py)
  * [run_baseline_a63.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/run_baseline_a63.py)
  * [model_inspector.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/model_inspector.py)
  * [gpu_benchmark.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/gpu_benchmark.py)
* **A6.2.2 Veri Hazırlama Raporları (`docs/reports/a6-2-2/`):**
  * [preparation_report.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-2-2/preparation_report.md), [dataset_quality_report.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-2-2/dataset_quality_report.md), [dataset_quality_report.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-2-2/dataset_quality_report.json)
* **A6.3 Baseline Değerlendirme Raporları (`docs/reports/a6-3/`):**
  * [baseline_evaluation.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_evaluation.md), [baseline_metrics.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_metrics.json), [class_metrics.csv](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/class_metrics.csv)
  * [error_analysis.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_analysis.md), [error_analysis_summary.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_analysis_summary.json)
  * [leakage_sensitivity_analysis.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/leakage_sensitivity_analysis.md), [baseline_consistency_audit.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_consistency_audit.md), [evaluation_config.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/evaluation_config.json)
* **Harici Veri Seti ve Yapılandırma:**
  * `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\data.yaml` (OneDrive ve Git deposu dışında)

---

## 3. Baseline Model ve Git Güvenliği Doğrulaması

| Kontrol | Doğrulanmış Sonuç |
|---|---|
| **`git status -sb`** | `## main...origin/main [ahead 12]` (çalışma ağacı temiz, beklenmeyen değişiklik yok) |
| **Son Yerel Commit** | `dd8d869d7b04400be7af8a86a2e316caf8e81a75` (`docs(eval): finalize A6.3 baseline evaluation and consistency audit`, 35 dosya) |
| **Baseline Ağırlık Konumu** | `models/weights/rdd2022-yolov8s.pt` |
| **Baseline SHA256** | `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55` (beklenen değerle **bire bir aynı**) |
| **Git İzleme Kontrolü** | `git ls-files '*.pt'` boş döndü; veri seti `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo` altında olup Git tarafından izlenmemektedir |
| **Model Mimarisi** | `DetectionModel` (`YOLOv8s`), `11,137,148` parametre (fused `72` katman, `11,127,132` param, `28.4 GFLOPs`) |
| **Gömülü Sınıf İsimleri** | `{0: 'longitudinal_crack', 1: 'transverse_crack', 2: 'alligator_crack', 3: 'pothole'}` |
| **Üretim Ayarları** | `imgsz=640`, `confidence_threshold=0.35`, `iou_threshold=0.45` ([evaluation_config.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/evaluation_config.json)) |

### A6.3 Referans Baseline Özeti (`model.val`, `imgsz=640`, `iou=0.45`)

| Küme & Rejim | Precision | Recall | F1 | mAP@50 | mAP@50-95 | `longitudinal` AP@50 | `transverse` AP@50 | `alligator` AP@50 | `pothole` AP@50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` (`conf=0.001`) | `0.5079` | `0.4497` | `0.4770` | **`0.4804`** | **`0.2536`** | `0.6059` | `0.6214` | `0.6929` | **`0.0016`** |
| `val` (`conf=0.35`) | `0.5889` | `0.3703` | `0.4547` | `0.3320` | `0.1920` | `0.4238` | `0.4078` | `0.4959` | **`0.0005`** |
| `internal_test` (`conf=0.001`) | `0.5012` | `0.4616` | `0.4806` | **`0.4850`** | **`0.2548`** | `0.6238` | `0.6274` | `0.6876` | **`0.0012`** |
| `internal_test` (`conf=0.35`) | `0.5878` | `0.3674` | `0.4522` | `0.3332` | `0.1925` | `0.4403` | `0.4306` | `0.4618` | **`0.0003`** |

*(Leakage-sensitive doğrulama farkları: `val` `4,221` görselde `mAP@50 = 0.4762` (`-0.0042`), `internal_test` `4,169` görselde `mAP@50 = 0.4828` (`-0.0022`) — detaylar [leakage_sensitivity_analysis.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/leakage_sensitivity_analysis.md) içindedir.)*

---

## 4. Veri Seti Yapısı ve Sınıf Dağılımı (Salt-Okunur Tam Doğrulama)

`C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo` üzerindeki `30,944` görsel ve `30,944` `.txt` etiket dosyasının tamamı doğrudan taranmıştır:

### 4.1 Split ve Bütünlük Sayımları

| Split | Görsel | Etiket `.txt` | Eksik / Yetim Etiket | Boş Etiket (`%`) | Toplam BBox | Görsel Başına Ort. Kutu | Bozuk Satır / Sınıf / BBox | Sınıf ID Aralığı |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `train` | `21,662` | `21,662` | `0` / `0` | `8,207` (`%37.89`) | `32,004` | `1.4774` | `0` / `0` / `0` | `[0, 3]` |
| `val` | `4,641` | `4,641` | `0` / `0` | `1,759` (`%37.90`) | `6,931` | `1.4934` | `0` / `0` / `0` | `[0, 3]` |
| `internal_test` | `4,641` | `4,641` | `0` / `0` | `1,758` (`%37.88`) | `6,653` | `1.4335` | `0` / `0` / `0` | `[0, 3]` |
| **Toplam** | **`30,944`** | **`30,944`** | **`0` / `0`** | **`11,724` (`%37.89`)** | **`45,588`** | **`1.4732`** | **`0` / `0` / `0`** | **`[0, 3]`** |

* Tüm koordinatlar `[0.0, 1.0]` normalize aralığında, `0 < bw, bh <= 1.0` ve kenar sınırları geçerlidir (`bad_bbox = 0`, `malformed = 0`).
* Boş etiket oranı üç split boyunca `%37.88–%37.90` aralığında dengeli tutulmuştur (gerçek hasarsız yol kareleri).

### 4.2 Sınıf Dağılımı ve Dengesizlik Oranları

| ID | Sınıf | `train` Kutu (`Görsel`, `Ort/Görsel`) | `val` Kutu (`Görsel`, `Ort/Görsel`) | `internal_test` Kutu (`Görsel`, `Ort/Görsel`) | Toplam Kutu (`Pay %`) | `pothole`'a Göre Oran |
|---:|---|---:|---:|---:|---:|---:|
| `0` | `longitudinal_crack` | `16,483` (`8,229`, `0.7609`) | `3,590` (`1,793`, `0.7735`) | `3,344` (`1,770`, `0.7205`) | `23,417` (`%51.37`) | **`4.40x`** |
| `1` | `transverse_crack` | `6,794` (`4,494`, `0.3136`) | `1,465` (`966`, `0.3157`) | `1,389` (`975`, `0.2993`) | `9,648` (`%21.16`) | `1.81x` |
| `2` | `alligator_crack` | `5,058` (`4,081`, `0.2335`) | `1,064` (`866`, `0.2293`) | `1,082` (`882`, `0.2331`) | `7,204` (`%15.80`) | `1.35x` |
| `3` | `pothole` | `3,669` (`2,015`, `0.1694`) | `812` (`432`, `0.1750`) | `838` (`431`, `0.1806`) | `5,319` (`%11.67`) | **`1.00x`** |

* **Önemli dağılım gözlemi:** `train` kümesinde `pothole` kutuları toplam etiketlerin yalnızca `%11.46`'sını oluşturmakta, görsel bazında ise `2,015 / 21,662` (**`%9.30`**) görselde yer almaktadır. Çoğunluk sınıfı `longitudinal_crack` ile `pothole` arasındaki kutu dengesizliği **`4.40x`** düzeyindedir.

---

## 5. Etiket ve Sınıf Eşlemesi Doğrulaması (`XML -> YOLO`)

1. **`data.yaml` Kontrolü:** `path: .`, `train: images/train`, `val: images/val`, `test: images/internal_test`, `names: {0: longitudinal_crack, 1: transverse_crack, 2: alligator_crack, 3: pothole}`.
2. **Dönüştürme Kodu Kontrolü ([prepare_rdd2022.py#L29-L36](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/prepare_rdd2022.py#L29-L36)):**
   `RDD2022_TO_ROADGUARD_MAP = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}` ve varsayılan `unmapped_policy="exclude"` politikası kullanılmıştır. Bu sayede `D44`, `D50`, `Repair`, `D43`, `D01`, `D11`, `Block crack`, `D0w0` içeren `7,440` görsel (`4,546` karışık + `2,894` yalnız eşlenmeyen) veri setine hiç alınmamıştır ([preparation_report.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-2-2/preparation_report.md)).
3. **Tüm 7 Ülke XML Dizini Üzerinde %100 Çapraz Doğrulama:**

| Çapraz Kontrol Ölçütü | Ölçülen Değer | Yorum |
|---|---:|---|
| Ham XML ile eşleşen hazırlanmış görsel | **`30,944 / 30,944`** | `%100` tam eşleşme |
| XML eşlenen sınıf sayımı == YOLO `.txt` sayımı | **`30,944` (`Mismatch: 0`)** | Tek bir görselde bile fark yok |
| Ham XML toplam `D40` kutusu vs YOLO sınıf `3` | **`5,319` vs `5,319`** | Bire bir `D40 -> pothole` dönüşümü doğrulandı |
| Hazırlanan görsellerdeki eşlenmemiş XML etiketi | **`0` (`{}`)** | `Repair`, `D43`, `D44`, `D50` vb. tamamen dışlanmış |
| `D40` dışı etiketin sınıf `3`'e sızması | **`0`** | Sıfır etiket kirliliği |

* **Doğrulanan örnek kayıtlar:** `China_Drone_000048` (`train`, XML `{3: 1}` == YOLO `{3: 1}`), `China_Drone_000057` (`internal_test`, `{3: 2}` == `{3: 2}`), `China_Drone_000061` (`train`, `{1: 2, 3: 1}` == `{1: 2, 3: 1}`), `China_Drone_000062` (`train`, `{3: 2}` == `{3: 2}`), `China_Drone_000136` (`train`, `{3: 1}` == `{3: 1}`).

---

## 6. Pothole (Sınıf 3) Probleminin Kanıt Düzeyine Göre Analizi

A6.3 ölçümleri (`val AP@50 = 0.0016`, `conf=0.35 Recall = 0.0062`, `TP=5/812`) ve hata analizi (`808` kaçırmanın yalnızca `1`'i `0.15–0.35` aralığında, `155` FP) dikkate alınarak olası nedenler kanıt düzeyine göre sıralanmıştır:

| Sıra | Olası Neden | Kanıt Düzeyi | Mevcut Kanıtlar | Kesinleştirme İçin Gereken Ek Kanıt |
|---:|---|---|---|---|
| **1** | **Yukarı akış checkpoint'te sınıf `3`'ün eğitim sırasında `Repair`, `D43`, `D44`, `D50` gibi etiketlerle eşleştirilmiş olabileceği** | **En Güçlü Teknik Hipotez (Doğrudan Kanıtlanmamış)** | **Doğrudan kanıtlı:** (a) Modelin sınıf `3`'te `D40` `AP@50=0.0016` üretmesi, (b) Ham `Repair`, `D43`, `D44`, `D50` örneklerinde `0.60–0.93` güvenle sınıf `3` tahmini üretmesi, (c) Checkpoint metadata'sında `dronefreak/DetectionBench` kaynağı ve `cls_remap=True` kaydı. Ancak `.pt` dosyası orijinal `data.yaml`/dönüştürme kodunu içermez. | `dronefreak/DetectionBench` deposunun `687ed084d7533d84289a0d9053729ca9ac1aa72f` commit'indeki RDD2022 sınıf eşleme betiği ve `/home/neural_debugger/.../RDD2022/yolo_dataset/data.yaml` içeriği. |
| **2** | **Sınıf dengesizliği (`4.40x`) ve küçük/düşük kontrastlı `pothole` hedefleri** | **Doğrudan Kanıtlanmış Katkı Faktörü** (tek başına `0.0016` çöküşünü açıklamaz) | `train` görsellerinin yalnızca `%9.30`'unda (`2,015/21,662`) `pothole` var; A6.3.4'te küçük (`< %1` alan) nesne recall'ı `0.2245`, `dark_shadow` recall'ı `0.2905`. Ancak `alligator_crack` yalnızca `1.35x` daha sıkken `0.6929 AP@50` alabilmektedir. | Temiz `D40` üzerinde **E1** fine-tuning'i sonrası sınıf `3` `AP@50` sıçramasının ölçülmesi ve **E2** oversampling kıyaslaması. |
| **3** | **Üretim eşiği (`conf=0.35`) ve IoU/NMS etkisi** | **İkincil Faktör (Elenmiş Ana Neden)** | `error_analysis_summary.json` içinde `0.15–0.35` bandında `808` kaçırmanın yalnızca **`1`**'i geri kazanılabilmiştir (`%0.12`); `conf=0.001` altında bile `AP@50 = 0.0016`. | `conf=0.001` sonuçları bu faktörün ana neden olmadığını zaten göstermiştir; E1 sonrası `conf` taraması yeterlidir. |
| **4** | **RoadGuard hazırlanmış veri setinde etiket/eşleme hatası** | **Çürütülmüş (Elendi)** | `30,944 / 30,944` tam XML -> YOLO doğrulamasında `0` uyumsuzluk, `5,319 / 5,319` tam `D40` eşleşmesi. | Ek kanıt gerekmez; veri seti etiketleri doğrulanmıştır. |

---

## 7. RTX 3050 4 GB VRAM İçin Eğitim Parametreleri Değerlendirmesi

Mevcut boş VRAM **`3,290.2 MB`** (Windows masaüstü/görüntü yükü `805.3 MB`) ve boş sistem RAM **`6.80 GB`** sınırları altında eğitim parametreleri değerlendirilmiştir.

> [!IMPORTANT]
> Aşağıdaki eğitim VRAM tüketimi ve epoch süresi değerleri **henüz eğitim çalıştırılarak ölçülmemiş olup donanım sınırlarına dayalı teknik tahmin (Tahmin)** niteliğindedir; A6.4.2 başında 1-epoch / kısa batch smoke-test ile doğrudan ölçülecektir.

### 7.1 `imgsz` × `batch` VRAM ve Süre Uygulanabilirlik Matrisi (`YOLOv8s`, `amp=True`, `cache=False`) — *Tahmin*

| `imgsz` | `batch=1` VRAM *Tahmini* | `batch=2` VRAM *Tahmini* | `batch=4` VRAM *Tahmini* | Değerlendirme ve Risk Notu |
|---|---:|---:|---:|---|
| **`416`** | `~0.9–1.3 GB` *(Tahmin)* | `~1.3–1.8 GB` *(Tahmin)* | `~2.0–2.7 GB` *(Tahmin)* | En güvenli OOM yedeği; ancak küçük çatlak ve uzak `pothole` detayını (`< %1` alan) kaybeder. |
| **`512`** | `~1.2–1.7 GB` *(Tahmin)* | **`~1.8–2.5 GB` *(Tahmin)*** | `~2.9–3.6 GB` *(Yüksek OOM riski, Tahmin)* | **`3,290.2 MB` boş VRAM için en iyi hız/çözünürlük/güvenlik dengesi (`batch=2`, OOM olursa `batch=1`).** |
| **`640`** | `~1.6–2.3 GB` *(Tahmin)* | `~2.6–3.4 GB` *(Sınırda/OOM riski, Tahmin)* | `> 3.8 GB` *(OOM beklenir, Tahmin)* | Üretim çözünürlüğüyle (`640`) tam uyumludur; ancak Windows `805 MB` masaüstü yükü varken `batch=2` sınırda kalabilir (`batch=1` daha güvenli, sadece E3'te denenmeli). |

* **Eğitim Süresi Tahmini (`21,662` train görseli + `4,641` val görseli) — *Tahmin*:** RTX 3050 4 GB Laptop GPU üzerinde `imgsz=512, batch=2, amp=True` ile epoch başına **`~6–12 dakika`** *(Tahmin; veri yükleme + mosaic + val dahil)*; `15` epoch **E1** toplamı yaklaşık **`1.5–3 saat`** *(Tahmin)*. Laptop termal kısılmasına karşı `save_period=1` zorunlu tutulmalıdır.

### 7.2 Parametre Bazlı Teknik Değerlendirme ve İlk Öneri

| Parametre | Değerlendirilen Seçenekler | Önerilen İlk Değer (E1) | Teknik Gerekçe |
|---|---|---|---|
| **`imgsz`** | `416`, `512`, `640` | **`512`** | `640` VRAM sınırında (`~3.3 GB` boş); `416` ince çatlakları eritir (`small` recall zaten `0.2245`). `512` güvenli VRAM marjı bırakır. |
| **`batch`** | `1`, `2`, `4` | **`2`** *(Yedek: `1`)* | `batch=4` `imgsz=512/640`'ta OOM riski taşır. `batch=2` (gerekirse `batch=1`) + Ultralytics `nbs=64` otomatik gradient biriktirme (accumulate) ile kararlı gradyan sağlar. |
| **`workers`** | `0`, `2`, `4` | **`2`** *(Hata/RAM'da `0`)* | Windows `spawn` multiprocessing her worker için Python bellek kopyası açar (`6.80 GB` boş RAM). `workers=2` güvenli sınırdır; DataLoader/shared-memory hatasında `workers=0` kullanılmalıdır. |
| **`cache`** | `False`, `'disk'`, `'ram'` | **`False`** | `'ram'` `30,944` görseli `6.80 GB` boş RAM'e sığdıramaz ve çökertir; `'disk'` `C:` üzerinde onlarca GB ekstra `.npy` yazar. **`False` zorunludur.** |
| **`amp`** | `True`, `False` | **`True`** | RTX 3050 (`CC 8.6`) Tensor Core FP16/BF16 karma hassasiyeti VRAM'i yaklaşık yarıya indirir ve hızı artırır. |
| **`optimizer`** | `AdamW`, `SGD` | **`AdamW`** | Küçük effective batch ve ince ayar (fine-tuning) senaryosunda adaptif adım büyüklüğü SGD'ye göre daha kararlı yakınsama sağlar; `lr0` ile kolay kontrol edilir. |
| **`lr0` & `lrf`** | `1e-3`, `5e-4`, `1e-4` | **`lr0=5e-4`**, `lrf=0.05` (`cos_lr=True`) | Baseline ilk 3 sınıfın (`0.6401 AP@50`) ağırlıklarını bozmamak (catastrophic forgetting'i önlemek) için standart `1e-2` yerine düşük fine-tuning LR gerekir. |
| **`weight_decay`** | `5e-4`, `1e-4` | **`5e-4`** | Küçük batch fine-tuning'de aşırı uyumu (overfitting) sınırlamak için standart düzenlileştirme. |
| **`warmup_epochs`** | `1`, `3`, `5` | **`3.0`** | Özellikle sınıf `3` başlığındaki ani gradyan sıçramalarını başlangıç epoch'larında yumuşatır. |
| **`epochs` & `patience`** | `15–25` / `5–8` | **`epochs=15`**, **`patience=5`** | Laptop GPU süresi (`1.5–3 saat` tahmin) ve 21.6k görsel ölçeği göz önüne alındığında E1 sinyalini görmek için yeterlidir. |
| **`mosaic` / `close_mosaic`** | `0.0–1.0` / `5–10` | **`mosaic=0.5`**, **`close_mosaic=5`** | Hafif mosaic `pothole` bağlamını çeşitlendirir; son 5 epoch kapatılarak gerçek asfalt ölçeğine ince ayar yapılır. `mosaic=1.0` küçük çatlakları fazla parçalayabilir. |
| **`mixup`** | `0.0`, `0.1` | **`0.0`** | İnce çatlak ve düşük kontrastlı (`dark_shadow`) çukurları saydamlıkla bulanıklaştırmamak için kapalı tutulur. |
| **`pretrained` / `freeze`** | Baseline ağırlıktan devam / `freeze=0` vs `10` | **`model=rdd2022-yolov8s.pt`**, **`freeze=0`** | Backbone dondurulsaydı (`freeze=10`), sınıf `3`'ün mevcut hatalı görsel öznitelik ayrımı üst katmanlarda yeterince düzelmeyebilirdi; düşük `lr0=5e-4` ile tam ağ (`freeze=0`) ince ayarı daha uygundur. |

---

## 8. Kontrollü Deney Planı (E1, E2, E3)

Her deney birbirinden izole çıktı dizininde (ör. `C:\RoadGuardData\runs\a6-4\e1`, `e2`, `e3` — Git ve OneDrive dışında), aynı `seed=42` ile yürütülecek ve tek seferde yalnızca bir ana hipotez ekseni değiştirilecektir.

### Deney E1 — Güvenli Başlangıç (Clean RDD2022 Baseline Fine-Tuning)

* **Amaç:** Baseline `rdd2022-yolov8s.pt` ağırlığının temiz `D00/D10/D20/D40` veri setimiz üzerinde donanım-güvenli parametrelerle fine-tuning tepkisini ölçmek; özellikle sınıf `3` (`pothole`) öğrenme kabiliyetini ve ilk 3 sınıfın kararlılığını doğrulamak.
* **Değiştirilen Parametreler:** Doğrudan baseline referansıdır (`model=models/weights/rdd2022-yolov8s.pt` üzerinden temiz `train` setinde ilk eğitim: `imgsz=512`, `batch=2` [OOM'da `1`], `amp=True`, `workers=2`, `cache=False`, `optimizer=AdamW`, `lr0=5e-4`, `lrf=0.05`, `cos_lr=True`, `weight_decay=5e-4`, `warmup_epochs=3.0`, `epochs=15`, `patience=5`, `mosaic=0.5`, `mixup=0.0`, `close_mosaic=5`, `freeze=0`, `seed=42`).
* **Sabit Tutulan Parametreler:** `train` (`21,662`), `val` (`4,641`), `internal_test` (kilitli); üretim değerlendirme kuralları (`imgsz=640`, `iou=0.45`, `conf=0.001` ve `conf=0.35`).
* **Beklenen Fayda:** Pothole sınıfının sıfıra yakın `AP@50=0.0016` seviyesinden anlamlı tespit bandına çıkması; RTX 3050 gerçek VRAM/süre profilinin ölçülmesi.
* **Risk:** `4.40x` sınıf dengesizliği nedeniyle `pothole` recall'ının yeterli seviyeye çıkamaması veya öğrenme hızının ilk 3 çatlak sınıfında hafif (`1–2` puan) düşüşe yol açması.
* **Ölçülecek Metrikler:** `val` üzerinde `mAP@50`, `mAP@50-95`, sınıf bazlı `AP@50`, `conf=0.35` `P/R/F1/TP/FP/FN`, epoch VRAM zirvesi ve epoch süresi.
* **Başarı Kriteri:** `pothole val AP@50 >= 0.25` (baseline `0.0016` -> en az `0.25`), `longitudinal/transverse/alligator` `AP@50` kaybı `<= 0.03`, OOM olmadan tamamlanma.
* **Deneyin Durdurulma Kriteri:** `batch=1` ile dahi VRAM OOM alınması, NaN/Inf loss, `5.` epoch sonunda `pothole val AP@50 < 0.05` kalması veya çatlak sınıflarından birinde `> 0.05` `AP@50` çöküşü gözlenmesi.

### Deney E2 — Pothole Odaklı İyileştirme (Dengesizlik ve Küçük/Zor Hedef Desteği)

* **Amaç:** E1 sonuçlarına dayanarak `pothole` sınıfındaki `4.40x` eğitim örneği dezavantajını ve düşük recall'ı azaltırken diğer 3 sınıfın performansını korumak ve yanlış pozitif (`FP`) artışını kontrol altında tutmak.
* **Değiştirilen Parametreler (E1'e göre tek stratejik eksen):**
  * Ham veri setini **değiştirmeden**, yalnızca `C:\RoadGuardData\RDD2022\prepared\a6_4_manifests\e2_train.txt` gibi ayrı bir yol listesiyle `train` içindeki `pothole` (`class 3`) içeren `2,015` görselin kontrollü **`2x` tekrarlı örneklenmesi** (`21,662 + 2,015 = 23,677` eğitim kaydı/epoch; sınıf oranı `4.40x -> ~2.4x` bandına iner).
  * `mosaic=0.8` ve hafif ölçek çeşitliliği (`scale=0.5`, `fliplr=0.5`, `mixup=0.0` korunur) ile `pothole` ölçek temsili artırılır; `cls` kayıp katsayısı `0.5 -> 0.75` (veya E1 FP gözlemine göre sabit `0.5`) ile yalnızca kontrollü sınıflandırma vurgusu test edilir (E1 ile farkı net ayırmak için öncelikle manifest oversampling ana değişken tutulur).
* **Sabit Tutulan Parametreler:** Başlangıç ağırlığı (`rdd2022-yolov8s.pt`), `imgsz=512`, `batch=2` (E1 ile aynı), `amp=True`, `optimizer=AdamW`, `lr0=5e-4`, `weight_decay=5e-4`, `epochs=15`, `patience=5`, `freeze=0`, `val` (`4,641`, dokunulmaz!).
* **Beklenen Fayda:** E1'e kıyasla `pothole AP@50` ve `conf=0.35 Recall` değerinde belirgin artış; genel `mAP@50`'de yukarı yönlü ivme.
* **Risk:** Pothole aşırı tahmin eğilimi nedeniyle `conf=0.35` altında `pothole FP` artışı veya `val` üzerinde erken aşırı uyum (overfitting).
* **Ölçülecek Metrikler:** E1 ile bire bir `val` karşılaştırması (`pothole AP@50`, `pothole Recall@0.35`, `pothole FP@0.35`, 3 çatlak sınıfı `AP@50`, `conf=0.35` genel `Precision/F1`).
* **Başarı Kriteri:** E1'e göre `pothole val AP@50 >= +0.05` (veya mutlak `>= 0.35–0.40+`), `conf=0.35` genel `Precision >= 0.55`, diğer 3 sınıfta baseline'a göre `<= 0.03` sapma.
* **Deneyin Durdurulma Kriteri:** `conf=0.35` altında `pothole FP` değerinin TP artışını gölgede bırakacak biçimde patlaması (`pothole Precision < 0.30` iken `val mAP@50` düşmesi), ilk 3 sınıfta `> 0.04` `AP@50` kaybı veya `patience=5` içinde gelişme olmaması.

### Deney E3 — Kontrollü Optimizasyon (Üretim Çözünürlüğü `640` veya LR İnce Ayarı)

* **Amaç:** E1 ve E2 kazanan veri/örnekleme stratejisini temel alarak, üretim çıkarım çözünürlüğü (`imgsz=640`) ile tam hizalanmanın özellikle `small` (`< %1` alan) hasarlarda ve `pothole` tespitinde sağladığı ek kazancı adil biçimde ölçmek.
* **Değiştirilen Parametreler (E1/E2 kazananına göre tek eksen):**
  * `imgsz: 512 -> 640`, VRAM sınırına göre `batch=1` *(veya E1/E2 VRAM ölçümü izin verirse `batch=2`)*, `epochs=20` (`close_mosaic=5` korunur, gerekirse E1/E2 eğitim eğrisinde platoya erken varılmışsa `lr0=3e-4` ince ayarı).
* **Sabit Tutulan Parametreler:** E1/E2'den seçilen kazanan veri manifesti, `optimizer=AdamW`, `amp=True`, `mixup=0.0`, `weight_decay=5e-4`, `freeze=0`, `seed=42`, `val` (`4,641`).
* **Beklenen Fayda:** Üretimdeki `imgsz=640` pipeline'ı ile ölçek uyumsuzluğunun ortadan kalkması; A6.3.4'te recall'ı `0.2245` ölçülen `small` sınıfı ve küçük uzak `pothole` hedeflerinde `AP@50` ve `mAP@50-95` artışı.
* **Risk:** `imgsz=640` altında epoch süresinin uzaması (`~12–22 dk/epoch` *Tahmin*), VRAM OOM riski veya `batch=1` BatchNorm gürültüsü.
* **Ölçülecek Metrikler:** E1/E2 ile aynı `val` metrik seti + `small/medium/large` boyut kırılımı (`run_baseline_a63.py` hata analizi boru hattı) + `leakage_sensitivity` `val` (`4,221`) skoru.
* **Başarı Kriteri:** En iyi önceki deney (E1 veya E2) üzerine `val mAP@50` veya `mAP@50-95` iyileşmesi, `pothole AP@50 >= 0.40+`, 3 çatlak sınıfı ortalaması `>= 0.61`.
* **Deneyin Durdurulma Kriteri:** `imgsz=640, batch=1` ile dahi VRAM OOM yaşanması, epoch süresinin donanım açısından sürdürülemez olması (`> 30 dk/epoch`) veya 8 epoch sonunda önceki kazanan deneyin `val mAP@50` skoruna yaklaşamaması.

---

## 9. Değerlendirme Protokolü

A6.4 boyunca aşağıdaki 7 kural istisnasız uygulanacaktır:

1. **Yalnızca `train` Eğitimi:** Tüm ağırlık güncellemeleri (`E1`, `E2`, `E3`) yalnızca `images/train` (`21,662` görsel) üzerinde yapılacaktır.
2. **`validation` Odaklı Model Seçimi:** Hiperparametre ayarı, erken durdurma ve E1/E2/E3 kıyaslaması yalnızca `images/val` (`4,641` görsel) üzerinden yürütülecektir.
3. **`internal_test` İzolasyonu:** `images/internal_test` (`4,641` görsel) eğitim, oversampling, erken durdurma veya hiperparametre seçiminde **kesinlikle kullanılmayacaktır**.
4. **Tek Seferlik Nihai Test:** Tüm deneyler tamamlanıp tek bir kazanan aday seçildikten sonra `internal_test` yalnızca son doğrulama için bir kez çalıştırılacaktır.
5. **Özdeş Değerlendirme Koşulları:** Baseline ve tüm A6.4 adayları `imgsz=640`, `iou=0.45` (NMS) ayarlarıyla değerlendirilecektir.
6. **Çift Eşik Raporlaması:** Her deney için A6.3 ile bire bir uyumlu iki ayrı koşu raporlanacaktır:
   * `conf=0.001, iou=0.45` -> Resmi PR eğrisi, `mAP@50`, `mAP@50-95` ve sınıf bazlı `AP@50`.
   * `conf=0.35, iou=0.45` -> RoadGuard üretim çalışma noktası (`Precision`, `Recall`, `F1`, `TP`, `FP`, `FN`).
7. **Validator vs Predictor Ayrımı:** [baseline_consistency_audit.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_consistency_audit.md) doğrultusunda `model.val()` (`pad=0.5`, `rect=True`, `multi_label=True`, misclassification `FP+FN`) sonuçları ile `model.predict()` tabanlı hata analizi (`pad=0.0`, `multi_label=False`, misclassification ayrı sayaç) birbirinin yerine yazılmayacaktır. Ek olarak final model `leakage_sensitive` alt kümelerde (`val 4,221`, `internal_test 4,169`) de doğrulanacaktır.

---

## 10. Başarı ve Durdurma Kriterleri (Çok Sınıflı Koruma Kuralları)

| Ölçüt (`validation`, `imgsz=640`, `iou=0.45`) | A6.3 Baseline | A6.4 Kabul Edilebilir Minimum Hedef | İdeal Hedef | Kırmızı Çizgi (Durdurma / Reddetme) |
|---|---:|---:|---:|---|
| **`pothole AP@50` (`conf=0.001`)** | `0.0016` | **`>= 0.30`** | `>= 0.45` | `5.` epoch sonrası `< 0.05` veya final `< 0.20` |
| **`pothole Recall` (`conf=0.35`)** | `0.0062` | **`>= 0.25`** | `>= 0.40` | `< 0.15` |
| **`longitudinal_crack AP@50`** | `0.6059` | `>= 0.576` *(kayıp `<= 0.03`)* | `>= 0.60` | `< 0.556` *(kayıp `> 0.05`)* |
| **`transverse_crack AP@50`** | `0.6214` | `>= 0.591` *(kayıp `<= 0.03`)* | `>= 0.62` | `< 0.571` *(kayıp `> 0.05`)* |
| **`alligator_crack AP@50`** | `0.6929` | `>= 0.663` *(kayıp `<= 0.03`)* | `>= 0.69` | `< 0.643` *(kayıp `> 0.05`)* |
| **Genel `mAP@50` (`conf=0.001`)** | `0.4804` | **`>= 0.54`** | `>= 0.58+` | Baseline (`0.4804`) altına düşmesi |
| **Üretim `Precision` (`conf=0.35`)** | `0.5889` | **`>= 0.55`** | `>= 0.60+` | `< 0.48` (aşırı FP patlaması) |

---

## 11. Riskler, Belirsizlikler ve Önlemler

| Risk / Belirsizlik | Etki | Önlem / Doğrulama Yolu |
|---|---|---|
| **4 GB VRAM OOM (`3,290.2 MB` boş) & `6.80 GB` boş RAM** | Eğitim çökmesi | `cache=False`, `amp=True`, `imgsz=512`, `batch=2` (yedek `1`), `workers=2` (yedek `0`). A6.4.2 başında 100-batch / 1-epoch smoke test ile gerçek VRAM ölçümü. |
| **Ölçülmemiş gerçek eğitim hızı ve VRAM** | Süre/bellek belirsizliği | Bu rapordaki tüm VRAM/süre değerleri açıkça *Tahmin* olarak işaretlenmiştir; karar öncesi kısa ölçüm koşusu yapılacaktır. |
| **Laptop GPU termal kısılması ve elektrik kesintisi** | Uzun koşunun kaybedilmesi | `save_period=1`, her epoch sonunda diskten devam (`resume`) desteği ve çıktının `C:\RoadGuardData\runs\a6-4\` altında tutulması. |
| **`Repair`/`D43`/`D44`/`D50` FP artışı riski** | Gerçek yol görüntülerinde yama/rögarların pothole sanılması | Hazırlanan veri seti (`exclude` politikası) bu etiketlere sahip görselleri içermediğinden negatif eğitim örneği barındırmaz. A6.4 sonunda kazanan modelin ham RDD2022 `unmapped` (`Repair/D43/D44/D50`) örneklerinde sınıf `3` FP oranının ayrıca test edilmesi gerekir. |
| **Catastrophic forgetting (ilk 3 sınıf gerilemesi)** | Çatlak tespitinin bozulması | Düşük `lr0=5e-4`, `warmup_epochs=3`, `cos_lr=True` ve Bölüm 10'daki `<= 0.03` sınıf-bazlı koruma kuralı. |
| **Yukarı akış checkpoint gizemi** | `DetectionBench` kaynaklı ağırlık yanlılığı | E1/E2 beklenen `pothole` sıçramasını veremezse (durum düşük olasılıklı olsa da), ek kontrollü deney olarak resmi `yolov8s.pt` (COCO) başlangıcıyla temiz RDD2022 karşılaştırması kullanıcı onayına sunulabilir. |

---

## 12. A6.4.2 İçin Önerilen Sonraki Adımlar (Onay Beklenmektedir)

Bu rapor salt-okunur planlama aşamasını tamamlar. Kullanıcı onayı verildiğinde A6.4.2 kapsamında önerilen güvenli sıralama şudur:

1. **Donanım Smoke Testi (1–2 dakika):** `rdd2022-yolov8s.pt` ile `imgsz=512, batch=2` ve `batch=1` ayarlarında 1 kısa epoch / alt-küme denemesi yaparak **gerçek tepe VRAM (`MB`) ve epoch süresini** ölçmek (mevcut tahminleri gerçek ölçümlerle güncellemek).
2. **Tekrarlanabilir Eğitim CLI ve Testleri:** Üretim ağırlığına (`models/weights/rdd2022-yolov8s.pt`) ve veri setine hiç dokunmadan, çıktılarını `C:\RoadGuardData\runs\a6-4\` altına yazan `scripts/model_evaluation/` eğitim runner'ı ve birim testlerini yazmak.
3. **Adım Adım Kontrollü Koşu:** Önce **E1**'i çalıştırıp `val` raporunu sunmak -> onayla **E2** ve **E3**'ü değerlendirmek -> yalnızca final model seçildiğinde **`internal_test`** kilidini açmak.
