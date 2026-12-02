# RoadGuard — A6.3.6 Baseline Raporlarının Tutarlılık ve Kanıt Denetimi

**Denetim Türü:** Salt-okunur tutarlılık, metrik tanımı ve kanıt düzeyi denetimi
**Denetlenen Ağırlık:** `models/weights/rdd2022-yolov8s.pt` (değiştirilmedi; SHA256: `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55`)
**Denetlenen Çıktılar:**
* [baseline_evaluation.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_evaluation.md)
* [error_analysis.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_analysis.md)
* [baseline_metrics.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_metrics.json)
* [error_analysis_summary.json](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_analysis_summary.json)
* [run_baseline_a63.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/run_baseline_a63.py) ve [evaluate_model.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/evaluate_model.py)

> [!NOTE]
> Bu denetim sırasında mevcut A6.3 raporları, metrik JSON/CSV dosyaları, değerlendirme betikleri, üretim ağırlıkları, veri seti veya uygulama kodu değiştirilmemiş; model eğitimi/fine-tuning çalıştırılmamış ve `git commit` / `git push` yapılmamıştır.

---

## 1. TP / FP / FN Tutarsızlığının Kanıtlı Kök Neden Analizi

Aynı `validation` bölümü (`4,641` görsel, `6,931` ground-truth kutusu) ve aynı üretim eşiği (`conf=0.35`, `iou=0.45`, `imgsz=640`, `batch=8`) için raporlanan iki ölçüm grubu ilk bakışta farklı sayılar üretmektedir:

| Ölçüt / Bileşen | `orig_val_prod` (`model.val(conf=0.35)`) | `error_analysis_summary.json` (`model.predict(conf=0.15)` -> `>=0.35`) | Fark (`val - predict`) |
|---|---:|---:|---:|
| **Ground-Truth (GT) Kutu** | `6,931` | `6,931` | `0` |
| **Toplam Üretim Tahmini (`>=0.35`)** | `4,014` (`TP+FP`) | `3,624` (`prod_predictions`) | **`+390`** |
| **Doğru Tespit (`TP`)** | `2,944` | `2,704` | **`+240`** |
| **Yanlış Pozitif (`FP`)** | `1,070` | `853` *(+ `67` misclassification = `920`)* | `+217` *(veya `+150`)* |
| **Yanlış Sınıflandırma (`Misclassification`)** | Ayrı sayaç yok *(matris içinde `FP+FN`)* | `67` | — |
| **Kaçırılan GT (`FN @0.35`)** | `3,987` | `4,227` *(`67 + 1,168 + 2,992`)* | `-240` |
| — *Düşük güvende yakın kaçırma (`0.15–0.35`)* | Ölçülmedi | `1,168` | — |
| — *Sert kaçırma (`<0.15` bile yok)* | Ölçülmedi | `2,992` | — |

### 1.1 Cebirsel Tutarlılık Doğrulaması
Her iki yöntem de tam olarak aynı `6,931` GT kutusu üzerinde kapalı bir muhasebeye sahiptir:
* `model.val(conf=0.35)`: `2,944 (TP) + 3,987 (FN) = 6,931` GT ve `2,944 (TP) + 1,070 (FP) = 4,014` tahmin.
* `error_analysis`: `2,704 (TP) + 67 (misclassification) + 1,168 (low_conf_recovered) + 2,992 (missed_fn_even_at_low_conf) = 6,931` GT ve `2,704 (TP) + 853 (FP) + 67 (misclassification) = 3,624` üretim tahmini.
* Hata analizindeki `67` yanlış sınıflandırma, Ultralytics `ConfusionMatrix` muhasebesindeki gibi hem `FP` hem `FN` içine katıldığında (`FP_eff = 853 + 67 = 920`, `FN_eff = 67 + 1,168 + 2,992 = 4,227`), iki boru hattı arasındaki net fark `ΔTP = +240` ve `ΔFP_eff = +150` olur; toplamı `240 + 150 = +390` ile bire bir **toplam tahmin adedi farkına (`4,014 - 3,624 = +390`)** eşittir.

### 1.2 Farkın Kaynak Kodu ve Deneyle Kanıtlanmış 4 Nedeni (`ultralytics==8.4.223`)

1. **Ayrı çıkarım (inference) koşuları — aynı tahmin dosyaları kullanılmıyor:**
   * [run_baseline_a63.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/run_baseline_a63.py#L284-L299) içindeki `run_val_evaluation(...)`, `model.val(..., conf=0.35, iou=0.45, batch=8)` çağrısı yapar.
   * [run_baseline_a63.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/run_baseline_a63.py#L639-L648) içindeki `run_validation_error_analysis(...)` ise ayrı bir `model.predict(source=str(images_dir), stream=True, conf=0.15, iou=0.45, imgsz=640, batch=8)` koşusu yapar ve sonrasında `prod_conf=0.35` ile filtreler.

2. **Ön-işleme, hassasiyet (`FP16`/`FP32`) ve `multi_label` NMS farkı (`+390` tahmin farkının doğrudan kaynağı):**
   * **Ön-işleme geometrisi & precision:** `DetectionValidator.build_dataset`, `build_yolo_dataset(..., mode="val")` üzerinden **`pad=0.5`** (çevreye 16 px ek dolgu), **`rect=True`** (batch içi en-boy oranına göre dikdörtgen boyutlandırma) ve GPU üzerinde varsayılan **`half=True` (FP16)** kullanır. Buna karşın `DetectionPredictor` (`model.predict`), **`pad=0.0`** ile `LetterBox((640, 640), auto=True, stride=32)` ve varsayılan **FP32** kullanır.
   * **Kontrollü GPU doğrulaması:** `validation` kümesindeki yüksek en-boy oranlı (`4040x2035`) ilk `64` `Norway` görseli üzerinde (`rdd2022-yolov8s.pt`, `conf=0.35`, `iou=0.45`) yapılan salt-okunur testte yalnızca `LetterBox(auto=True, pad=0)` yerine `val` tipi dikdörtgen dolgulu boyutlandırmaya (`352x672`, `pad=0.5`) geçildiğinde `>=0.35` tahmin sayısı `35`'ten `31`'e (`-11.4%`) değişmiştir. Aynı anda `512x512` görsellerde yapılan kontrol de `FP32` ile `FP16` arasında sınır-güvenli kutularda (`92` vs `91` tahmin) ek fark oluştuğunu göstermiştir.
   * **`multi_label` NMS farkı:** Doğrudan `ultralytics==8.4.223` kaynak kodunda doğrulandığı üzere `DetectionValidator.postprocess`, `nms.non_max_suppression(..., multi_label=True)` çağırarak aynı kutudan `>0.35` eşiği aşan birden fazla sınıf tahmini çıkmasına izin verir; `DetectionPredictor.postprocess` ise `multi_label` argümanını geçirmediğinden varsayılan `multi_label=False` (kutu başına tek baskın sınıf) uygular.

3. **Eşleştirme önceliği ve katı `>` vs `>=` sınır farkı:**
   * Ultralytics `ConfusionMatrix.process_batch`, eşleştirmeyi **sınıftan bağımsız (class-agnostic)** tek geçişli açgözlü IoU eşleştirmesiyle ve katı **`conf > 0.35`**, **`iou > 0.50`** eşikleriyle yapar.
   * [run_baseline_a63.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/run_baseline_a63.py#L117-L200) içindeki `match_predictions_for_image(...)` ise önce **Pass 1 (aynı sınıf, güvene göre azalan sıra, `conf >= 0.35` ve `IoU >= 0.50`)**, sonra **Pass 2 (eşleşmeyenler arasında farklı sınıf / misclassification)** uygular.
   * Sonuç olarak, bir GT kutusunun hem yanlış sınıfla yüksek IoU'lu hem de doğru sınıfla daha düşük ama `>=0.50` IoU'lu tahmine sahip olduğu nadir durumlarda `ConfusionMatrix` en yüksek IoU'yu (yanlış sınıfı) eşleyebilirken `match_predictions_for_image` Pass 1 sayesinde doğru sınıfı `TP` sayar.

4. **Yanlış sınıflandırma (`misclassification`) muhasebe farkı:**
   * [evaluate_model.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/evaluate_model.py#L86-L115) içindeki `extract_confusion_counts(...)`, Ultralytics `ConfusionMatrix` üzerinde köşegen dışındaki her `matrix[pred_cls, gt_cls]` hücresini **hem tahmin edilen sınıf için `+1 FP` (`row_sums[cid] - diag[cid]`) hem gerçek sınıf için `+1 FN` (`col_sums[cid] - diag[cid]`)** olarak sayar.
   * `run_validation_error_analysis(...)` ise `67` yanlış sınıflandırmayı ayrı `misclassifications=67` kovasında raporlar; bu nedenle `fp=853` içine dahil edilmezler (ancak GT yakalanamadığı için `fn_at_prod` içinde yer alırlar).

**Denetim Kararı:** İki rapor arasında veri hatası veya çelişkili kod yoktur; fark, Ultralytics `DetectionValidator` boru hattı ile `DetectionPredictor` tabanlı özel hata analizi boru hattının ön-işleme, `multi_label` NMS ve misclassification muhasebesi farklarından kaynaklanmaktadır.

---

## 2. `pothole` (Sınıf 3) Semantiği: Kanıt Sınırı ve Kök Neden Denetimi

Ağırlık dosyası [models/weights/rdd2022-yolov8s.pt](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/models/weights/rdd2022-yolov8s.pt) içeriği `torch.load(..., weights_only=False)` ile incelenerek gömülü tüm metadata çıkarılmıştır:

| Checkpoint Metadata Alanı | Doğrulanmış Değer |
|---|---|
| **`model.names`** | `{0: 'longitudinal_crack', 1: 'transverse_crack', 2: 'alligator_crack', 3: 'pothole'}` |
| **Ultralytics Sürümü / Lisans** | `8.4.153` · `AGPL-3.0` · Eğitim tarihi: `2026-09-19T07:08:22.086707+02:00` |
| **Eğitim Git Kaynağı** | `git@github.com:dronefreak/DetectionBench.git` (`branch: main`, `commit: 687ed084d7533d84289a0d9053729ca9ac1aa72f`, mesaj: `feat: Add HRP4K dataset support`) |
| **Önemli `train_args`** | `model='yolov8s.pt'`, `data='/home/neural_debugger/Downloads/datasets/ObjectDetectionDatasets/RDD2022/yolo_dataset/data.yaml'`, `epochs=50`, `batch=16`, `imgsz=640`, `optimizer='Adam'`, `lr0=0.001`, `iou=0.7`, **`cls_remap=True`**, `mosaic=1.0`, `close_mosaic=10`, `amp=True` |
| **Kayıtlı `train_metrics`** | `precision(B)=0.65099`, `recall(B)=0.57659`, `mAP50(B)=0.6192`, `mAP50-95(B)=0.34109` |

### Kanıt Düzeyi Ayrımı

| İddia / Bulgu | Kanıt Durumu | Dayanak |
|---|---|---|
| Modelin sınıf `3` çıktısı `D40` (`pothole`) etiketlerinde başarısızdır (`val AP@50=0.0016`, `TP=5/812`; `internal_test AP@50=0.0012`, `TP=4/838`). | **Doğrudan Kanıtlanmış** | A6.3 `model.val()` sonuçları ve `error_analysis_summary.json` (`TP=4, FP=155, low_conf_near_miss=1`). |
| Model, sınıf `3` tahminlerini yüksek güvenle (`0.60–0.93`) ham RDD2022 `Repair`, `D44`, `D50` ve `D43` nesneleri üzerinde üretmektedir; gerçek `D40` görsellerinde çoğunlukla boş (`[]`) dönmektedir. | **Doğrudan Kanıtlanmış (Gözlenen Tahmin Davranışı)** | Ham RDD2022 XML etiketli görseller (`China_Drone_000023..000156`, `Japan_000001..000014`, `India_000010..000027`, `Norway_000005..000153`) üzerinde doğrudan model çıkarımı. |
| Ağırlık dış kaynaklı (`dronefreak/DetectionBench`) bir eğitimden gelmekte olup `train_args` içinde `cls_remap=True` ve harici `/home/neural_debugger/.../RDD2022/yolo_dataset/data.yaml` yolu kayıtlıdır. | **Doğrudan Kanıtlanmış (Checkpoint Metadata)** | `rdd2022-yolov8s.pt` checkpoint sözlüğü. |
| Üçüncü parti eğitimde sınıf `3`'ün kasıtlı olarak `Repair`/`D44`/`D50`/`D43` sınıflarından eşlenerek eğitildiği iddiası. | **En Güçlü Teknik Hipotez (Çıkarsama — Doğrudan Belgelenmemiş)** | `.pt` dosyası harici `data.yaml` içeriğini veya `DetectionBench` veri dönüştürme betiğini barındırmaz. Dolayısıyla bu davranışın nedeni büyük olasılıkla yukarı akış sınıf eşlemesi / etiket kayması (`cls_remap=True` bulgusuyla tutarlı) olsa da, kesin eğitim tarihi yalnızca checkpoint'ten belgesel olarak kanıtlanamaz. |

### Mevcut Raporlarda İfade Düzeyi Notu (Henüz Düzenlenmedi)
Aşağıdaki iki satırda "gözlenen tahmin davranışı" yerine kesin geçmiş eğitim eylemi ifade eden ifadeler yer almaktadır; A6.4 öncesi istenirse yalnızca bu iki ifade bilimsel kesinlik açısından yumuşatılabilir:
* [baseline_evaluation.md#L79](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_evaluation.md#L79): *"...harici ön-eğitimli checkpoint'in sınıf 3 semantik kayması (label mismatch / `Repair+D44+D50` eğitimi) yaşamasıdır."* -> Önerilen net ifade: *"sınıf 3 çıktısının fiilen `Repair/D44/D50/D43` yapıları üzerinde aktive olup gerçek `D40` çukurlarına yanıt vermemesi (büyük olasılıkla yukarı akış sınıf eşlemesi/etiket uyumsuzluğu)"*.
* [error_analysis.md#L32](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_analysis.md#L32): *"...çünkü modelin sınıf 3 nöronları gerçek `D40` çukurları yerine yamalar (`Repair/D44/D50`) için eğitilmiştir..."* -> Önerilen net ifade: *"...çünkü modelin sınıf 3 tahminleri gerçek `D40` çukurları yerine `Repair/D44/D50/D43` nesnelerinde yüksek güvenle tetiklenmektedir"*.

---

## 3. Metrik Tanımları ve `conf=0.001` vs `conf=0.35` Etkisi

`ultralytics==8.4.223` (`DetMetrics.process`, `ap_per_class`, `ConfusionMatrix.process_batch`) ve [run_baseline_a63.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/run_baseline_a63.py) içindeki gerçek hesaplama mantığı aşağıda belgelenmiştir:

| Metrik | Ultralytics / Kod Kaynağı | Tam Hesaplama Tanımı ve Eşik Davranışı |
|---|---|---|
| **`TP`, `FP`, `FN`** | `ConfusionMatrix.process_batch` + `extract_confusion_counts` | Koşunun `self.args.conf` değeri (`0.001` veya `0.35`) ve `IoU > 0.50` ile hesaplanır. `TP = diag[c]`, `FP = sum(row[c]) - diag[c]`, `FN = sum(col[c]) - diag[c]`. |
| **`Precision` (`box.mp`) & `Recall` (`box.mr`)** | `DetMetrics.process` -> `ap_per_class` | **Ham `conf=0.001` confusion matrix oranları değildir!** Ultralytics, PR eğrisi boyunca **F1 skorunu maksimize eden güven eşiğindeki (`max-F1`)** sınıf-bazlı `P` ve `R` değerlerini seçer ve sınıflar arası aritmetik ortalama (`mp`, `mr`) alır. (`orig_val_std` koşusunda `TP=5,313, FP=117,314` olmasına rağmen `P=0.5079, R=0.4497` çıkmasının nedeni budur.) |
| **`F1`** | [compute_f1](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/model_evaluation/run_baseline_a63.py#L46-L49) | Genel raporda `2 * mp * mr / (mp + mr)` ve sınıf tablosunda `2 * p_c * r_c / (p_c + r_c)` formülüyle hesaplanır. |
| **Sınıf Bazlı `AP@50` & `AP@50-95`** | `ap_per_class` / `compute_ap` | IoU=`0.50` (`AP@50`) ve 10 IoU eşiği `0.50:0.05:0.95` ortalaması (`AP@50-95`) için saklanan tüm güven eşiklerinden geçen Precision-Recall eğrisi altında kalan alan (monotonic precision zarfı ile entegrasyon). |
| **`mAP@50` & `mAP@50-95`** | `box.map50`, `box.map` | Dört sınıfın `AP` değerlerinin **ağırlıksız aritmetik ortalamasıdır** (`(0.6059 + 0.6214 + 0.6929 + 0.0016) / 4 = 0.48045`). `pothole` kutu sayısı oranından bağımsız olarak genel ortalamanın `%25` ağırlığını taşır ve `0.6401`'lik çatlak ortalamasını `0.4804`'e çeker. |

### `conf=0.001` vs `conf=0.35` Neden `mAP@50`'yi Düşürür?
`model.val(conf=0.35)` çağrıldığında, `conf < 0.35` olan tüm kutular NMS sırasında atılır. `ap_per_class`, elinde yalnızca `0.35–1.00` aralığındaki tahminler kaldığı için PR eğrisinin sağ kuyruğunu (yüksek recall bölgesini) sıfıra keser. Bu nedenle `validation` kümesinde gerçek model kapasitesi değişmediği halde `mAP@50` **`0.4804`'ten `0.3320`'ye** düşer. Dolayısıyla:
* **`conf=0.001, iou=0.45`**, standart **ranking / PR eğrisi / `mAP@50` & `mAP@50-95`** ölçütüdür.
* **`conf=0.35, iou=0.45`**, yalnızca RoadGuard üretim eşiğindeki **`Precision / Recall / F1 / TP / FP / FN`** çalışma noktasını yansıtır; buradaki `0.3320` değeri kesilmiş eğriye aittir.

---

## 4. Resmi (Canonical) Baseline ve A6.4 Öncesi Onay Önerileri

A6.4 fine-tuning öncesi ve sonrası karşılaştırmalar için tekil kanonik referans metrikleri şu şekilde sabitlenmelidir:

| Karşılaştırma Amacı | Kanonik Veri Kaynağı / Ayar | `validation` (`4,641`) | `internal_test` (`4,641`) | Not |
|---|---|---:|---:|---|
| **Ana Model Kalitesi (Eğitim Kıyaslaması)** | `model.val(conf=0.001, iou=0.45)` | `mAP@50 = 0.4804`<br>`mAP@50-95 = 0.2536`<br>`pothole AP@50 = 0.0016` | `mAP@50 = 0.4850`<br>`mAP@50-95 = 0.2548`<br>`pothole AP@50 = 0.0012` | Tüm sınıflar ve gelecek modellerle doğrudan kıyaslanabilir resmi mAP ölçütü. |
| **Üretim Çalışma Noktası** | `model.val(conf=0.35, iou=0.45)` | `P = 0.5889`, `R = 0.3703`, `F1 = 0.4547`<br>`TP=2,944 / FP=1,070 / FN=3,987` | `P = 0.5878`, `R = 0.3674`, `F1 = 0.4522`<br>`TP=2,815 / FP=1,020 / FN=3,838` | `roadguard_vision` (`conf=0.35, iou=0.45`) noktasında Ultralytics-tutarlı operasyonel takip. |
| **Hata Teşhisi / Yakın-Kaçırma** | `error_analysis_summary.json` (`predict` + `IoU>=0.50`) | `TP=2,704`, `FP=853`, `Miscls=67`<br>`LowConf=1,168`, `HardMiss=2,992` | — | Yalnızca görsel hata analizi ve boyut/yoğunluk/parlaklık alt kırılımları için tanısal referans. |

### Kullanıcı Onayı Bekleyen Opsiyonel Düzeltme Maddeleri
Denetim kapsamında mevcut dosyalar değiştirilmemiştir. Onay vermeniz halinde A6.3 commit'i öncesinde yalnızca şu küçük netleştirmeler uygulanabilir:
1. [baseline_evaluation.md#L79](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_evaluation.md#L79) ve [error_analysis.md#L32](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_analysis.md#L32) satırlarındaki `Repair/D44/D50 eğitimi` ifadesini **"gözlenen sınıf 3 aktivasyon davranışı ve olası yukarı akış sınıf eşlemesi"** şeklinde kanıt sınırına uyumlu hale getirmek.
2. [baseline_evaluation.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_evaluation.md) ve [error_analysis.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/error_analysis.md) raporlarına [baseline_consistency_audit.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_consistency_audit.md) için tek satırlık çapraz referans notu eklemek (`model.val` vs `model.predict` TP/FP/FN tanım farkını açıklayan).
3. Onay sonrası A6.3 + A6.3.6 doküman ve test çıktılarının birlikte `git commit` aşamasına alınması.
