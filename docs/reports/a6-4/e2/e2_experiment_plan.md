# RoadGuard — A6.4.7 E2 Kontrollü Fine-Tuning Deney Planı

**Tarih:** `2026-12-02`
**Durum:** Planlama ve Deney Tasarımı (**bu aşamada eğitim başlatılmamıştır**, mevcut ağırlıklara/veri setine dokunulmamış ve `git commit` yapılmamıştır)
**Referans Raporlar:** [a6-4-1-training-strategy.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-4/a6-4-1-training-strategy.md) · [e1_r2_training_report.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-4/e1/e1_r2_training_report.md) · [e1_r2_baseline_comparison.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-4/e1/e1_r2_baseline_comparison.md) · [e1_r2_hardware_metrics.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-4/e1/e1_r2_hardware_metrics.md)

---

## 1. E1 Sonuçlarının Özeti ve Başarısızlık / Gerileme Analizi

### 1.1 Ölçülen E1 r2 vs A6.3 Baseline Sonuçları (`validation`, `imgsz=640, iou=0.45`)

| Ölçüt | A6.3 Baseline | **E1 r2 (`best.pt`)** | Değişim (`E1 r2 - Baseline`) | Değerlendirme |
|---|---:|---:|---:|---|
| **Genel `mAP@50` (`conf=0.001`)** | `0.4804` | `0.4675` | `-0.0129` | Çatlak düşüşü `pothole` kazancını dengeledi |
| **Genel `mAP@50-95` (`conf=0.001`)** | `0.2536` | `0.2106` | `-0.0430` | İnce kutu hizalaması (`512 -> 640`) geriledi |
| **Üretim `P / R / F1` (`conf=0.35`)** | `0.5889 / 0.3703 / 0.4547` | `0.6918 / 0.3190 / 0.4367` | `+0.1029 / -0.0513 / -0.0180` | Keskinlik arttı; duyarlılık (`TP: 2,944 -> 2,379`) düştü |
| **`longitudinal_crack` (`0`) `AP@50`** | `0.6059` | `0.5271` | **`-0.0788`** | A6.4.1 `<= 0.03` koruma sınırını aştı |
| **`transverse_crack` (`1`) `AP@50`** | `0.6214` | `0.5300` | **`-0.0914`** | A6.4.1 `<= 0.03` koruma sınırını aştı |
| **`alligator_crack` (`2`) `AP@50`** | `0.6929` | `0.5059` | **`-0.1870`** | En ağır gerileme (ağ doku öznitelikleri bozuldu) |
| **`pothole` (`3`) `AP@50` (`conf=0.001`)** | `0.0016` | **`0.3070`** | **`+0.3054`** | Güçlü sıçrama (`Recall@0.001`: `0.0062 -> 0.2931`) |
| **`pothole` (`3`) @ Üretim (`conf=0.35`)** | `P=0.0282`, `R=0.0062` (`TP=5, FP=172`) | **`P=0.6552`, `R=0.1638`** (`TP=133, FP=70`) | `P:+0.6270, R:+0.1576` (`FP:-102`) | Çok temiz FP kontrolü; ancak **Recall hâlâ düşük** |

### 1.2 E1'deki Gerilemenin ve Düşük Pothole Recall'ının Kök Nedenleri

1. **Backbone'da Catastrophic Forgetting (`freeze=0` + `lr0=0.0005`):**
   * E1'de tüm katmanlar (`freeze=0`) açık bırakıldığı için, başlangıçta sınıf `3` çıktısı `D40` ile uyumsuz olan ağırlıkların ürettiği yüksek ilk epoch sınıflandırma kaybı (`Epoch 1 train/cls_loss = 2.3963`) doğrudan backbone (`layers 0..9`) öznitelik haritalarını bozmuştur. Bunun kanıtı, `val mAP@50(512)` skorunun Epoch 1'de `0.3597`'ye çökmesi ve 15 epoch sonunda bile `alligator_crack` (`-0.1870`) dahil 3 çatlak sınıfının tam geri dönemesidir.
2. **Sınıf Dengesizliği (`4.40x`) Nedeniyle Muhafazakâr Pothole Güveni:**
   * `train` (`21,662` görsel) içinde `pothole` kutuları toplam kutuların yalnızca `%11.46`'sını (`3,669 / 32,004`) ve görsellerin **`%9.30`'unu (`2,015 / 21,662`)** oluşturmaktadır (`longitudinal_crack` `4.40x` daha sıktır). E1, `pothole`'ı ayırt etmeyi öğrenmiş (`conf=0.35` Precision `0.6552`, `conf=0.001` TP `596/812`) olsa da azınlık sınıf sinyali zayıf kaldığından kutuların çoğu `0.35` güven eşiğinin altında kalmaktadır (`TP@0.35 = 133 / 812`, `Recall@0.35 = 0.1638`).
3. **Eğitim vs Değerlendirme Çözünürlüğü (`imgsz=512` vs `640`):**
   * E1 `512` çözünürlükte eğitilip `640` çözünürlükte test edildi; A6.3.4'te recall'ı en düşük grubun `small` (`< %1` alan) olduğu gösterilmişti. Ancak E2'de hem çözünürlüğü hem backbone/örnekleme ayarını aynı anda değiştirmek hangi değişikliğin işe yaradığını gizleyeceği için **`imgsz=640` yükseltmesi kontrollü biçimde E3'e ayrılmıştır**.
4. **Doyumsuz Bitiş (`best_epoch=15`):**
   * E1 eğitim eğrisi `Epoch 1 -> 15` boyunca sürekli yükselmiş (`0.3597 -> 0.4406 @ 512`), tam doyum noktasına ulaşmadan `15.` epoch'ta sonlanmıştır. Backbone dondurulduğunda (`freeze=10`), ağın yalnızca Neck+Head katmanlarını uyumlandırması gerekeceği için `15` epoch çok daha hızlı toparlanma sağlayacaktır *(hipotez; E2'de test edilecektir)*.

---

## 2. E2 Teknik Stratejisi (`E2_pothole_backbone_freeze`)

E2 deneyinin ana prensibi **"çatlak öznitelik tabanını dondurarak koru, sınıf `3` dengesizliğini veri katmanında iyileştir, tek seferde sadece hedefli parametreleri değiştir"** yaklaşımıdır:

1. **Başlangıç Ağırlığı Seçimi (`E1 best.pt` yerine Baseline `rdd2022-yolov8s.pt`):**
   * `E1 best.pt` kullanılırsa çatlak sınıfları zaten `-0.079` ila `-0.187` kaybetmiş bir backbone üzerinden devam edilmiş olur. Orijinal `models/weights/rdd2022-yolov8s.pt` (SHA256: `94945fc...`) güçlü ve bozulmamış çatlak backbone özniteliklerini (`0.606–0.693 AP@50`) koruduğu için E2 mutlaka **baseline checkpoint** üzerinden başlatılmalıdır.
2. **Sadece 3 Kontrollü Değişiklik (Diğer Tüm Parametreler E1 ile Bire Bir Sabit):**
   * **Değişiklik 1 — Backbone Dondurma (`freeze: 0 -> 10`):** YOLOv8s omurga katmanları (`0..9` — `Conv/C2f/SPPF`) ve `.dfl` dondurulur; Neck (`10..21`) + Detection Head (`22`) eğitilebilir bırakılır.
   * **Değişiklik 2 — Daha Düşük Öğrenme Oranı (`lr0: 0.0005 -> 0.00025`):** Eğitilebilir Neck ve Head katmanlarındaki çatlak dallarında ani ağırlık kaymasını önlemek için `lr0` yarıya indirilir.
   * **Değişiklik 3 — İzole `train` Manifesti ile Kontrollü `2x` Pothole Oversampling:** Ham veri setine (`C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo`) ve `val` / `internal_test` split'lerine **kesinlikle dokunulmadan**, yalnızca `train` içindeki `pothole` içeren `2,015` görselin yolunu iki kez listeleyen ayrı bir `train` manifest dosyası oluşturulur (`21,662 + 2,015 = 23,677` train kaydı/epoch -> `pothole` içeren kayıt payı `%9.30 -> %17.02`; kutu dengesizliği `4.40x -> ~2.4x` bandına iner).

> [!NOTE]
> **Altyapı Hazırlığı Notu (A6.4.8 İçin — Henüz Uygulanmadı):** Mevcut [train_rdd2022.py](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/scripts/training/train_rdd2022.py) yalnızca tek satırlı `resolved_dataset.yaml` üretmektedir. Kullanıcı onayı sonrası E2 çalıştırılmadan önce: (a) `C:\RoadGuardData\RDD2022\prepared\a6_4_manifests\e2_train_2x_pothole.txt` manifestini üreten ve tüm yolların yalnızca `images/train` içinden geldiğini doğrulayan küçük bir destek, (b) ayrı `scripts/training/configs/rdd2022_yolov8s_e2.yaml` yapılandırması eklenecektir. E1 kodu ve `rdd2022_yolov8s.yaml` bozulmayacaktır.

---

## 3. Önerilen Tüm E2 Eğitim Parametreleri (E1 vs E2 Karşılaştırması)

| Parametre | E1 r2 (`rdd2022_yolov8s.yaml`) | **E2 Önerisi (`E2_pothole_backbone_freeze`)** | Değişti mi? |
|---|---|---|---|
| **`model_checkpoint`** | `models/weights/rdd2022-yolov8s.pt` | `models/weights/rdd2022-yolov8s.pt` | Hayır (sabit) |
| **`train` Veri Kaynağı** | `images/train` (`21,662`) | **`e2_train_2x_pothole.txt`** (`23,677` — yalnız `train` içi `2x` pothole) | **Evet (`2x` oversampling)** |
| **`val` Veri Kaynağı** | `images/val` (`4,641`) | `images/val` (`4,641`) | Hayır (sabit) |
| **`internal_test`** | İzole / Dışlı | İzole / Dışlı | Hayır (yasaklı) |
| **`freeze`** | `0` | **`10`** (`0..9` backbone + `.dfl` dondurulur) | **Evet** |
| **`lr0`** | `0.0005` | **`0.00025`** | **Evet** |
| **`lrf` / `cos_lr`** | `0.05` / `true` | `0.05` / `true` | Hayır |
| **`optimizer` / `weight_decay`** | `AdamW` / `0.0005` | `AdamW` / `0.0005` | Hayır |
| **`warmup_epochs`** | `3.0` | `3.0` | Hayır |
| **`imgsz` / `batch`** | `512` / `2` | `512` / `2` *(OOM olursa `1` + yeni klasör)* | Hayır |
| **`workers` / `cache` / `amp`** | `2` / `false` / `true` | `2` / `false` / `true` | Hayır |
| **`epochs` / `patience`** | `15` / `5` | `15` / `5` | Hayır |
| **`mosaic` / `mixup` / `close_mosaic`** | `0.5` / `0.0` / `5` | `0.5` / `0.0` / `5` | Hayır |
| **`seed` / `deterministic`** | `42` / `true` | `42` / `true` | Hayır |
| **`project_dir` / Deney Adı** | `C:/RoadGuardData/runs/finetune` | `E2_pothole_backbone_freeze` | İzole yeni klasör |

* **Donanım & Süre Tahmini (*Tahmin — henüz ölçülmedi*):** E1'de `freeze=0` ile cihaz VRAM tepe kullanımı `2,215 MiB` (`1,751 MiB` boş pay) ve ortalama süre `15.28 dk/epoch` ölçülmüştü. E2'de `freeze=10` nedeniyle backbone gradyanları hesaplanmayacağı için VRAM kullanımının E1'den **eşit veya daha düşük (`<= 2,215 MiB`, *Tahmin*)** kalması; `%9.3` ek kayıt nedeniyle toplam sürenin ise **`~3.5–4.1 saat`** (*Tahmin*) bandında olması beklenmektedir.

---

## 4. Parametre Değişikliklerinin Gerekçeleri ve Sabit Tutma Kararları

| Karar | Teknik Gerekçe | Beklenen Etki & Risk |
|---|---|---|
| **`freeze=10` (Backbone Dondurma)** | Ultralytics `BaseTrainer` içinde `freeze=10`, ilk 10 katmanı (`model.0.`–`model.9.`, tüm backbone `Conv/C2f/SPPF`) dondurur; Neck (`10..21`) + Detect Head (`22`) eğitilir. İlk epoch'ta sınıf `3` başlığından kaynaklanan yüksek gradyanların genel yol/çatlak kenar filtrelerini bozmasını engeller. | **Fayda:** Çatlak sınıflarındaki (`-0.079` ila `-0.187`) catastrophic forgetting durdurulur. **Risk:** Backbone tamamen sabit kaldığı için eğer `D40` pothole'lar farklı düşük-seviye doku gerektiriyorsa `pothole AP@50` tavanı sınırlı kalabilir (ancak yol dokusu zaten çatlaklarla benzer olduğu için Neck+Head kapasitesi genellikle yeterlidir). |
| **`lr0: 0.0005 -> 0.00025`** | E1'de `0.0005` ile `alligator_crack` `0.187` puan kaybetti. Dondurulmamış Neck ve Head katmanlarındaki çatlak nöronlarını sarsmadan sınıf `3` başlığının kademeli hizalanması için daha yumuşak adım gerekir. | **Fayda:** Çatlak sınıflarında yüksek tutunma. **Risk:** Yakınsama bir miktar yavaşlayabilir (`patience=5` ve `epochs=15` içinde izlenecek). |
| **`2x` Pothole Oversampling (Yalnız `train` Manifesti)** | `pothole` eğitim görsellerinin yalnızca `%9.30`'unda yer aldığı için gradient güncellemelerinin `%90`'ından fazlası çatlak/arka plan odaklıdır. `2x` tekrar oranı `4.40x` dengesizliği `~2.4x` bandına yumuşatır; `3x–4x` gibi agresif kopyalamanın yol açacağı aşırı uyum ve `FP` patlamasını engeller. | **Fayda:** `pothole Recall@0.35` artışı (`0.1638 -> >=0.25`). **Risk:** Tekrarlanan görseller nedeniyle hafif `pothole FP` artışı (`conf=0.35` Precision ile izlenecek). |
| **Neden `imgsz=512`, `mosaic=0.5`, `mixup=0.0`, `epochs=15` Sabit?** | Aynı anda hem `imgsz=640` hem `freeze=10` hem oversampling değiştirilirse deney nedenselliği bozulur. Ayrıca `mosaic=0.5` -> `1.0` yapmak küçük çatlakları daha çok bölebilir; `mixup > 0` ise `dark_shadow` çukurlarını bulanıklaştırır. Çözünürlük (`512 -> 640`) adil şekilde **E3**'e bırakılmıştır. | E1 ile E2 arasındaki her fark doğrudan **"backbone freeze + LR + 2x pothole dengesi"** etkisine atfedilebilir. |

---

## 5. E2 Başarı, Kısmi Başarı ve Başarısızlık / Durdurma Kriterleri

| Ölçüt (`validation`, `imgsz=640, iou=0.45`) | Baseline | E1 r2 | **E2 Minimum Başarı Eşiği** | E2 İdeal Hedef | Durdurma / Başarısızlık Kriteri |
|---|---:|---:|---:|---:|---|
| **`pothole Recall` (`conf=0.35`)** | `0.0062` | `0.1638` | **`>= 0.25`** | `>= 0.35` | `< 0.16` (E1 gerisinde kalması) |
| **`pothole AP@50` (`conf=0.001`)** | `0.0016` | `0.3070` | **`>= 0.33`** | `>= 0.40` | Epoch 5 sonrası `< 0.05` veya final `< 0.25` |
| **`pothole Precision` (`conf=0.35`)** | `0.0282` | `0.6552` | **`>= 0.50`** | `>= 0.60` | `< 0.35` (`pothole FP` patlaması) |
| **3 Çatlak Sınıfı `AP@50` Kaybı (vs Baseline)** | referans (`0.6401` ort.) | `-0.0788 / -0.0914 / -0.1870` | **Her birinde kayıp `<= 0.04`** *(ort. `>= 0.60`)* | Her birinde `<= 0.025` | Herhangi bir çatlak sınıfında `> 0.08` kayıp sürmesi |
| **Genel `mAP@50` (`conf=0.001`)** | `0.4804` | `0.4675` | **`>= 0.52`** | `>= 0.56` | E1'in (`0.4675`) altında kalması |
| **Genel `mAP@50-95` (`conf=0.001`)** | `0.2536` | `0.2106` | **`>= 0.24`** | `>= 0.27` | E1 (`0.2106`) altına düşmesi |
| **Üretim `Precision` (`conf=0.35`)** | `0.5889` | `0.6918` | **`>= 0.58`** | `>= 0.62` | `< 0.50` (aşırı FP artışı) |

* **Eğitim İçi Durdurma Kuralları:** CUDA OOM (yalnızca `batch=1` ile ayrı yeni klasörde kurtarma kuralı geçerli), NaN/Inf kayıp, Windows DataLoader crash veya 5. epoch sonunda `pothole` öğreniminin başlamaması (`AP@50 < 0.05`).

---

## 6. E2 Sonunda Uygulanacak Değerlendirme Yöntemi

E2 eğitimi tamamlandığında (kullanıcı onayıyla koşulacak sonraki aşamada) adil kıyaslama için A6.3 ve E1 ile **bire bir özdeş** protokol uygulanacaktır:

1. **Veri İzolasyonu:** Değerlendirme yalnızca `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\images\val` (`4,641` görsel, `6,931` GT kutu) üzerinde yapılacaktır. `internal_test` (`4,641`) kesinlikle kullanılmayacaktır.
2. **İki Eşikli Standart `model.val()` Koşusu (`imgsz=640, iou=0.45, batch=8, plots=True`):**
   * **Ana Rejim (`conf=0.001`):** Genel `P`, `R`, `F1`, `mAP@50`, `mAP@50-95` ve 4 sınıf için `AP@50`, `AP@50-95`.
   * **Üretim Rejimi (`conf=0.35`):** Genel ve sınıf bazlı `Precision`, `Recall`, `F1`, `TP`, `FP`, `FN` (özellikle `pothole FP` kontrolü).
3. **A6.3.6 Tutarlılık Kuralı:** `model.val()` sonuçları yalnızca Baseline ve E1 r2'nin `model.val()` sonuçlarıyla karşılaştırılacak; farklı ön-işleme/NMS kullanan `model.predict()` analizleriyle karıştırılmayacaktır ([baseline_consistency_audit.md](file:///c:/Users/ASUS/OneDrive/Masa%C3%BCst%C3%BC/goruntuProje2/docs/reports/a6-3/baseline_consistency_audit.md)).
4. **Çıktı Raporlama:** Tüm E2 sonuçları `docs/reports/a6-4/e2/` altında Baseline vs E1 vs E2 üçlü karşılaştırma tablolarıyla raporlanacak ve E3 kararı için kullanıcı onayına sunulacaktır.
