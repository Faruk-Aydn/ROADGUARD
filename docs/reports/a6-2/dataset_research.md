# RoadGuard — A6.2 RDD2022 Veri Seti Araştırması ve Hazırlama Planı

## 1. Depoda Mevcut Veri Durumu

* `data/samples/` altında yalnızca `rdd2022_showcase.jpg` (566,370 bayt) ve `.gitkeep` bulunmaktadır.
* `data/datasets/` altında (`.gitignore` ile korunan) yalnızca `.gitkeep` vardır; etiketli `RDD2022` `train`/`val`/`test` veri seti ve `data.yaml` henüz depoda bulunmamaktadır.
* `training/` altında yalnızca araştırma notlarını içeren `training/README.md` mevcuttur; eğitim verisi yoktur.
* Mevcut üretim ağırlığı `models/weights/rdd2022-yolov8s.pt` (`21.48 MB`, `22,521,194` bayt, SHA256 `94945fc2d4fe22f6c846109030e90411d342fafd86e63c7ac0aa396e364dfc55`) harici `RDD2022/yolo_dataset/data.yaml` üzerinden eğitilmiştir; A6.1 değerlendirme raporunda görüldüğü üzere üretim ayarları `imgsz=640`, `conf=0.35`, `iou=0.45` olarak sabitlenmiştir.

## 2. Resmî RDD2022 Kaynağı ve Lisans Koşulları

| Özellik | Doğrulanmış Değer | Kaynak / Not |
|---|---|---|
| **Veri Seti Adı** | **RDD2022** (*Road Damage Dataset 2022* — IEEE BigData CRDDC'2022) | Arya, Maeda, Sekimoto vd. |
| **Resmî Kod Deposu** | `https://github.com/sekilab/RoadDamageDetector` | University of Tokyo, Sekimoto Laboratory |
| **Resmî Arşiv / DOI** | Figshare DOI `10.6084/m9.figshare.21431547` (`figshare.com`) | Tam paket veya ülke bazlı zip arşivleri |
| **Resmî Veri Seti Lisansı** | **Creative Commons Attribution 4.0 International (CC BY 4.0)** | Resmî Figshare kaydında doğrulanmıştır; atıf şartıyla ticari kullanıma izin verir |
| **Üçüncü Taraf Ayna Notu** | Bazı aynalar (ör. Kaggle / DatasetNinja) `CC BY-SA 4.0` göstermektedir | Lisans belirsizliğini önlemek için **yalnızca resmî Figshare DOI kaydı** kullanılmalıdır |
| **Model / Çalışma Zamanı Lisansı** | `ultralytics==8.4.223` ve `dronefreak/rdd2022-yolov8s`: **AGPL-3.0** | `docs/licenses.md` — veri seti `CC BY 4.0` olsa da ticari SaaS dağıtımında YOLOv8 yazılım/ağırlık lisansı ayrı değerlendirilmelidir |

## 3. Veri Hacmi, Bölümler (Splits) ve Depolama İhtiyacı

* **İndirme Boyutu (Figshare Arşivi):** Yaklaşık **12.36 GB** (tam arşiv veya ülke alt arşivleri halinde).
* **Önerilen Boş Disk Alanı:** **35–45 GB** (sıkıştırılmış arşivler + açılmış VOC XML görselleri + dönüştürülmüş YOLO kopyası/etiketleri + eğitim çıktıları için). Büyük boyut nedeniyle A6.2 aşamasında otomatik indirme yapılmamıştır.
* **Toplam Görsel Sayısı:** **47,420** yol görseli (6 ülke, 7 alt küme).
* **Resmî Bölümleme:**
  * **Train (Kamuya Açık Etiketli):** **38,385** `.jpg` görsel + **PASCAL VOC XML** (`.xml`) etiketleri (**55,007** ana hasar örneği).
  * **Test (Kör Challenge Testi):** **9,035** yalnızca `.jpg` görsel (kamuya açık etiket dosyası **yoktur**; doğrulama veya yerel test metriği için kullanılamaz).
* **YOLO Format Durumu:** Resmî RDD2022 arşivi **YOLO formatına hazır değildir**; PASCAL VOC XML formatındadır ve koordinat dönüşümü gerektirir.

### Ülke Bazlı Eğitim Kümesi Dağılımı (`train`, 38,385 Görsel)

| Ülke / Alt Küme | Görsel Sayısı | Toplam Ana Etiket |
|---|---:|---:|
| Japan | 10,506 | 16,470 |
| India | 7,706 | 6,831 |
| Czech Republic | 2,829 | 1,745 |
| Norway | 8,161 | 11,229 |
| United States | 4,805 | 11,014 |
| China Motorbike (`China_M`) | 1,977 | 4,650 |
| China Drone (`China_D`) | 2,401 | 3,068 |
| **Toplam (Etiketli Train)** | **38,385** | **55,007** |

### Ana Sınıf Dağılımı ve Dengesizlik (Etiketli Train)

| RDD2022 Kodu | RoadGuard ID | RoadGuard Sınıf Adı | Örnek Sayısı (Box) | Pay (%) |
|---|---:|---|---:|---:|
| `D00` | `0` | `longitudinal_crack` | 26,016 | %47.30 |
| `D10` | `1` | `transverse_crack` | 11,830 | %21.51 |
| `D20` | `2` | `alligator_crack` | 10,617 | %19.30 |
| `D40` | `3` | `pothole` | 6,544 | %11.90 |

* **Sınıf Dengesizliği:** `D00` / `D40` kutu oranı **3.98x**'tir (`26,016 / 6,544`). Mevcut modelde `pothole` kaçırılmasının temel veri kaynaklı nedenlerinden biri, `pothole` örneklerinin toplamın yalnızca **%11.90**'ını oluşturmasıdır.

## 4. RoadGuard Sınıf Eşleştirme ve Dönüşüm Kuralları

RoadGuard'ın mevcut `PipelineConfig` ve `models/weights/rdd2022-yolov8s.pt` sınıf sırası sabittir ve korunmalıdır:

```yaml
names:
  0: longitudinal_crack
  1: transverse_crack
  2: alligator_crack
  3: pothole
```

* **Açık Eşleştirme Kuralı:** `D00 -> 0`, `D10 -> 1`, `D20 -> 2`, `D40 -> 3`.
* **Sessiz Yeniden Yorumlama Yasağı:** Bazı ülke/alt kümelerde görülebilen ek etiketler (`D43`, `D44`, `D50`, `Repair` vb.) sessizce `0..3` sınıflarından birine eşlenmez; `prepare_rdd2022.py` bu etiketleri `unmapped_classes_logged` altında sayısal olarak loglayıp dışarıda bırakır.
* **Kör Test Ayrımı:** Resmî arşivin etiketsiz `test/` klasörleri dönüştürme sürecinde otomatik atlanır. Etiketli 38,385 görselden **SHA256 tekilleştirme** sonrasında **%70 train / %15 val / %15 test** (tohum `seed=42`) olacak şekilde ülke + en nadir sınıf (`pothole` öncelikli) katmanlı bölümleme yapılır.
* **Test Seti İzolasyonu:** Üretilen yerel `test` split'i eğitim sırasında ve `confidence_threshold` optimizasyonunda kesinlikle kullanılmaz; yalnızca final karşılaştırmada bir kez değerlendirilir.

## 5. Tekrarlanabilir Yerel Hazırlık ve Denetim Akışı

Veri seti Figshare'den (`10.6084/m9.figshare.21431547`) indirilip yerel bir geçici dizine (ör. `C:\datasets\rdd2022_raw`) açıldıktan sonra izlenecek adımlar:

```powershell
# 1) VOC XML -> RoadGuard YOLO formatına dönüşüm ve sızıntısız train/val/test bölümlemesi
.\.venv\Scripts\python.exe -m scripts.model_evaluation.prepare_rdd2022 `
  --source C:\datasets\rdd2022_raw `
  --output data\datasets\rdd2022_yolo

# 2) Bütünlük, bozuk görsel/etiket ve SHA256 sızıntı denetimi
.\.venv\Scripts\python.exe -m scripts.model_evaluation.run_dataset_audit `
  --data data\datasets\rdd2022_yolo\data.yaml `
  --output-dir docs\reports\a6-2

# 3) Mevcut modelin (A6.1 değerlendirme paketiyle) gerçek mAP50, Recall ve Pothole baz ölçümü
.\.venv\Scripts\python.exe -m scripts.model_evaluation.run_evaluation `
  --data data\datasets\rdd2022_yolo\data.yaml `
  --output-dir docs\reports\a6-2
```
