# RoadGuard — A6.5 Çukur (D40) Başarısızlığının Kök Nedeni ve Çözüm Stratejisi

**Tarih:** 2026-12-02
**Durum:** Strateji onaylandı ve uygulanıyor (E2 değerlendirmesi ve P1 uzman model eğitimi zincirde).

## 1. Sorun

Üretim ağırlığı `rdd2022-yolov8s.pt` (dronefreak/DetectionBench), bizim temiz RDD2022 doğrulama kümemizde çukur için **AP@50 = 0.0016** üretiyor (A6.3). Aynı yayıncının model kartı ise aynı model için çukur **mAP@50 = 73.77** raporluyor ([model kartı](https://huggingface.co/dronefreak/rdd2022-yolov8s)).

## 2. Kök neden (kanıt düzeyiyle)

| Kanıt | Kaynak | Düzey |
|---|---|---|
| Model sınıf 3'ü Japonya görsellerinde D43 (yaya geçidi silikliği), D44 (şerit silikliği), D50 (rögar) ve Repair nesnelerinde %60–93 güvenle üretiyor | A6.3 / A6.4.1 ölçümü | Doğrudan ölçüldü |
| Gerçek D40 çukurlarında sınıf 3 neredeyse hiç üretilmiyor (TP 5 / 812) | A6.3 | Doğrudan ölçüldü |
| Bizim hazırlanmış etiketlerimiz %100 tutarlı (30.944 görsel, 5.319/5.319 D40) | A6.4.1 çapraz doğrulama | Doğrudan ölçüldü |
| Checkpoint `cls_remap=True`; model kartı "diğer" kodları attığını söylüyor ama kod→sınıf eşlemesini vermiyor | Checkpoint metadata, model kartı | Doğrudan okundu |
| Yayıncının 73.77 değeri, D4x/D50 kodlarının "çukur" olarak birleştirildiği kendi bölmesinde ölçülmüş olabilir (Japonya'da D44/D50 çok sık ve kolay) | Çıkarım | **Hipotez** (dönüştürme betiği görülmeden kesinleşmez) |
| Temiz D40 ile 15 epoch ince ayar (E1) çukur AP@50'yi 0.0016 → **0.307** taşıdı | A6.4.4 | Doğrudan ölçüldü |

**Sonuç:** Sorun modelin kapasitesinde veya bizim verimizde değil, üçüncü taraf ağırlığın sınıf 3 anlamında. Aynı yayıncının diğer modelleri (YOLO26, YOLOv8m, RF-DETR) aynı veri hattından geldiği için çözüm değildir.

## 3. Değerlendirilen alternatifler

| Seçenek | Karar | Gerekçe |
|---|---|---|
| Aynı yayıncının diğer modelleri | Reddedildi | Aynı etiket hattı; AGPL-3.0 |
| Sıfır-örnek VLM (YOLO-World, Grounding DINO) | Birincil değil | Yol hasarında sınırlı başarı raporlanıyor; 3050'de gerçek zamanlı değil |
| Ticari hizmetler (Blyncsy, Cyvl, Vaisala RoadAI) | Reddedildi | Veri toplama hizmeti modeli; görüntü dışarı çıkar; "kendi modelimiz" hedefini karşılamaz |
| Pothole440 | Ertelendi | Yalnız segmentasyon maskesi; README ticari kullanım/dağıtım yasağı, LICENSE dosyası MIT (çelişkili) |
| Roboflow / Kaggle açık çukur setleri (CC BY 4.0, ODbL) | Sonraki adım | Hesap/API anahtarı gerekir; lisans atfı zorunlu |
| **Sınıf bazlı fusion + uzman çukur modeli** | **Seçildi** | Çatlaklarda baseline güçlü (0.61–0.69); çukur için temiz D40 ile tek sınıf uzman model |
| Sınıfa özel güven eşiği | Seçildi | Eğitimsiz, doğrulama kümesinde ölçülerek |
| Bulut GPU ile büyük model / 640 px uzun eğitim | Seçildi (kullanıcı hesabı bekleniyor) | En büyük beklenen kazanç |

## 4. Uygulanan altyapı

- `vision/roadguard_vision/detectors/fusion.py`: her sınıfın yalnızca güvenilen üyeden alındığı, üye başına `min_confidence`, ad alanlı track ID ve tek sınıf indeks uzayı.
- `VISION_FUSION_CONFIG_PATH`: worker'ı fusion ile çalıştırır; Model ve Sistem ekranı üyeleri ve SHA256 doğrulamasını gösterir.
- `vision/configs/fusion_interim_e1.yaml`: **ara çözüm** — çatlaklar baseline, çukur E1 (gerçek ağırlıklarla duman testi geçti).
- `scripts/training/build_pothole_specialist.py`: tek sınıf D40 veri seti (train: 2.015 çukur görseli + 3.022 zor negatif; val/internal_test: tam bölmeler).
- `scripts/training/configs/rdd2022_pothole_specialist.yaml`: P1 eğitimi (640 px, 30 epoch).
- `scripts/model_evaluation/tune_class_thresholds.py`: yalnız `val` üzerinde sınıf başına F1-optimal eşik.

## 5. Seçim protokolü

1. E2, P1 (fusion içinde) ve ara çözüm **aynı** `model.val()` protokolüyle (val, imgsz 640, iou 0.45, conf 0.001 ve 0.35) karşılaştırılır (`run_val_compare.py`).
2. Çatlak sınıflarında baseline'a göre kayıp ≤ 0.04 AP@50 şartı korunur.
3. Kazanan için sınıf eşikleri `val` üzerinde ayarlanır.
4. Yalnızca seçilen nihai yapılandırma `internal_test` üzerinde **bir kez** (`--final`) ölçülür ve raporlanır.
