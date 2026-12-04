# RoadGuard — A6.5 Nihai Model Seçimi: fusion_v1 (baseline çatlaklar + P1 uzman çukur)

**Tarih:** 2026-12-04
**Karar:** Üretim yapılandırması **`vision/configs/fusion_v1.yaml`**. Çatlak sınıfları baseline `rdd2022-yolov8s.pt`'den (eşik 0.20), çukur tek sınıf uzman model **P1**'den (eşik 0.15) alınır.
**Strateji ve kök neden:** [a6-5-pothole-root-cause-and-strategy.md](a6-5-pothole-root-cause-and-strategy.md)

## 1. P1 uzman çukur modeli

| Alan | Değer |
|---|---|
| Veri | `build_pothole_specialist.py`: train 2.015 çukur görseli (3.669 kutu) + 3.022 zor negatif; val/internal_test tam bölmeler, yalnız D40 |
| Başlangıç | baseline `rdd2022-yolov8s.pt` (omurga özellikleri), 1 sınıf başlık |
| Ayarlar | `imgsz=640`, `batch=2`, AdamW `lr0=0.0005`, `mosaic=1.0`, `patience=8`, 30 epoch hedef |
| Seyir | Oturum kapanması nedeniyle epoch 4'te kesildi, `last.pt`'den `resume` ile devam etti; **epoch 18'de erken durdu** (8 epoch iyileşme yok) |
| Eğitim checkpoint SHA256 | `7927d6d085542a8fe17ba7e80cf86a85e04f2f4583973767ad57db3d3b005b69` |
| Dağıtım ağırlığı | `models/weights/pothole-specialist-p1.pt` (optimizer çıkarılmış), SHA256 `ecb63d30fb3497fe05ae4947105b145672773db422dfac3c2ffc1c5ec12fdaba` |

Epoch geçmişi: [p1_results.csv](p1_results.csv).

## 2. Doğrulama (`val`, 4.641 görsel, A6.3 protokolü, imgsz 640, iou 0.45)

| Aday | mAP@50 | mAP@50-95 | Boyuna | Enine | Timsah | **Çukur** | Çukur P / R @0.35 |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline | 0.4804 | 0.2536 | 0.6059 | 0.6214 | 0.6929 | 0.0016 | 0.028 / 0.006 |
| E1 | 0.4675 | 0.2106 | 0.5271 | 0.5300 | 0.5059 | 0.3070 | 0.655 / 0.164 |
| E2 | 0.5131 | 0.2515 | 0.5610 | 0.5804 | 0.6584 | 0.2527 | 0.689 / 0.142 |
| Baseline + E1 (ara çözüm) | 0.5568 | 0.2830 | 0.6059 | 0.6214 | 0.6929 | 0.3070 | 0.655 / 0.164 |
| **Baseline + P1 (fusion_v1)** | **0.5709** | **0.2900** | 0.6059 | 0.6214 | 0.6929 | **0.3636** | **0.850 / 0.139** |

Fusion satırları üyelerin sınıf bazlı metriklerinden oluşur (her sınıf tek üyeden; AP sınıf başına bağımsızdır). Kaynak: [candidate_comparison_v2.json](candidate_comparison_v2.json), [P1_val.json](P1_val.json).

## 3. Kalibre çalışma eşikleri (yalnız `val`)

| Üye / sınıf | F1-optimal eşik | P / R / F1 @ optimal | P / R / F1 @ 0.35 | **Seçilen** |
|---|---:|---|---|---:|
| baseline / boyuna | 0.20 | 0.630 / 0.571 / 0.599 | — | 0.20 |
| baseline / enine | 0.225 | 0.666 / 0.578 / 0.619 | — | 0.20 |
| baseline / timsah | 0.175 | 0.659 / 0.643 / 0.651 | — | 0.20 |
| P1 / çukur | 0.10 | 0.441 / 0.367 / 0.401 | 0.867 / 0.128 / 0.223 | **0.15** (0.536 / 0.291 / 0.377) |

Çukur için 0.10 yerine 0.15 seçildi: F1 tepeye yakın kalırken (−0.024) precision %50'nin üzerine çıkar ve yanlış alarm 378 → 204'e iner. Kaynak: [baseline_thresholds.json](baseline_thresholds.json), [P1_thresholds.json](P1_thresholds.json), [E1_thresholds.json](E1_thresholds.json).

## 4. Nihai test (`internal_test`, tek seferlik `--final` ölçüm)

| Yapılandırma | Boyuna | Enine | Timsah | Çukur | **mAP@50** |
|---|---:|---:|---:|---:|---:|
| Baseline (A6.3) | 0.6238 | 0.6274 | 0.6876 | 0.0012 | 0.4850 |
| **fusion_v1** | 0.6238 | 0.6274 | 0.6876 | **0.3351** | **0.5685** |

P1 çukur AP@50 val 0.364 → internal_test 0.335: doğrulama kümesine aşırı uyum gözlenmedi. Kaynak: [P1_internal_test_final.json](P1_internal_test_final.json). `internal_test` bundan sonra yeni bir aday için yeniden seçim amacıyla kullanılmamalıdır.

## 5. Uçtan uca hız (RTX 3050 4 GB Laptop, CUDA)

`scripts/model_evaluation/benchmark_pipeline.py`, 200 kare 1280×720 video, VisionPipeline (takip + tekilleştirme + çizim):

| Yapılandırma | Ortalama FPS | Kare başına çıkarım |
|---|---:|---:|
| Tek model (baseline) | 56.45 | 17.6 ms |
| **fusion_v1 (2 model)** | **30.69** | 32.5 ms |

PRD hedefi (≥ 15 FPS) karşılanır. Not: test videosu örnek görselin kaydırılmasıyla üretilmiştir; gerçek sahnede tespit sayısına göre küçük farklar olabilir. Kaynak: [bench_single.json](bench_single.json), [bench_fusion.json](bench_fusion.json).

## 6. Bilinen sınırlamalar ve sonraki adımlar

- Çukur recall'ı hâlâ sınırlıdır (seçilen eşikte ~0.29). Ana kazanç kaynakları: daha büyük model / 640 px uzun eğitim (bulut GPU), lisansı uygun ek çukur verisi, küçük nesneler için parça tarama (SAHI, yalnız çevrimdışı analizde).
- Eşikler üye bazındadır ve oturumda seçilen güven eşiğinin önüne geçer; arayüz bunu analiz formunda belirtir.
