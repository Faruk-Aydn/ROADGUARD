# RoadGuard — A6.4.8 E2 Sonuçları ve Karar

**Tarih:** 2026-12-03
**Karar:** **E2 KISMEN BAŞARILI** — en iyi tek model, ancak çukur hedefini karşılamadı. Üretimde **baseline (çatlaklar) + E1 (çukur) fusion** yapılandırması kalır.

## 1. Eğitim

- Deney: `C:\RoadGuardData\runs\finetune\E2_pothole_backbone_freeze` (plan: [e2_experiment_plan.md](e2_experiment_plan.md)).
- Ayarlar plana bire bir uygundur: baseline checkpoint, `freeze=10`, `lr0=0.00025`, train manifesti (2x çukur, 23.677 kayıt), `imgsz=512`, `batch=2`.
- Eğitim **epoch 13/15'te** ana makinenin kapanmasıyla durdu (`experiment_metadata.json` hâlâ `running`). En iyi epoch **9**'dur (eğitim içi `val mAP@50(512)=0.4846`); 10–13 arası iyileşme yoktur ve `patience=5` eğitimi epoch 14'te zaten durduracaktı. Bu nedenle eğitim yeniden başlatılmadı; `weights/best.pt` (epoch 9) değerlendirildi.
- `best.pt` SHA256: `b592c74d8e446da65eb82d6a29be39b5e5ec63f4f59162f23e313b67eec49b07` (optimizer durumu içeren ara checkpoint).

## 2. Değerlendirme (A6.3 protokolü: `val`, 4.641 görsel, `imgsz=640`, `iou=0.45`)

Ham sonuçlar: [e2_val_metrics.json](e2_val_metrics.json) · karşılaştırma: [candidate_comparison.json](candidate_comparison.json)

| Aday | mAP@50 | mAP@50-95 | Boyuna | Enine | Timsah | **Çukur** | Çukur P / R @0.35 | Maks. çatlak kaybı |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Baseline | 0.4804 | 0.2536 | 0.6059 | 0.6214 | 0.6929 | 0.0016 | 0.028 / 0.006 | — |
| E1 | 0.4675 | 0.2106 | 0.5271 | 0.5300 | 0.5059 | 0.3070 | 0.655 / 0.164 | 0.1870 |
| **E2** | **0.5131** | 0.2515 | 0.5610 | 0.5804 | 0.6584 | 0.2527 | 0.689 / 0.142 | 0.0449 |
| **Baseline + E1 (fusion, aktif)** | **0.5568** | **0.2830** | 0.6059 | 0.6214 | 0.6929 | **0.3070** | 0.655 / 0.164 | 0 |
| Baseline + E2 (fusion) | 0.5432 | 0.2792 | 0.6059 | 0.6214 | 0.6929 | 0.2527 | 0.689 / 0.142 | 0 |

Fusion satırları ek çıkarım koşusu gerektirmez: her sınıf tek bir üyeden alındığı ve AP sınıf başına bağımsız hesaplandığı için fusion'ın sınıf metrikleri üyelerin kendi metrikleridir.

Üretim eşiğinde (`conf=0.35`) E2 çukur: TP 115, FP 52, FN 697.

## 3. Başarı kriterleri (plan §5)

| Ölçüt | Minimum | E2 | Sonuç |
|---|---:|---:|---|
| Çukur Recall @0.35 | ≥ 0.25 | 0.142 | Karşılanmadı |
| Çukur AP@50 | ≥ 0.33 | 0.253 | Karşılanmadı |
| Çukur Precision @0.35 | ≥ 0.50 | 0.689 | Karşılandı |
| Çatlak AP@50 kaybı (her sınıf) | ≤ 0.04 | 0.045 (timsah 0.035, boyuna 0.045, enine 0.041) | Sınırda (2 sınıf az farkla aştı) |
| Genel mAP@50 | ≥ 0.52 | 0.513 | Az farkla karşılanmadı |
| Genel mAP@50-95 | ≥ 0.24 | 0.2515 | Karşılandı |
| Üretim Precision @0.35 | ≥ 0.58 | 0.742 | Karşılandı |

## 4. Yorum

1. **Backbone dondurma çalıştı:** E1'deki çatlak kaybı (en fazla −0.187) E2'de −0.045'e indi; E2 tek model olarak üç adayın en iyisidir.
2. **Çukur için yetersiz:** Dondurulmuş omurga + `imgsz=512` ile çukur AP@50 E1'in gerisinde kaldı (0.253 vs 0.307). 2x örnekleme precision'ı korudu ama recall'ı artırmadı.
3. **Fusion daha iyi bir mimari:** Çatlaklar için baseline zaten en iyisidir; çukur üyesinin yalnızca çukurda iyi olması yeterlidir. Bu, tek sınıf uzman model (P1, 640 px) yaklaşımını destekler ([A6.5 stratejisi](../../a6-5/a6-5-pothole-root-cause-and-strategy.md)).

## 5. Sonraki adım

- Sınıf bazlı eşik ayarı (E1, E2) `val` üzerinde çalıştırılıyor.
- **P1 uzman çukur modeli** (tek sınıf, 640 px, 30 epoch) eğitimi zincirde başlıyor. P1 çukur AP@50 > 0.307 olursa fusion'daki çukur üyesi P1 ile değiştirilecek.
