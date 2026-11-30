# RoadGuard — Model Eğitimi ve Veri Seti Modülü (`training/`)

Bu klasör, yol hasarı tespit modellerinin veri seti incelemesi, etiket dönüşümü, eğitim/ince ayar ve değerlendirme süreçleri için ayrılmıştır. Çalışma zamanı görüntü işleme paketi (`vision/`) ile karıştırılmamalıdır.

## Araştırılacak Kaynaklar (PRD §3.1)

- **RDD2022**: https://github.com/sekilab/RoadDamageDetector
- **Pothole-440**: https://github.com/Youngjincha/Pothole440
- **DeepCrack**: https://github.com/yhlleo/DeepCrack
- **Crack500**: Çatlak segmentasyonu referansı

## Lisans ve Etiket Kontrol Listesi

Herhangi bir veri seti eğitim veya değerlendirme hattına alınmadan önce:

1. [ ] Birincil kaynaktaki lisans metni okundu ve `docs/licenses.md` dosyasına kaydedildi.
2. [ ] Etiket formatı ve sınıf tanımları incelendi; varsayılan sınıf sırası kullanılmadı.
3. [ ] Eğitim / doğrulama / test bölünmesinde veri sızıntısı olmadığı doğrulandı.
4. [ ] Ölçülen tüm metrikler (Precision, Recall, F1, mAP@50, mAP@50-95, latency, FPS) donanım/koşullarla birlikte raporlandı.

## Mevcut Durum (A1)

MVP başlangıcında A5 aşamasında `dronefreak/rdd2022-yolov8s` ve `dronefreak/rdd2022-yolov8n` ağırlıkları aynı test koşullarında ölçülüp karşılaştırılacaktır. Bu klasör ileride özel eğitim veya ince ayar yapılabilmesi için ayrılmıştır.
