# Saha iyileştirmesi: çukur tespiti ve parke yanlış alarmı (fusion_v2)

Tarih: 2026-12-23. Yeni canlı yapılandırma: [`vision/configs/fusion_v2.yaml`](../../../vision/configs/fusion_v2.yaml).

## Sorun

Araç içi canlı sürüşte (oturum 55) iki sorun görüldü:

- **Çukurlar kaçtı.** 9–12,7 saniye aralığındaki iki derin çukur hiç bulunmadı. Eski çukur modeli P1'in bu karelerdeki en yüksek ham skoru 0,18'di.
- **Parkede yanlış alarm.** Kilitli parke taşı üzerindeki 8 canlı olayın 7'si yanlış "timsah sırtı çatlak" alarmıydı.

## Yapılanlar

1. **Yeni çukur modeli P4.** P1, `pothole_v3` verisiyle ince ayarlandı:
   - RDD2022: 5.037 görüntü.
   - Bučko araç videosu: 1.662 görüntü.
   - StreetSurfaceVis ve saha parke negatifleri: 1.661 görüntü.
   - Ayarlar: 640 px, 25 epoch.
2. **Yol bandında yüksek çözünürlük.** Çukur modeli canlı takipte yalnızca görüntünün 0,45–0,90 yükseklik bandını işler ve bunu 960 px'te yapar. Uzaktaki küçük çukurlar böylece büyür; kaput ve gökyüzü ise işlenmez.
3. **Düşük eşikli takipçi.** ByteTrack, çukur eşiğinin altında yeni iz açar (`bytetrack_lowconf.yaml`).
4. **Yol yüzeyi kapısı.** YOLO11n-cls sınıflandırıcısı araç parkedeyken çatlak sınıflarını susturur. Çukur asla susturulmaz. Ayrıntı: [surface_gate.json](surface_gate.json).
5. **Ham kayıt.** Yeni sürüşlerde kutusuz ham video da kaydedilir. Böylece sonraki değerlendirmeler temiz görüntüyle yapılabilecek.

## Sonuçlar

### Veri seti ölçümleri

Hepsi aynı betikle ölçüldü (AP50; aksi yazılmadıkça 640 px).

| Ölçüt | P1 (eski) | P4 (yeni) |
|---|---|---|
| RDD2022 doğrulama (4.641 görüntü) | 0,364 | **0,377** |
| Bučko araç videosu doğrulama (236 görüntü) | 0,216 | **0,496** |
| Füzyon doğrulama mAP50 (4 sınıf) | 0,571 | **0,574** |
| **Bağımsız test:** Bučko gün batımı videosu, 201 görüntü, 960 px | 0,181 | **0,554** |

Bağımsız test kümesi çukur modelinin hiçbir eğitiminde ya da seçiminde kullanılmadı; P4 seçildikten sonra bir kez ölçüldü. (Bu karelere daha önce yalnız yüzey kapısının açılıp açılmadığına bakmak için bir kez bakılmıştı.)

**Hedef tutmadı:** Görev kabul kriteri RDD2022 doğrulamada çukur AP@50 ≥ 0,42 idi. P4 0,377'de kaldı ve seçili eşikte P 0,49 / R 0,43 (hedef P ≥ 0,50, R ≥ 0,45). Kazanç araç videosu verisinde (Bučko) ve sahada.

### Tek fotoğraf yüklemesi

Tablodaki değerler F1'dir. Ölçüm TTA ile yapıldı ve P3 yakın plan modeliyle birleştirildi.

| Küme | fusion_v1 | fusion_v2 |
|---|---|---|
| RDD2022 doğrulama | 0,406 | **0,446** |
| Bučko doğrulama | 0,209 | **0,460** |
| Yakın plan fotoğraf doğrulama | **0,589** | 0,554 |

Yakın plan elde çekilmiş fotoğraflarda küçük bir kayıp var. Araç kamerasına benzeyen iki kümede ise kazanç büyük.

### Saha videosu (oturum 55, 1.895 kare)

Kayıt, aynı hattan tekrar oynatılarak ölçüldü. FPS: çıkarım + takip, ekran kartı boşken (RTX 3050 Laptop).

| Yapılandırma | Bulunan derin çukur | Yanlış çukur olayı | Parkede çatlak alarmı | FPS |
|---|---|---|---|---|
| fusion_v1 (eski canlı) | 0 / 2 | 0 | 11 | ~40 |
| **fusion_v2** | **2 / 2** | **0** | **0** | ~31 |

"2 / 2" kutu kontrolüyle doğrulandı: 10,93 s olayı E2 çukurunda, 11,87 s olayı E3 çukurunda (IoU ≈ 0,55). Zaman pencereleri üst üste bindiği için yalnız zamana bakan puanlama tek başına yeterli değil.

Gerçek işçi uçtan uca da sınandı: oturum 56, aynı video, video analizi.
- 11,07 / 11,73 / 12,13. saniyelerde 3 çukur olayı bulundu.
- Hiç çatlak yanlış alarmı olmadı.

Tüm ölçümler makinece okunur biçimde [p4_fusion_v2.json](p4_fusion_v2.json) dosyasında.

## Sınırlar ve sıradaki adım

- **Tek video.** Elimizde doğrulanmış etiketli tek bir saha videosu var. Yol bandı ve eşik bu videoda seçildi. İkinci bir sürüşle doğrulanması gerekiyor.
- **Kısa izler.** Çukur izleri tam 3 kare sürüyor; canlı sistem en az 3 kare istiyor, yani sınırdayız. Kare düşürerek oynatınca (en az 3 kare kuralıyla) çukur olayları: 15 kare/sn 3, 14 kare/sn 2, 12 kare/sn 1, 10 kare/sn 0. Mobil ağda gelen akış ~14 kare/sn.
- **P5 denendi ve reddedildi.** P4, 960 px'te eğitilmeye devam edildi (P5).
  - RDD fotoğraflarında biraz daha iyi: 640 px'te 0,388, P4 0,377.
  - Araç videosunda daha kötü: Bučko 960 px'te 0,515, P4 0,606.
  - Saha videosunda en fazla 2 isabet yaptı; P4 3 isabet yaptı.
  - Canlıda P4 kalıyor. P4'ün 960 px'teki Bučko sonucu (0,606), yol bandını 960 px'te işleme kararını da destekliyor.
- **Dokunulmayan test kümeleri.** RDD2022 `internal_test` ve Bučko test kümeleri hiçbir seçimde kullanılmadı.
- **Ağırlıkların yeri.** Model ağırlıkları git dışında, `C:/RoadGuardData/runs/` altında duruyor ve SHA256 ile sabitlendi. Başka bir makinede çalıştırmak için `models/weights/` altına kopyalanıp yapılandırmadaki yol güncellenmeli.

## Etkinleştirme

`.env` dosyasında aşağıdaki satırı ayarlayın:

```
VISION_FUSION_CONFIG_PATH=vision/configs/fusion_v2.yaml
```

Ardından arka ucu ve işçiyi yeniden başlatın.
