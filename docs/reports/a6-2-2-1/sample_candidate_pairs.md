# RoadGuard — A6.2.2.1 Örnek Near-Duplicate Aday Çiftleri

Bu dosya, `C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo` üzerinde yapılan salt-okunur `dHash (64-bit)` + `64x64 gri ölçekli piksel (MAE / Pearson r)` analizinden seçilen somut örnekleri listeler. Hiçbir görsel silinmemiş veya taşınmamıştır.

---

## 1. Yüksek Riskli Çiftler (Muhtemel Aynı Sahne / Çok Yakın Ardışık Kare)

*(Aynı ülke içinde `dHash <= 1` ve `Pearson r >= 0.85` + `MAE <= 20`)*

| Split Çifti | Görsel A | Görsel B | Ülke | Boyut | `dHash` | `MAE` | Pearson `r` |
|---|---|---|---|---|---:|---:|---:|
| `train<->validation` | `China_Drone_000179.jpg` | `China_Drone_001809.jpg` | `China_Drone` | `512x512` | 0 | 0.81 | 0.9981 |
| `train<->internal_test` | `China_MotorBike_001793.jpg` | `China_MotorBike_000867.jpg` | `China_MotorBike` | `512x512` | 0 | 1.47 | 0.9972 |
| `train<->internal_test` | `China_Drone_001829.jpg` | `China_Drone_001119.jpg` | `China_Drone` | `512x512` | 0 | 1.75 | 0.9952 |
| `validation<->internal_test` | `China_Drone_001559.jpg` | `China_Drone_001730.jpg` | `China_Drone` | `512x512` | 0 | 0.77 | 0.9929 |
| `train<->internal_test` | `Norway_005493.jpg` | `Norway_005373.jpg` | `Norway` | `4040x2035` | 0 | 4.73 | 0.9892 |
| `train<->validation` | `China_MotorBike_001750.jpg` | `China_MotorBike_000096.jpg` | `China_MotorBike` | `512x512` | 0 | 2.40 | 0.9756 |
| `train<->validation` | `India_009770.jpg` | `India_009076.jpg` | `India` | `720x720` | 0 | 5.21 | 0.9740 |
| `train<->internal_test` | `China_MotorBike_000818.jpg` | `China_MotorBike_001566.jpg` | `China_MotorBike` | `512x512` | 0 | 3.39 | 0.9703 |
| `train<->internal_test` | `Norway_002002.jpg` | `Norway_005373.jpg` | `Norway` | `4040x2035` | 1 | 8.44 | 0.9631 |
| `validation<->internal_test` | `Norway_003500.jpg` | `Norway_006000.jpg` | `Norway` | `4040x2035` | 1 | 4.94 | 0.9629 |
| `train<->validation` | `China_MotorBike_000878.jpg` | `China_MotorBike_000701.jpg` | `China_MotorBike` | `512x512` | 0 | 3.86 | 0.9621 |
| `train<->validation` | `China_MotorBike_001080.jpg` | `China_MotorBike_000886.jpg` | `China_MotorBike` | `512x512` | 0 | 4.70 | 0.9484 |

---

## 2. Düşük Riskli `dHash` Çakışmaları (Genel Yol Dokusu / Yanlış Pozitif Adayları)

Bu örnekler, `dHash` tek başına otomatik silme için neden **kullanılmaması gerektiğini** gösterir: `dHash == 0..1` olmasına karşın piksel korelasyonu düşüktür veya iki görüntü tamamen farklı sahnelerdir.

| Split Çifti | Görsel A | Görsel B | `dHash` | `MAE` | Pearson `r` | Yorum |
|---|---|---|---:|---:|---:|---|
| `train<->validation` | `China_Drone_001104.jpg` | `China_Drone_000471.jpg` | 0 | 108.46 | -0.1304 | Parlaklık/kontrast tamamen farklı; gradyan yönü rastlantısal çakıştı |
| `train<->internal_test` | `China_Drone_002104.jpg` | `China_Drone_001644.jpg` | 0 | 6.49 | 0.3739 | Tekdüze gri asfalt dokusu; zayıf yapısal korelasyon |
| `train<->internal_test` | `China_Drone_002104.jpg` | `China_Drone_000248.jpg` | 0 | 5.84 | 0.5414 | Tekdüze yol yüzeyi |
| `train<->validation` | `China_Drone_000047.jpg` | `China_Drone_002178.jpg` | 0 | 9.87 | 0.5808 | Benzer dikey asfalt dokusu, farklı kareler |
| `train<->validation` | `China_Drone_000558.jpg` | `China_Drone_001599.jpg` | 1 | 4.97 | 0.5861 | Benzer asfalt tonu |

* Ayrıca toplam `3,956` aday çiftin **`335`** adedi `China_Drone <-> India` (`165`), `China_Drone <-> China_MotorBike` (`37`), `India <-> United_States` (`37`) gibi farklı ülkeler arasındaki salt doku çakışmalarıdır.
