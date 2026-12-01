# RoadGuard — A6.2.1 Eşlenmeyen Sınıf (Unmapped Class) Politikası

## 1. Kapsam ve Amaç

RoadGuard mevcut üretim modeli dört hedef yol hasarı sınıfıyla çalışır:

| RDD2022 Kodu | RoadGuard ID | RoadGuard Sınıf Adı |
|---|---:|---|
| `D00` | `0` | `longitudinal_crack` |
| `D10` | `1` | `transverse_crack` |
| `D20` | `2` | `alligator_crack` |
| `D40` | `3` | `pothole` |

RDD2022 ham PASCAL VOC XML dosyalarında zaman zaman bu dört hedef dışındaki etiketler (`D43`, `D44`, `D50`, `Repair` vb. yol işaretleme veya rögar/yama etiketleri) yer alabilmektedir. Bu etiketlerin sessizce silinmesi veya yanlış sınıfa eşlenmesi model eğitimini bozar.

---

## 2. Üç Durum İçin Tanımlanan Güvenli Politika

### A. Yalnızca Desteklenen Sınıflar (veya Hasarsız Temiz Yol)
* **Koşul:** XML dosyası yalnızca `{D00, D10, D20, D40}` etiketlerini içerir (`supported_only`) ya da hiç `<object>` etiketi içermez (`clean_background`).
* **Davranış:**
  * `supported_only`: Normal biçimde YOLO formatına dönüştürülür ve eğitim/doğrulama/iç-test havuzuna alınır.
  * `clean_background`: Boş `.txt` etiketiyle gerçek negatif (hasarsız yol) örneği olarak korunur ve `empty_label_files` sayacında raporlanır.

### B. Desteklenen + Desteklenmeyen Karışık Sınıflar (`mixed_supported_and_unmapped`)
* **Örnek:** Aynı görselde hem `D40` (`pothole`) hem `D43` (yaya geçidi / beyaz çizgi solması) veya `D50` (rögar kapağı) bulunması.
* **Arka Plan Yanlılığı (Background Bias) Riski:**
  * Eğer `D43`/`D50` kutuları yalnızca XML→YOLO dönüşümünde silinirse, görsel pikselleri üzerinde belirgin bir yol bozulması/yaması veya rögar hâlâ dururken modelden o bölgeyi **"arka plan (background / nesne yok)"** olarak öğrenmesi istenir.
  * Bu durum özellikle yama (`Repair`) veya rögar (`D50`) dokularının `pothole` (`D40`) ve `alligator_crack` (`D20`) ile karışmasına, gradyan çelişkisine ve recall düşüşüne yol açabilir.
* **Varsayılan Güvenli Davranış (`--unmapped-policy exclude`):**
  * Varsayılan olarak `mixed_supported_and_unmapped` görseller **ayrı kategoride sayılır, loglanır ve eğitim/değerlendirme havuzundan hariç tutulur** (`skipped.excluded_mixed_unmapped_images`).
  * İstenirse yalnızca deneysel karşılaştırma için `--unmapped-policy drop_labels` modu açıkça seçilebilir; bu modda desteklenmeyen etiket adları yine `unmapped_classes_logged` içine yazılır.
* **Alternatif Teknik Yaklaşım — Ignore-Region Desteği (Teknik Değerlendirme):**
  * PASCAL VOC veya bazı dedektör boru hatlarında desteklenmeyen sınıfların piksel bölgeleri `blur/inpaint` veya loss maskesi (`ignore` kutusu) ile eğitim kaybından dışlanabilir.
  * Ancak **standart Ultralytics YOLOv8** YOLO `.txt` etiket formatında (`class xc yc w h`) yerel bir "kutu içi loss ignore" bayrağı yerleşik olarak bulunmaz; özel `Dataset` / loss alt sınıflaması veya görüntü üzerinde maskeleme gerektirir ve maskeleme dikdörtgen yapay kenarlar üretebilir. Bu nedenle kod karmaşıklığı ve yapay kenar riskini önlemek için A6.2.1'de varsayılan güvenli politika **`exclude`** olarak uygulanmıştır.

### C. Yalnızca Desteklenmeyen Sınıflar (`unmapped_only`)
* **Koşul:** Görselde hiç `D00/D10/D20/D40` kutusu yoktur; ancak en az bir adet `D43`, `D44`, `D50`, `Repair` vb. etiket vardır.
* **Neden Kullanılmamalıdır?**
  * Bu görsel dönüştürüldüğünde YOLO `.txt` dosyası **boş** kalır. Eğitim boru hattı boş `.txt` dosyasını "tamamen temiz hasarsız yol (hard negative)" sanır; oysa görsel üzerinde gerçek asfalt yaması, rögar veya başka yol kusuru vardır. Modelin bu görselleri temiz arka plan diye ezberlemesi hedef 4 sınıfta sahte negatiflere (`recall` kaybına) neden olur.
* **Uygulanan Kural:** `unmapped_only` görseller hem `exclude` hem `drop_labels` modlarında **kesin olarak hariç tutulur** (`skipped.excluded_unmapped_only_images`) ve ham XML etiket dağılımı `unmapped_classes_logged` altında raporlanır.

---

## 3. Raporlama ve Doğrulama Çıktıları

`prepare_rdd2022.py` her çalıştırmada `preparation_summary.json` içinde şu sayıları açıkça üretir:
* `label_policy_summary`: `supported_only_images`, `clean_background_images`, `mixed_supported_and_unmapped_images`, `unmapped_only_images`
* `skipped`: `excluded_mixed_unmapped_images`, `excluded_unmapped_only_images`, `invalid_boxes`, `corrupt_xml_files`, `corrupt_images`, `blind_test_images`
* `unmapped_classes_logged`: Tespit edilen her desteklenmeyen XML etiket adının toplam kutu sayısı (sessizce silinmez).
