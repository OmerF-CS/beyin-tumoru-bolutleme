# Test Rehberi (Değerlendirici için)

Bu rehber projeyi kendi bilgisayarınızda farklı derinliklerde sınamanız için hazırlanmıştır. Projenin ana yöntemleri **klasik bilgisayarlı görü** yöntemleridir. GPU ve PyTorch gerekmez; her şey sıradan bir bilgisayarın CPU'sunda çalışır.

| Seviye | Ne gösterir? | Veri seti | Süre |
|---|---|---|---|
| **0. Canlı demo** | Yöntemlerin herhangi bir MR kesitindeki çıktısı, ara adımlar, tıklama ile bölütleme | Gerekmez | ~1 dk |
| **1. Otomatik kontrol** | Kurulum, 34 birim testi ve tüm kod hattının uçtan uca çalıştığı | Gerekmez | ~1 dk |
| **2. Sonuçları yeniden üretme** | Rapordaki sonuç tablosunun bu koddan çıktığı | Gerekir | ~3 dk |
| **3. Tam deney** | Random Forest'ın yeniden eğitimi dahil tüm deneyin baştan tekrarı | Gerekir | ~5–15 dk |
| **4. İsteğe bağlı** | Derin öğrenme (U-Net) karşılaştırması | Gerekir | GPU'da saatler |

**Gereksinimler:** Windows 10/11 (Linux/macOS için `.sh` betikleri ve README'deki komutlar), Python 3.11 veya 3.12, kurulum için internet bağlantısı.

---

## İlk adım: Kurulum (bir kez)

**`kurulum.bat`** dosyasına çift tıklayın. Proje klasöründe ayrı bir sanal ortam (`venv`) oluşturur ve klasik hat paketlerini kurar: OpenCV, scikit-image, scikit-learn, SciPy, Gradio vb. Sistemdeki diğer Python kurulumlarına dokunmaz. Sonunda kısa otomatik kontrol çalışır. Projeyi kaldırmak için klasörü silmeniz yeterlidir.

> Windows "Akıllı Uygulama Denetimi" `.bat` dosyasını engellerse: zip'i açmadan önce zip'e sağ tıklayın, **Özellikler → "Engellemeyi kaldır"** deyin, sonra açın. Alternatif: `git clone https://github.com/OmerF-CS/beyin-tumoru-bolutleme`.

## Seviye 0 – Canlı demo

**`demo_baslat.bat`** dosyasına çift tıklayın. Tarayıcıda `http://127.0.0.1:7860` açılır.

- Alttaki örneklerden birine tıklayın (bunlar test hastalarındandır) ve **Bölütle**'ye basın. Kırmızı alan tahmini, yeşil kontur uzman maskesini gösterir; Dice ve IoU sağda yazar.
- **Ara adımları göster:** klasik hattın her adımını ayrı görüntü olarak gösterir (kafa ve beyin maskesi, CLAHE, Otsu, K-ortalamalar, orta hat, asimetri haritası, histerezis, Chan–Vese).
- **Tüm yöntemleri karşılaştır:** aynı kesitte tüm yöntemler yan yana gösterilir.
- **Tıklama modu:** giriş görüntüsünde tümörün üzerine tıklayın; tıklanan noktadan bölge büyütme yapılır.

Klasik yöntemler eğitim gerektirmediği için demo, kendi yüklediğiniz herhangi bir kesitte de (PNG/JPG veya veri setindeki `.tif`) hemen çalışır. Demo yalnızca yerel bilgisayarda çalışır ve internete veri göndermez.

## Seviye 1 – Otomatik kontrol (veri seti gerekmez)

**`kontrol_et.bat`** dosyasına çift tıklayın (veya `python kontrol_et.py`). Betik, gerçek FLAIR kesitlerine benzeyen yapay bir MR veri seti üretir (kafa derisi, kafatası, gri/beyaz cevher, ventriküller, ödemli tümör) ve şunları sınar:

- **Birim testleri:** Dice, IoU ve HD95'in bilinen değerleri; hasta bazlı bölmede sızıntı olmaması ve 110 hastanın 78/16/16 bölünmesi; beyin maskesinin kafa maskesi içinde kalması; orta hat aynalamasının simetrik şekli değiştirmemesi; asimetri haritasının tümörde yüksek olması; klasik hattın ve tıklama ile bölge büyütmenin tümörü bulması; boş görüntüde boş maske üretilmesi; Random Forest'ın öğrenmesi; Türkçe karakterli dosya yolları. PyTorch kuruluysa derin öğrenme testleri de çalışır, değilse atlanır.
- **Uçtan uca hat:** veri keşfi, Random Forest eğitimi, tüm yöntemlerin değerlendirilmesi, şekiller ve demo arayüzü (tarayıcı açılmadan).

Beklenen son satır: **`TÜM KONTROLLER BAŞARILI.`** PyTorch kurulu değilse ilgili satırlar `[ATLA]` olarak görünür; bu normaldir. Kontrol geçici bir klasörde yapılır ve projedeki sonuçlara dokunmaz.

Birim testleri pytest ile de çalıştırılabilir: `python -m pytest`

## Seviye 2 – Rapordaki sonuçları yeniden üretme

1. Veri setini indirin: https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation (ücretsiz Kaggle hesabı gerekir).
2. Zip'i proje içindeki `data/` klasörüne veya İndirilenler'e açın. Kod veri setini kendisi bulur.
3. Komut satırında:
   ```
   venv\Scripts\activate
   python evaluate.py
   ```
4. `results/sonuclar.md` dosyasındaki tablo, rapordaki sonuç tablosuyla aynı olmalıdır.

Klasik yöntemlerin parametreleri sabittir ve sonuçları deterministiktir. Random Forest için teslim paketindeki `checkpoints/rf_model.joblib` kullanılır. Test hastaları `results/split.csv` dosyasında kayıtlıdır.

## Seviye 3 – Tam deney

**`run_all.bat`**: zip'in açılması, veri keşfi, Random Forest eğitimi (CPU, ~3,4 dk), komşu kesit ayarı (~2 dk) ve tüm yöntemlerin değerlendirilmesi; toplam ~10 dk. Random Forest sabit bir rastgele tohumla eğitildiği için sonuçlar aynı ya da çok yakın çıkar. Sadece hızlı bir deneme isterseniz: `hizli_test.bat` (20 hastayla, çıktılar ayrı klasöre yazılır).

## Seviye 4 – İsteğe bağlı derin öğrenme

`kurulum.bat dl` PyTorch'u kurar (GPU varsa CUDA destekli), `derin_ogrenme.bat` üç U-Net modelini eğitip tüm yöntemleri yeniden değerlendirir. Bu adım projenin ana iddiası için gerekli değildir. Klasik yöntemlerin derin öğrenmeye göre nerede durduğunu görmek için bir karşılaştırma sağlar.

---

## Rapordaki iddialar nasıl doğrulanır?

| İddia | Doğrulama |
|---|---|
| Veri hasta bazında bölündü, sızıntı yok | `results/split.csv`; test: `test_hasta_bazli_bolmede_sizinti_yok` |
| Random Forest eşiği test kümesine bakılmadan seçildi | `rf_egit.py` (doğrulama hastaları), şekil: `rf_esik_secimi.png` |
| Asimetri haritası tümörü öne çıkarır | test: `test_asimetri_tumorde_yuksek`; demo: "Ara adımları göster" |
| Metrikler doğru hesaplanıyor | `tests/test_metrikler.py` |
| Sonuç tablosu | Seviye 2: `python evaluate.py` |

## Sık karşılaşılan sorunlar

| Sorun | Çözüm |
|---|---|
| "Python bulunamadı" | Python 3.11/3.12 kurun, kurulumda "Add python.exe to PATH" seçeneğini işaretleyin |
| `.bat` dosyası engellendi | Zip → Özellikler → "Engellemeyi kaldır" (yukarıya bakın) |
| Demo sayfası açılmıyor | Tarayıcıda elle `http://127.0.0.1:7860` adresine gidin; port doluysa `demo_baslat.bat --port 7861` |
| Demoda Random Forest seçeneği yok | `checkpoints/rf_model.joblib` eksik; `python rf_egit.py` ile birkaç dakikada eğitilir |
