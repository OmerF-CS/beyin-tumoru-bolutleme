# MR Görüntülerinde Beyin Tümörü Bölütleme — Klasik Bilgisayarlı Görü Yaklaşımı

Bilgisayarlı Görü dersi projesi. FLAIR MR kesitlerinde alt dereceli glioma (LGG) bölgesi, **derin öğrenme kullanmadan**, klasik görüntü işleme ve bilgisayarlı görü yöntemleriyle piksel düzeyinde bölütlenir. Bunun için eşikleme, kümeleme, morfoloji, simetri analizi, aktif kontur, watershed, doku öznitelikleri ve Random Forest kullanılır.

- Tüm hat **CPU'da çalışır**. GPU veya PyTorch gerekmez, kurulum birkaç yüz MB tutar.
- Tam deney (zip açma, öznitelik çıkarımı, Random Forest eğitimi, komşu kesit ayarı ve 8 yöntemin değerlendirilmesi) ekran kartı olmayan bir dizüstü bilgisayarda **yaklaşık 10 dakika** sürer.
- **Canlı demo:** görüntü yüklenir, maske anında çizilir. İstenirse hattın ara adımları tek tek gösterilir ya da tümörün üzerine **tıklanarak** etkileşimli bölütleme yapılır.
- U-Net tabanlı derin öğrenme modelleri **isteğe bağlı bir karşılaştırma** olarak durur (bkz. §9).

## Sonuçlar (16 test hastası, 549 kesit)

| Yöntem | Dice (tümörlü kesit) | Dice (tüm kesitler) | Dice (hasta bazlı) | Tespit duyarlılığı | Tespit özgüllüğü |
|---|---|---|---|---|---|
| Çok seviyeli Otsu | 0.508 | 0.208 | 0.256 | 1.000 | 0.060 |
| K-ortalamalar | 0.547 | 0.209 | 0.274 | 1.000 | 0.043 |
| Asimetri + histerezis | 0.604 | 0.532 | 0.517 | 0.895 | 0.497 |
| Asimetri + watershed | 0.606 | 0.535 | 0.510 | 0.895 | 0.500 |
| Asimetri + Chan–Vese | 0.606 | 0.535 | 0.522 | 0.890 | 0.500 |
| Öznitelik + Random Forest | **0.712** | 0.570 | 0.635 | 0.972 | 0.500 |
| Random Forest + komşu kesit | 0.674 | **0.778** | **0.645** | 0.867 | **0.829** |
| Asimetri + Chan–Vese + komşu kesit | 0.588 | 0.704 | 0.558 | 0.773 | 0.761 |

Tam tablo (IoU, HD95, süre): [`results/sonuclar.md`](results/sonuclar.md). Şekiller: [`results/figures/`](results/figures/).
Komşu kesit tutarlılığı (`src/hacim.py`): tek kesitte beliren ve komşu kesitlerde karşılığı olmayan küçük lekeler silinir; ayarlar yalnızca doğrulama hastalarında seçilir (`ayar_3b.py`).

> **Değerlendirici iseniz:** Projeyi kendi bilgisayarınızda sınamak için **[TEST_REHBERI.md](TEST_REHBERI.md)** dosyasına bakın. Kısaca: `kurulum.bat`, ardından `kontrol_et.bat` veya `demo_baslat.bat`.

---

## Hızlı başlangıç (Windows)

| Ne yapmak istiyorsunuz? | Çift tıklayın | Veri seti | Süre (CPU) |
|---|---|---|---|
| Kurulum (bir kez) | `kurulum.bat` | Gerekmez | 3–10 dk |
| Her şeyin çalıştığını kontrol etme | `kontrol_et.bat` | Gerekmez | ~1 dk |
| Tam deney (RF eğitimi + tüm yöntemlerin değerlendirilmesi) | `run_all.bat` | Gerekir | ~5–15 dk |
| Canlı demo | `demo_baslat.bat` | Gerekmez* | anında |
| İsteğe bağlı: derin öğrenme karşılaştırması | `kurulum.bat dl`, sonra `derin_ogrenme.bat` | Gerekir | GPU'da saatler |

\* Klasik yöntemler eğitim gerektirmez; demo her görüntüde hemen çalışır. Hazır örnek görüntüler ve Random Forest ise `run_all.bat` sonrasında gelir.

Linux/macOS: `bash kurulum.sh`, ardından `source venv/bin/activate` ve aşağıdaki `python ...` komutları.

---

## 1. Yöntemler ve ders konularıyla ilişkisi

| Yöntem (kod: `src/klasik.py`, `src/rf.py`) | Ne yapar? | Dersteki konu |
|---|---|---|
| Kafa maskesi | Eşikleme, morfolojik kapama, delik doldurma, en büyük bağlı bileşen | Eşikleme, morfoloji, bağlı bileşen analizi |
| Beyin maskesi | Kafa derisi ve kafatası halkasının aşındırmayla atılması | Morfolojik aşındırma |
| Normalizasyon + CLAHE | Yüzdelik tabanlı kontrast germe, uyarlamalı histogram eşitleme | Gri seviye dönüşümleri, histogram işleme |
| Gürültü azaltma | Medyan ve Gauss filtreleri | Uzamsal filtreleme |
| **Çok seviyeli Otsu** | Beyin içinde en parlak yoğunluk sınıfı | Otsu eşikleme |
| **K-ortalamalar** | (FLAIR, yerel ortalama) uzayında kümeleme | Kümeleme ile bölütleme |
| Orta hat + aynalama | Görüntü momentlerinden asal eksen; orta hatta göre yansıma | Görüntü momentleri, geometrik dönüşümler |
| **Asimetri haritası** | Beyin yaklaşık simetriktir; tümör tek tarafta parlaklık farkı yaratır | Simetri analizi |
| **Asimetri + histerezis** | Asimetrik ve parlak tohumdan çift eşikle bölge büyütme | Histerezis eşikleme, bölge büyütme |
| **Asimetri + watershed** | İşaretleyicili watershed ile sınır çizimi (Sobel gradyanı) | Bölge tabanlı bölütleme, kenar/gradyan |
| **Asimetri + Chan–Vese** | Aktif kontur (seviye kümesi) ile sınır iyileştirme | Aktif konturlar |
| **Öznitelik + Random Forest** | 15 el yapımı piksel özniteliği (Gauss, Sobel, LoG, yerel std, LBP, asimetri…) ile piksel sınıflandırma | Öznitelik çıkarımı, doku analizi (LBP), sınıflandırma |
| Etkileşimli bölge büyütme (demo) | Tıklanan tohumdan toleranslı taşma doldurma | Bölge büyütme |
| Değerlendirme | Dice, IoU, %95 Hausdorff, kesit düzeyi tespit | Bölütleme başarım ölçütleri |

### Klasik hattın adımları

```
MR (RGB: T1 öncesi, FLAIR, T1 sonrası)
 └─ Ön işleme: kafa maskesi → beyin maskesi (aşındırma) → normalizasyon → medyan/Gauss
     ├─ Otsu adayı / K-ortalamalar adayı        (yalnızca yoğunluk)
     └─ Orta hat (momentler) → aynalama → asimetri haritası
          └─ Tohum: asimetrik ∧ parlak → histerezis büyütme → asimetri doğrulaması
               ├─ watershed (gradyan)  ─┐
               └─ Chan–Vese (kontur)   ─┴→ son işleme (açma, delik doldurma, küçük bileşen silme)
```

`evaluate.py` her test kesiti için bu adımları `results/figures/klasik_ara_adimlar.png` şeklinde görselleştirir. Demodaki **"Ara adımları göster"** düğmesi aynı adımları istediğiniz görüntüde gösterir.

**Random Forest:** Eğitim hastalarının kesitlerinden dengeli piksel örnekleri alınır (tümör, tümör çevresi, normal doku, tümörsüz kesitler). Karar eşiği **doğrulama** hastalarında seçilir; test kümesine bakılmaz. Öznitelik önemleri `results/figures/oznitelik_onemi.png` dosyasına çizilir.

## 2. Klasör yapısı

```
beyin-tumoru-bolutleme/
├── config.py            # yollar, yöntem adları, ayarlar
├── explore_data.py      # veri istatistikleri + örnek görseller
├── rf_egit.py           # Random Forest eğitimi (CPU, dakikalar)
├── veri_hazirla.py      # Kaggle zip'ini bulup data/ klasörüne açar
├── ayar_3b.py           # komşu kesit ayarlarının doğrulamada seçimi
├── evaluate.py          # tüm yöntemlerin test kümesinde karşılaştırılması
├── demo_app.py          # canlı demo (Gradio)
├── kontrol_et.py        # veri gerektirmeyen otomatik kontrol
├── paketle.py           # teslim paketi (kod + modeller + sonuçlar)
├── train.py             # (isteğe bağlı) U-Net eğitimi — PyTorch gerekir
├── *.bat / *.sh         # kurulum ve başlatma betikleri
├── requirements.txt     # klasik hat (hafif)
├── requirements-dl.txt  # isteğe bağlı derin öğrenme
├── teslim_belgeleri/    # sunum (.pptx)
├── src/
│   ├── klasik.py        # klasik bilgisayarlı görü yöntemleri
│   ├── rf.py            # öznitelik + Random Forest
│   ├── hacim.py         # komşu kesit tutarlılığı (son işleme)
│   ├── yontemler.py     # tüm yöntemlerin kaydı
│   ├── data_utils.py    # veri okuma, hasta bazlı bölme
│   ├── metrics.py       # Dice, IoU, HD95
│   ├── sentetik.py      # test için gerçekçi yapay MR üretici
│   ├── visualize.py     # maske bindirme
│   └── models.py, dataset.py, losses.py   # (isteğe bağlı) derin öğrenme
└── tests/               # 34 birim testi (pytest)
```

## 3. Kurulum

**Windows:** `kurulum.bat`. Sanal ortam (`venv`) oluşturur, klasik hat paketlerini kurar ve kısa bir kontrol çalıştırır. Derin öğrenmeyi de denemek için: `kurulum.bat dl`.

**Elle kurulum** (Python 3.11 veya 3.12 önerilir):

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
python kontrol_et.py --hizli
```

> **Windows "Akıllı Uygulama Denetimi" / SmartScreen `.bat` dosyalarını engellerse:** Tarayıcıdan indirilen zip içindeki dosyalar "internetten geldi" diye işaretlenir. Zip'i açmadan önce zip'e sağ tıklayıp **Özellikler → "Engellemeyi kaldır" → Tamam** deyin ve sonra açın. Bir diğer yol, depoyu `git clone https://github.com/OmerF-CS/beyin-tumoru-bolutleme` ile indirmektir. Betikleri hiç kullanmadan, yukarıdaki komutları terminale yazarak da çalıştırabilirsiniz.

## 4. Veri seti

1. Kaggle'dan **LGG MRI Segmentation** veri setini indirin:
   https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation
2. İnen `archive.zip` dosyasını İndirilenler'de bırakmanız yeterli: `run_all.bat` (veya `python veri_hazirla.py`) onu bulup `data/` klasörüne açar. Zip'i kendiniz açtıysanız kod `kaggle_3m` klasörünü İndirilenler, Masaüstü veya Belgeler içinde de bulur.

Veri seti 110 hastadan 3929 kesit ve uzman maskeleri içerir (Buda vd., 2019). Görüntüler 256×256 piksel ve 3 kanallıdır (kontrast öncesi, FLAIR, kontrast sonrası). Başka bir yerdeyse betiklere `--data-dir YOL` verin. Türkçe karakterli yollar desteklenir.

## 5. Çalıştırma

```bash
python veri_hazirla.py     # Kaggle zip'ini data/ klasörüne açar (~1 dk)
python explore_data.py     # veri istatistikleri ve örnek görseller
python rf_egit.py          # Random Forest eğitimi (CPU, ~3,4 dk)
python ayar_3b.py          # komşu kesit ayarı, yalnızca doğrulama hastaları (~2 dk)
python evaluate.py         # tüm yöntemlerin test kümesinde karşılaştırılması (~3 dk)
python demo_app.py         # canlı demo
```

**Hasta bazlı bölme:** Hastalar %70 eğitim, %15 doğrulama, %15 test olarak ayrılır (78/16/16). Aynı hastanın kesitleri asla iki farklı kümeye düşmez. Bölme `results/split.csv` dosyasına yalnızca hasta kimlikleriyle kaydedilir ve her bilgisayarda aynı test hastaları kullanılır. Klasik yöntemlerin parametreleri sabittir; öğrenen tek bileşen olan Random Forest yalnızca eğitim hastalarıyla eğitilir ve eşiği doğrulama hastalarıyla seçilir.

## 6. Çıktılar

| Dosya | İçerik |
|---|---|
| `results/metrikler_ozet.csv` / `sonuclar.md` | **ana sonuç tablosu** (tüm yöntemler) |
| `results/metrikler_kesit.csv` | her test kesiti için metrikler |
| `results/figures/klasik_ara_adimlar.png` | klasik hattın 10 ara adımı |
| `results/figures/ornek_tahminler.png` | aynı kesitlerde yöntemlerin görsel karşılaştırması |
| `results/figures/metrik_karsilastirma.png` | metriklerin çubuk grafiği |
| `results/figures/dice_dagilimi.png` | kesit ve hasta bazlı Dice kutu grafikleri |
| `results/figures/oznitelik_onemi.png` | Random Forest öznitelik önemleri |
| `results/figures/rf_esik_secimi.png` | RF karar eşiğinin doğrulama kümesinde seçimi |
| `results/figures/hata_ornekleri.png` | en iyi yöntemin zorlandığı kesitler |
| `results/figures/veri_ornekleri.png`, `veri_dagilimi.png` | veri keşfi |
| `results/split.csv` | hasta → küme eşlemesi |

### Metrikler

- **Dice (tümörlü kesit):** uzman maskesinde tümör bulunan kesitlerde ortalama Dice (ana metrik).
- **Dice (hasta bazlı):** hastanın tüm kesitleri birleştirilerek 3B hacim üzerinden hesaplanır.
- **IoU, HD95:** örtüşme ve sınır hatası (piksel).
- **Tespit duyarlılığı / özgüllüğü:** kesit düzeyinde "tümör var mı?" sorusunun doğruluğu. Özgüllük, tümörsüz kesitlerde yanlış alarm vermeme oranıdır.

## 7. Canlı demo

```bash
python demo_app.py        # veya demo_baslat.bat  →  http://127.0.0.1:7860
```

- **Bölütle:** seçilen yöntemin sonucu (kırmızı), uzman maskesi (yeşil kontur) ve harita. Harita, klasik yöntemlerde asimetri haritası, Random Forest'ta olasılık haritasıdır.
- **Tüm yöntemleri karşılaştır:** aynı kesitte tüm yöntemler yan yana, Dice değerleriyle.
- **Ara adımları göster:** klasik hattın her adımı (maske, CLAHE, Otsu, K-ortalamalar, orta hat, asimetri, histerezis, Chan–Vese).
- **Tıklama modu:** giriş görüntüsünde tümörün üzerine tıklayın, tıklanan noktadan bölge büyütme yapılır. Tolerans kaydırıcısıyla sınırın nasıl değiştiğini canlı gösterebilirsiniz.
- Alttaki örnekler test hastalarındandır; Random Forest bu hastaları eğitimde görmedi.

**Sunum için önerilen akış:** büyük tümörlü örnek → "Ara adımları göster" → "Tüm yöntemleri karşılaştır" → tümörsüz örnek (yanlış alarm yok) → tıklama modu ve tolerans kaydırıcısı.

## 8. Test ve doğrulama

```bash
python kontrol_et.py          # yapay veriyle uçtan uca tam kontrol (veri seti gerekmez)
python -m pytest              # yalnızca birim testleri
```

`kontrol_et.py`, gerçek FLAIR kesitlerine benzeyen yapay bir veri seti üretir (kafa derisi, kafatası, gri/beyaz cevher, ventriküller, ödemli tümör). Ardından paketleri, birim testlerini, Random Forest eğitimini, değerlendirmeyi ve demoyu sınar. Asıl sonuçlara dokunmaz. Ayrıntılar: [TEST_REHBERI.md](TEST_REHBERI.md).

## 9. İsteğe bağlı: derin öğrenme karşılaştırması

Klasik yöntemleri derin öğrenmeyle kıyaslamak isterseniz üç U-Net modeli (sıfırdan U-Net, Attention U-Net, ResNet34 kodlayıcılı U-Net) hazırdır:

```bash
kurulum.bat dl            # PyTorch (GPU varsa CUDA) kurar
derin_ogrenme.bat         # 3 modeli eğitir ve tüm yöntemleri yeniden değerlendirir
```

`evaluate.py`, PyTorch kuruluysa ve `checkpoints/*_best.pt` varsa bu modelleri sonuç tablosuna kendiliğinden ekler. Derin öğrenme olmadan da projenin tamamı eksiksiz çalışır.

## 10. Teslim paketi

```bash
python paketle.py --ekle Rapor.docx Sunum.pptx
```

`teslim/BeyinTumoruBolutleme_teslim.zip` dosyası oluşur. İçinde kod, Random Forest modeli, sonuçlar, `split.csv` ve demo örnekleri bulunur. Veri seti ve `venv` pakete girmez.

Sunum `teslim_belgeleri/Beyin_Tumoru_Bolutleme_Birlesik_Sunum.pptx` dosyasındadır (21 slayt). Yöntemlerin ayrıntılı açıklaması, sık sorulan sorular ve terimler sözlüğü slaytların konuşmacı notlarındadır.

## 11. Sorun giderme

| Sorun | Çözüm |
|---|---|
| Windows `.bat` dosyasını engelliyor | Zip → Özellikler → "Engellemeyi kaldır", ya da `git clone` (§3) |
| `*_mask.tif bulunamadı` | Veri setini `data/`, İndirilenler veya Belgeler'e açın ya da `--data-dir` verin |
| Demo portu dolu | `python demo_app.py --port 7861` |
| Demoda Random Forest yok | Önce `python rf_egit.py` (veya `run_all.bat`) |
| RF eğitimi bellek hatası | `python rf_egit.py --ornek 100` |

## Kaynaklar

- Buda, M., Saha, A., Mazurowski, M. A. (2019). Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm. *Computers in Biology and Medicine*, 109, 218–225.
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. SMC*, 9(1), 62–66.
- Chan, T. F., Vese, L. A. (2001). Active contours without edges. *IEEE Trans. Image Processing*, 10(2), 266–277.
- Meyer, F., Beucher, S. (1990). Morphological segmentation. *J. Visual Communication and Image Representation*, 1(1), 21–46.
- Ojala, T., Pietikäinen, M., Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE TPAMI*, 24(7), 971–987.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. *Graphics Gems IV*, 474–485.

> Bu proje eğitim amaçlıdır; klinik tanı için kullanılamaz.
