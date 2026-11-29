"""Klasik bilgisayarlı görü yöntemleriyle beyin tümörü bölütleme.

Bu modül derin öğrenme KULLANMAZ; yalnızca numpy, OpenCV, SciPy ve
scikit-image ile çalışır. Her adım Bilgisayarlı Görü dersinin bir konusuna
karşılık gelir:

  Ön işleme
    kafa_maskesi        -> eşikleme, morfoloji (kapama, delik doldurma), bağlı bileşen
    beyin_maskesi       -> morfolojik aşındırma (kafa derisi/kafatası halkasını atma)
    normalize           -> gri seviye dönüşümü (yüzdelik tabanlı kontrast germe)
    clahe               -> uyarlamalı histogram eşitleme
  Aday bölge çıkarımı
    otsu_aday           -> çok seviyeli Otsu eşikleme
    kmeans_aday         -> K-ortalamalar kümeleme ile bölütleme
    asimetri_haritasi   -> moment tabanlı orta hat + aynalama (geometrik dönüşüm)
    _parlak_ve_asimetrik-> asimetri tohumu + histerezis (çift eşik) bölge büyütme
  Sınır iyileştirme
    chan_vese_iyilestir -> aktif kontur / seviye kümesi (Chan–Vese)
    watershed_iyilestir -> işaretleyicili watershed (bölge tabanlı)
  Etkileşimli
    bolge_buyutme       -> tohum noktasından bölge büyütme
  Öznitelik çıkarımı (Random Forest için, bkz. src/rf.py)
    oznitelikler        -> Gauss, gradyan (Sobel), LoG, yerel std, LBP doku, asimetri...

Tüm yöntemler RGB uint8 (H, W, 3) görüntü alır ve {0,1} uint8 (H, W) maske döndürür.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import local_binary_pattern
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.segmentation import morphological_chan_vese, watershed

FLAIR = 1  # görüntünün orta kanalı FLAIR sekansıdır


# ==========================================================================
# Yardımcılar
# ==========================================================================
def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def en_buyuk_bilesen(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=np.uint8)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == k).astype(np.uint8)


def kucukleri_sil(mask: np.ndarray, min_alan: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_alan
    return keep[lab].astype(np.uint8)


def son_isleme(mask: np.ndarray, beyin: np.ndarray, min_alan: int = 40) -> np.ndarray:
    """Morfolojik açma + delik doldurma + küçük bileşenleri silme."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _disk(1))
    m = ndi.binary_fill_holes(m).astype(np.uint8) & beyin.astype(np.uint8)
    return kucukleri_sil(m, min_alan)


# ==========================================================================
# 1. Ön işleme
# ==========================================================================
def kafa_maskesi(img: np.ndarray) -> np.ndarray:
    """Arka plandan kafayı ayırır: eşikleme -> kapama -> delik doldurma -> en büyük bileşen."""
    g = cv2.GaussianBlur(img.max(axis=2), (5, 5), 0)
    t = max(8.0, 0.08 * float(np.percentile(g, 99.5)))
    m = (g > t).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(3))
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    return en_buyuk_bilesen(m)


def beyin_maskesi(kafa: np.ndarray, flair: np.ndarray | None = None) -> np.ndarray:
    """Kafa derisi ve kafatası halkasını atmak için kafa maskesini aşındırır.

    Aşındırma miktarı kafa boyutuyla orantılıdır. FLAIR verilirse, aşındırma
    sonrasında kenara yapışık kalan parlak kafa derisi parçaları da temizlenir.
    """
    area = int(kafa.sum())
    if area < 200:
        return np.zeros_like(kafa)
    r = max(4, int(round(0.055 * np.sqrt(area))))
    b = cv2.erode(kafa.astype(np.uint8), _disk(r))
    if flair is not None and b.any():
        # Kenar şeridinde (dış 4 px) çok parlak pikseller kafa derisi kalıntısıdır.
        ring = b & ~cv2.erode(b, _disk(4)).astype(bool)
        hi = np.percentile(flair[b.astype(bool)], 97)
        b = (b.astype(bool) & ~(ring & (flair > hi))).astype(np.uint8)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, _disk(2))
    return en_buyuk_bilesen(b)


def normalize(ch: np.ndarray, beyin: np.ndarray) -> np.ndarray:
    """Beyin içindeki %1–%99 yüzdeliklerine göre [0, 1] aralığına germe.

    MR yoğunluklarının standart birimi yoktur; bu dönüşüm hastalar ve cihazlar
    arasındaki parlaklık/kontrast farkını azaltır.
    """
    x = ch.astype(np.float32)
    v = x[beyin.astype(bool)]
    if v.size < 50:
        return np.zeros_like(x)
    lo, hi = np.percentile(v, [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-3), 0, 1) * beyin


def clahe(gray01: np.ndarray, beyin: np.ndarray, clip: float = 2.0) -> np.ndarray:
    u8 = (np.clip(gray01, 0, 1) * 255).astype(np.uint8)
    out = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(u8)
    return out.astype(np.float32) / 255 * beyin


@dataclass
class OnIsleme:
    img: np.ndarray
    kafa: np.ndarray
    beyin: np.ndarray
    flair: np.ndarray  # normalize edilmiş FLAIR, [0, 1]
    flair_d: np.ndarray  # gürültüsü azaltılmış (medyan + Gauss)
    kanallar: np.ndarray  # (H, W, 3) normalize kanallar
    ekstra: dict = field(default_factory=dict)


def on_isle(img: np.ndarray) -> OnIsleme:
    kafa = kafa_maskesi(img)
    beyin = beyin_maskesi(kafa, img[..., FLAIR])
    kan = np.stack([normalize(img[..., c], beyin) for c in range(3)], axis=-1)
    fl = kan[..., FLAIR]
    fl_d = cv2.medianBlur((fl * 255).astype(np.uint8), 5).astype(np.float32) / 255
    fl_d = cv2.GaussianBlur(fl_d, (0, 0), 1.0) * beyin
    return OnIsleme(img, kafa, beyin, fl, fl_d, kan)


# ==========================================================================
# 2. Aday bölge çıkarımı
# ==========================================================================
def otsu_aday(p: OnIsleme, sinif: int = 3) -> np.ndarray:
    """Beyin içinde çok seviyeli Otsu; en parlak sınıf aday tümördür."""
    b = p.beyin.astype(bool)
    v = p.flair_d[b]
    if v.size < 100:
        return np.zeros_like(p.beyin)
    try:
        t = threshold_multiotsu(v, classes=sinif)[-1]
    except ValueError:
        t = threshold_otsu(v)
    return ((p.flair_d > t) & b).astype(np.uint8)


def kmeans_aday(p: OnIsleme, k: int = 4) -> np.ndarray:
    """Beyin pikselleri (FLAIR, yerel ortalama) uzayında K-ortalamalar; en parlak küme adaydır."""
    b = p.beyin.astype(bool)
    if b.sum() < 100:
        return np.zeros_like(p.beyin)
    yerel = cv2.blur(p.flair_d, (7, 7))
    X = np.stack([p.flair_d[b], yerel[b]], axis=1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    cv2.setRNGSeed(0)
    _, lab, cen = cv2.kmeans(X, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    top = int(np.argmax(cen[:, 0]))
    m = np.zeros(p.beyin.shape, np.uint8)
    m[b] = (lab.ravel() == top).astype(np.uint8)
    return m


def orta_hat(beyin: np.ndarray):
    """Beyin maskesinin momentlerinden ağırlık merkezi ve orta hat açısını bulur.

    Eksenel kesitte beyin ön-arka yönde uzundur; asal eksen orta hatta
    yaklaşık paraleldir. Asal eksen belirsizse (yuvarlak kesit) dikey kabul edilir.
    """
    m = cv2.moments(beyin.astype(np.uint8), binaryImage=True)
    if m["m00"] < 1:
        h, w = beyin.shape
        return (w / 2, h / 2), np.pi / 2
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    mu20, mu02, mu11 = m["mu20"], m["mu02"], m["mu11"]
    theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)  # asal eksenin x eksenine açısı
    eksantrik = np.hypot(mu20 - mu02, 2 * mu11) / max(mu20 + mu02, 1e-6)
    if eksantrik < 0.05:
        theta = np.pi / 2
    # Orta hat dikeye yakın olmalı; ±25°'den fazla sapma varsa dikey al.
    d = (theta - np.pi / 2 + np.pi / 2) % np.pi - np.pi / 2
    if abs(d) > np.deg2rad(25):
        theta = np.pi / 2
    return (cx, cy), theta


def aynala(x: np.ndarray, merkez, theta) -> np.ndarray:
    """Görüntüyü, merkezden geçen ve x eksenine theta açısı yapan doğruya göre aynalar."""
    c2, s2 = np.cos(2 * theta), np.sin(2 * theta)
    R = np.array([[c2, s2], [s2, -c2]], np.float32)
    c = np.array(merkez, np.float32)
    M = np.hstack([R, (c - R @ c)[:, None]]).astype(np.float32)
    h, w = x.shape[:2]
    return cv2.warpAffine(x.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


def asimetri_haritasi(p: OnIsleme, sigma: float = 3.0) -> np.ndarray:
    """Sağlıklı beyin yaklaşık simetriktir; tümör tek tarafta parlaklık farkı yaratır.

    FLAIR görüntüsü orta hatta göre aynalanır ve (yumuşatılmış) farkın pozitif
    kısmı alınır: bir taraf karşı tarafından ne kadar parlaksa değer o kadar büyüktür.
    """
    merkez, theta = orta_hat(p.beyin)
    f = cv2.GaussianBlur(p.flair_d, (0, 0), sigma)
    fa = aynala(f, merkez, theta)
    ba = aynala(p.beyin.astype(np.float32), merkez, theta) > 0.5
    a = np.clip(f - fa, 0, None) * (p.beyin.astype(bool) & ba)
    p.ekstra["orta_hat"] = (merkez, theta)
    return a.astype(np.float32)


# ==========================================================================
# 3. Klasik hat: aday + sınır iyileştirme
# ==========================================================================
def _parlak_ve_asimetrik(p: OnIsleme, asim: np.ndarray) -> np.ndarray:
    """Aday tümör bölgesi: asimetri tohumu + histerezis (çift eşik) büyütme.

    1. Tohum: hem belirgin asimetrik (bir taraf karşısından parlak) hem de beynin
       en parlak %20'sinde olan pikseller; en büyük bileşen alınır.
    2. Histerezis: tohuma bağlı ve 'beyin medyanı ile tohum ortalamasının tam
       ortası'ndan parlak tüm pikseller eklenir. Böylece ödemli, bulanık sınırlı
       bölgenin tamamı yakalanırken normal gri cevher dışarıda kalır.
    3. Doğrulama: büyüyen bölgenin ortalama asimetrisi düşükse (simetrik normal
       doku) aday reddedilir. Tümör olmayan kesitlerde boş maske döner.
    """
    b = p.beyin.astype(bool)
    bos = np.zeros_like(p.beyin)
    if b.sum() < 300:
        return bos
    amax = float(asim.max())
    if amax < 0.12:  # anlamlı asimetri yok
        return bos
    A = asim > max(0.10, 0.4 * amax)
    parlak = p.flair_d > np.percentile(p.flair_d[b], 80)
    tohum = cv2.morphologyEx((A & parlak).astype(np.uint8), cv2.MORPH_OPEN, _disk(1))
    tohum = en_buyuk_bilesen(tohum)
    if tohum.sum() < 15:
        return bos
    med = float(np.median(p.flair_d[b]))
    cekirdek = float(p.flair_d[tohum.astype(bool)].mean())
    if cekirdek - med < 0.18:  # aday, beynin genelinden yeterince parlak değil
        return bos
    alt = med + 0.5 * (cekirdek - med)
    n, lab = cv2.connectedComponents(((p.flair_d > alt) & b).astype(np.uint8), connectivity=8)
    ids = np.unique(lab[tohum.astype(bool)])
    buyuk = np.isin(lab, ids[ids > 0]).astype(np.uint8)
    p.ekstra["esik_alt"] = alt
    sonuc = son_isleme(buyuk | tohum, p.beyin, min_alan=30)
    # Büyüyen bölge bir bütün olarak da asimetrik olmalı. Normal gri cevhere
    # taşan (simetrik) bölgelerde ortalama asimetri düşüktür -> tümör yok.
    if not sonuc.any() or float(asim[sonuc.astype(bool)].mean()) < 0.10:
        return bos
    return sonuc


def chan_vese_iyilestir(p: OnIsleme, aday: np.ndarray, iterasyon: int = 25, pay: int = 12) -> np.ndarray:
    """Morfolojik Chan–Vese aktif konturu: adaydan başlar, iç ve dış bölgelerin
    ortalama yoğunluklarından sapmayı en aza indirecek biçimde sınırı düzeltir.

    Kontur, normal dokuya taşmasın diye (a) yoğunluk, beyin medyanı ile aday
    ortalaması arasına ölçeklenmiş bir görüntüde çalışır ve (b) adayın birkaç
    piksel genişletilmiş hâliyle sınırlandırılır.
    """
    if not aday.any():
        return aday
    b = p.beyin.astype(bool)
    med = float(np.median(p.flair_d[b]))
    ort = float(p.flair_d[aday.astype(bool)].mean())
    g = np.clip((p.flair_d - med) / max(ort - med, 1e-3), 0, 1.2)
    ys, xs = np.nonzero(aday)
    h, w = aday.shape
    y0, y1 = max(0, ys.min() - pay), min(h, ys.max() + pay + 1)
    x0, x1 = max(0, xs.min() - pay), min(w, xs.max() + pay + 1)
    roi = g[y0:y1, x0:x1]
    init = aday[y0:y1, x0:x1].astype(np.int8)
    ls = morphological_chan_vese(roi, num_iter=iterasyon, init_level_set=init, smoothing=2).astype(bool)
    # Seviye kümesi etiketleri ters dönebilir: 1 = daha parlak bölge olmalı.
    if ls.any() and (~ls).any() and roi[ls].mean() < roi[~ls].mean():
        ls = ~ls
    out = np.zeros_like(aday)
    out[y0:y1, x0:x1] = ls
    out = out & cv2.dilate(aday, _disk(4)) & p.beyin
    n, lab = cv2.connectedComponents(out.astype(np.uint8))
    keep = np.unique(lab[aday.astype(bool) & (lab > 0)])
    out = np.isin(lab, keep[keep > 0]).astype(np.uint8)
    return son_isleme(out, p.beyin)


def watershed_iyilestir(p: OnIsleme, aday: np.ndarray) -> np.ndarray:
    """İşaretleyicili watershed: kesin ön plan (aşındırılmış aday) ve kesin arka
    plan (genişletilmiş adayın dışı) işaretlenir; sınır gradyan büyüklüğünün
    'su bölümü' çizgisine yerleşir."""
    if not aday.any():
        return aday
    fg = cv2.erode(aday, _disk(2))
    if not fg.any():
        fg = aday
    bg = (cv2.dilate(aday, _disk(10)) == 0) | ~p.beyin.astype(bool)
    markers = np.zeros(aday.shape, np.int32)
    markers[bg] = 1
    markers[fg.astype(bool)] = 2
    gx = cv2.Sobel(p.flair_d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(p.flair_d, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    lab = watershed(grad, markers)
    return son_isleme((lab == 2).astype(np.uint8), p.beyin)


# ==========================================================================
# 4. Dışa açık yöntemler (değerlendirme ve demo bunları kullanır)
# ==========================================================================
def yontem_otsu(img: np.ndarray) -> np.ndarray:
    """Sadece çok seviyeli Otsu + en büyük bileşen (en basit klasik yöntem)."""
    p = on_isle(img)
    m = en_buyuk_bilesen(son_isleme(otsu_aday(p), p.beyin))
    return m if m.sum() >= 40 else np.zeros_like(m)


def yontem_kmeans(img: np.ndarray) -> np.ndarray:
    p = on_isle(img)
    m = en_buyuk_bilesen(son_isleme(kmeans_aday(p), p.beyin))
    return m if m.sum() >= 40 else np.zeros_like(m)


def yontem_asimetri(img: np.ndarray) -> np.ndarray:
    """Asimetri tohumu + histerezis büyütme (sınır iyileştirmesiz)."""
    p = on_isle(img)
    return son_isleme(_parlak_ve_asimetrik(p, asimetri_haritasi(p)), p.beyin)


def yontem_chan_vese(img: np.ndarray) -> np.ndarray:
    """Tam klasik hat: ön işleme -> asimetri tohumu + histerezis -> Chan–Vese aktif kontur."""
    p = on_isle(img)
    aday = _parlak_ve_asimetrik(p, asimetri_haritasi(p))
    return chan_vese_iyilestir(p, aday)


def yontem_watershed(img: np.ndarray) -> np.ndarray:
    """Tam klasik hat, sınır iyileştirmesi watershed ile."""
    p = on_isle(img)
    aday = _parlak_ve_asimetrik(p, asimetri_haritasi(p))
    return watershed_iyilestir(p, aday)


def bolge_buyutme(img: np.ndarray, tohum_xy, tolerans: float = 0.15) -> np.ndarray:
    """Etkileşimli bölütleme: kullanıcının tıkladığı noktadan başlayarak, tohum
    yoğunluğundan en fazla `tolerans` kadar koyu olan komşu pikselleri ekler
    (daha parlak pikseller her zaman eklenir; tümör çekirdeği daha parlak olabilir)."""
    p = on_isle(img)
    h, w = p.beyin.shape
    x, y = int(np.clip(tohum_xy[0], 0, w - 1)), int(np.clip(tohum_xy[1], 0, h - 1))
    f = (cv2.GaussianBlur(p.flair_d, (0, 0), 1.5) * 255).astype(np.uint8)
    f[~p.beyin.astype(bool)] = 0
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    lo = int(max(1, tolerans * 255))
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    cv2.floodFill(f.copy(), ff_mask, (x, y), 255, loDiff=lo, upDiff=255, flags=flags)
    m = (ff_mask[1:-1, 1:-1] > 0).astype(np.uint8) & p.beyin
    # Bölge beynin büyük kısmına taştıysa tolerans fazla yüksektir.
    if m.sum() > 0.5 * p.beyin.sum():
        return np.zeros_like(m)
    return son_isleme(m, p.beyin, min_alan=10)


def ara_adimlar(img: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """Klasik hattın ara adımlarını (görselleştirme için) döndürür.

    Her öğe (görüntü, başlık); görüntüler [0,1] gri veya RGB uint8'dir.
    """
    p = on_isle(img)
    asim = asimetri_haritasi(p)
    otsu = otsu_aday(p)
    km = kmeans_aday(p)
    aday = _parlak_ve_asimetrik(p, asim)
    cv_m = chan_vese_iyilestir(p, aday)
    a_vis = asim / max(float(asim.max()), 1e-6)

    def ov(mask, color=(255, 60, 60)):
        base = (np.stack([p.flair] * 3, -1) * 255).astype(np.uint8)
        if mask.any():
            base[mask.astype(bool)] = (0.55 * base[mask.astype(bool)] + 0.45 * np.array(color)).astype(np.uint8)
        return base

    (cx, cy), th = p.ekstra.get("orta_hat", ((0, 0), np.pi / 2))
    mid = (np.stack([p.flair] * 3, -1) * 255).astype(np.uint8)
    L = 200
    cv2.line(mid, (int(cx - L * np.cos(th)), int(cy - L * np.sin(th))),
             (int(cx + L * np.cos(th)), int(cy + L * np.sin(th))), (255, 220, 0), 1)
    return [
        (img[..., FLAIR], "1. FLAIR kanalı"),
        (ov(p.kafa, (80, 160, 255)), "2. Kafa maskesi (eşik + morfoloji)"),
        (ov(p.beyin, (80, 200, 120)), "3. Beyin maskesi (aşındırma)"),
        (clahe(p.flair, p.beyin), "4. Normalizasyon + CLAHE"),
        (ov(otsu), "5. Çok seviyeli Otsu adayı"),
        (ov(km, (255, 170, 0)), "6. K-ortalamalar adayı"),
        (mid, "7. Orta hat (momentler)"),
        (a_vis, "8. Asimetri haritası"),
        (ov(aday), "9. Asimetri tohumu + histerezis"),
        (ov(cv_m), "10. Chan–Vese sonucu"),
    ]


# ==========================================================================
# 5. Random Forest için piksel öznitelikleri
# ==========================================================================
OZNITELIK_ADLARI = [
    "T1 öncesi (norm.)", "FLAIR (norm.)", "T1 sonrası (norm.)",
    "FLAIR Gauss σ=1", "FLAIR Gauss σ=2", "FLAIR Gauss σ=4",
    "Gradyan büyüklüğü (Sobel)", "LoG σ=2", "LoG σ=4",
    "Yerel std 7×7 (doku)", "LBP (doku)", "Asimetri",
    "CLAHE FLAIR", "Kenara uzaklık", "Yerel bağlam (15×15 − medyan)",
]


def oznitelikler(p: OnIsleme) -> np.ndarray:
    """Her piksel için el yapımı öznitelikler: (H, W, F) float32."""
    fl = p.flair_d
    b = p.beyin.astype(bool)
    g1 = cv2.GaussianBlur(fl, (0, 0), 1)
    g2 = cv2.GaussianBlur(fl, (0, 0), 2)
    g4 = cv2.GaussianBlur(fl, (0, 0), 4)
    gx = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    log2 = ndi.gaussian_laplace(fl, 2).astype(np.float32)
    log4 = ndi.gaussian_laplace(fl, 4).astype(np.float32)
    m1 = cv2.blur(fl, (7, 7))
    m2 = cv2.blur(fl * fl, (7, 7))
    std = np.sqrt(np.clip(m2 - m1 * m1, 0, None))
    lbp = local_binary_pattern((fl * 255).astype(np.uint8), P=8, R=1, method="uniform").astype(np.float32) / 9
    asim = asimetri_haritasi(p)
    cl = clahe(p.flair, p.beyin)
    dist = ndi.distance_transform_edt(b).astype(np.float32)
    dist /= max(float(dist.max()), 1.0)
    med = float(np.median(fl[b])) if b.any() else 0.0
    ctx = cv2.blur(fl, (15, 15)) - med
    F = np.stack([p.kanallar[..., 0], p.kanallar[..., 1], p.kanallar[..., 2], g1, g2, g4, grad,
                  log2, log4, std, lbp, asim, cl, dist, ctx], axis=-1).astype(np.float32)
    F[~b] = 0
    return F
