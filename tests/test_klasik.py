"""Klasik bilgisayarlı görü yöntemleri ve Random Forest testleri.

Testler, gerçek FLAIR kesitlerine benzeyen yapay görüntüler üzerinde çalışır.
"""
import numpy as np

from src import klasik as K
from src.metrics import dice

from .test_veri import _TmpDir


def _veri(n_patients=6, n_slices=10, seed=3):
    from src.data_utils import find_pairs, read_image, read_mask
    from src.sentetik import make_synthetic_dataset
    with _TmpDir() as d:
        make_synthetic_dataset(d, n_patients=n_patients, n_slices=n_slices, seed=seed)
        df = find_pairs(d)
        return [(read_image(r.image_path), read_mask(r.mask_path), r.patient) for _, r in df.iterrows()]


_CACHE = {}


def veri():
    if "v" not in _CACHE:
        _CACHE["v"] = _veri()
    return _CACHE["v"]


def _tumorlu():
    return [(i, m) for i, m, _ in veri() if m.sum() > 150]


def test_on_isleme_maskeleri():
    img, gt = _tumorlu()[0]
    p = K.on_isle(img)
    assert p.kafa.sum() > p.beyin.sum() > 0
    assert not (p.beyin.astype(bool) & ~p.kafa.astype(bool)).any()  # beyin ⊂ kafa
    assert gt[p.beyin.astype(bool)].sum() >= 0.9 * gt.sum()  # tümör beyin maskesinin içinde
    assert 0 <= p.flair.min() and p.flair.max() <= 1


def test_orta_hat_aynalama_simetrik():
    m = np.zeros((128, 128), np.uint8)
    import cv2
    cv2.ellipse(m, (64, 64), (30, 45), 0, 0, 360, 1, -1)
    c, th = K.orta_hat(m)
    assert abs(c[0] - 64) < 1 and abs(np.cos(th)) < 0.05  # dikey orta hat
    ayna = K.aynala(m.astype(np.float32), c, th)
    assert np.abs(ayna - m).mean() < 0.01  # simetrik şekil aynalanınca değişmez


def test_asimetri_tumorde_yuksek():
    img, gt = _tumorlu()[0]
    p = K.on_isle(img)
    a = K.asimetri_haritasi(p)
    icerde = a[gt.astype(bool)].mean()
    disarida = a[p.beyin.astype(bool) & ~gt.astype(bool)].mean()
    assert icerde > 3 * disarida


def test_klasik_yontemler_cikti_bicimi():
    img, _ = _tumorlu()[0]
    for ad, fn in [("otsu", K.yontem_otsu), ("kmeans", K.yontem_kmeans), ("asimetri", K.yontem_asimetri),
                   ("watershed", K.yontem_watershed), ("chan_vese", K.yontem_chan_vese)]:
        m = fn(img)
        assert m.shape == img.shape[:2] and m.dtype == np.uint8 and set(np.unique(m)) <= {0, 1}, ad


def test_klasik_hat_tumoru_bulur():
    ds = [dice(K.yontem_chan_vese(i), m) for i, m in _tumorlu()]
    assert np.median(ds) > 0.5


def test_bos_goruntude_bos_maske():
    z = np.zeros((256, 256, 3), np.uint8)
    for fn in [K.yontem_otsu, K.yontem_kmeans, K.yontem_asimetri, K.yontem_watershed, K.yontem_chan_vese]:
        assert fn(z).sum() == 0


def test_bolge_buyutme_tiklama():
    from scipy import ndimage as ndi
    img, gt = max(_tumorlu(), key=lambda t: t[1].sum())
    dt = ndi.distance_transform_edt(gt)
    y, x = np.unravel_index(dt.argmax(), dt.shape)
    assert dice(K.bolge_buyutme(img, (x, y), 0.15), gt) > 0.6


def test_ara_adimlar():
    img, _ = _tumorlu()[0]
    st = K.ara_adimlar(img)
    assert len(st) >= 8 and all(isinstance(t, str) for _, t in st)


def test_oznitelik_boyutu():
    img, _ = _tumorlu()[0]
    F = K.oznitelikler(K.on_isle(img))
    assert F.shape == (256, 256, len(K.OZNITELIK_ADLARI)) and np.isfinite(F).all()


def test_random_forest_ogrenir():
    from sklearn.ensemble import RandomForestClassifier
    from src.rf import ornekle, tahmin
    rng = np.random.default_rng(0)
    v = veri()
    hastalar = sorted({p for _, _, p in v})
    egitim = [(i, m) for i, m, p in v if p in hastalar[:4]]
    test = [(i, m) for i, m, p in v if p in hastalar[4:] and m.sum() > 150]
    X, y = zip(*[ornekle(i, m, rng, 150, 150, 40) for i, m in egitim])
    rf = RandomForestClassifier(n_estimators=20, max_depth=12, min_samples_leaf=20, n_jobs=-1, random_state=0)
    rf.fit(np.concatenate(X), np.concatenate(y))
    paket = {"model": rf, "esik": 0.6, "min_alan": 40}
    ds = [dice(tahmin(paket, i)[0], m) for i, m in test]
    assert np.mean(ds) > 0.6
