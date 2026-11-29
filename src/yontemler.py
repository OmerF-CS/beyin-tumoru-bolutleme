"""Tüm bölütleme yöntemlerinin tek bir kayıtta toplanması.

Değerlendirme (evaluate.py) ve demo (demo_app.py) yöntemleri buradan alır.
Her yöntem RGB uint8 görüntü alıp {0,1} maske döndüren bir fonksiyondur.
Derin öğrenme modelleri yalnızca PyTorch kuruluysa ve eğitilmiş model varsa
eklenir; klasik yöntemler her zaman kullanılabilir.
"""
from __future__ import annotations

import config
from . import klasik as K

KLASIK_FONKSIYONLAR = {
    "otsu": K.yontem_otsu,
    "kmeans": K.yontem_kmeans,
    "asimetri": K.yontem_asimetri,
    "watershed": K.yontem_watershed,
    "chan_vese": K.yontem_chan_vese,
}


def rf_paketi(path=None):
    """Eğitilmiş Random Forest paketini yükler; yoksa None."""
    path = path or (config.CHECKPOINT_DIR / "rf_model.joblib")
    if not path.exists():
        return None
    import joblib
    return joblib.load(path)


def klasik_ve_rf(rf_path=None) -> dict:
    """{anahtar: fonksiyon}: klasik yöntemler + (varsa) Random Forest."""
    out = dict(KLASIK_FONKSIYONLAR)
    paket = rf_paketi(rf_path)
    if paket is not None:
        from .rf import tahmin
        out["rf"] = lambda img, _p=paket: tahmin(_p, img)[0]
    return out


def torch_var_mi() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False
