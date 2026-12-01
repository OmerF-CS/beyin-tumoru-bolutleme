"""Komşu kesit tutarlılığı (src/hacim.py) testleri."""
import numpy as np
import pandas as pd

from src.hacim import hacim_tutarliligi, hacimlere_uygula


def _kare(y, x, k=6):
    m = np.zeros((64, 64), np.uint8)
    m[y:y + k, x:x + k] = 1
    return m


def test_tek_kesitlik_leke_silinir_ardisik_tumor_kalir():
    bos = np.zeros((64, 64), np.uint8)
    tumor = [_kare(20, 20), _kare(21, 21), _kare(20, 22)]
    leke = _kare(50, 50, 4)
    seri = [bos, tumor[0], tumor[1] | leke, tumor[2], bos]
    out = hacim_tutarliligi(seri, yaricap=3, min_alan=0, buyuk_alan=10**9)
    assert out[2][50:54, 50:54].sum() == 0          # tek kesitlik leke silindi
    assert all(out[i].sum() == tumor[i - 1].sum() for i in (1, 3))
    assert out[2][21:27, 21:27].all()               # ardışık tümör korundu


def test_buyuk_bilesen_komsusuz_da_kalir_ve_bos_ayar_degistirmez():
    seri = [np.zeros((64, 64), np.uint8), _kare(10, 10, 30), np.zeros((64, 64), np.uint8)]
    assert hacim_tutarliligi(seri, yaricap=3, min_alan=0, buyuk_alan=500)[1].sum() == 900
    assert hacim_tutarliligi(seri, yaricap=3, min_alan=0, buyuk_alan=0)[1].sum() == 900


def test_hacimlere_uygula_sirayi_korur():
    df = pd.DataFrame({"patient": ["a", "a", "b"], "slice": [2, 1, 1]})
    tah = [_kare(5, 5), _kare(5, 5), _kare(40, 40)]
    out = hacimlere_uygula(df, tah, yaricap=2, min_alan=0, buyuk_alan=10**9)
    assert out[0].sum() == 36 and out[1].sum() == 36   # a: iki ardışık kesit
    assert out[2].sum() == 0                           # b: tek kesit, komşusu yok
