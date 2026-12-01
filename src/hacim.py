"""Komşu kesit tutarlılığı (2.5B son işleme).

Fikir: Gerçek bir tümör hacimseldir; ardışık birkaç kesitte, yaklaşık aynı
yerde görünür. Tek bir kesitte beliren ve komşu kesitlerde karşılığı olmayan
küçük lekeler büyük ihtimalle yanlış alarmdır (kafatası tabanı, göz çevresi,
damar parlaklıkları vb.).

Kural (her kesitteki her bağlı bileşen için):
  - alanı  >= buyuk_alan         -> kesin tümör sayılır, tutulur
  - alanı  <  min_alan           -> silinir
  - aksi halde, bileşen 'yaricap' piksel genişletildiğinde bir ÖNCEKİ veya
    SONRAKİ kesitin tahminiyle çakışıyorsa tutulur, çakışmıyorsa silinir.

Parametreler (yaricap, min_alan, buyuk_alan) ayar_3b.py ile yalnızca
DOĞRULAMA hastalarında seçilir; test hastalarına bakılmaz.

Not: Bu işlem bir hastanın bütün kesitlerini gerektirir. Demoda tek bir
görüntü yüklendiği için orada uygulanmaz; değerlendirmede (evaluate.py)
hasta hacimleri üzerinde uygulanır.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def hacim_tutarliligi(maskeler: list[np.ndarray], yaricap: int = 5, min_alan: int = 50,
                      buyuk_alan: int = 800) -> list[np.ndarray]:
    """Bir hastanın kesit sırasına göre dizilmiş tahmin maskelerini süzer."""
    n = len(maskeler)
    ikili = [(m > 0).astype(np.uint8) for m in maskeler]
    ker = _disk(max(1, yaricap))
    cikis = []
    for i, m in enumerate(ikili):
        if m.sum() == 0:
            cikis.append(m.copy())
            continue
        komsu = np.zeros_like(m)
        if i > 0:
            komsu |= ikili[i - 1]
        if i < n - 1:
            komsu |= ikili[i + 1]
        sayi, etiket, istat, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        yeni = np.zeros_like(m)
        for k in range(1, sayi):
            alan = istat[k, cv2.CC_STAT_AREA]
            if alan < min_alan:
                continue
            bilesen = (etiket == k).astype(np.uint8)
            if alan >= buyuk_alan or (cv2.dilate(bilesen, ker) & komsu).any():
                yeni |= bilesen
        cikis.append(yeni)
    return cikis


def hacimlere_uygula(df: pd.DataFrame, tahminler: list[np.ndarray], **parametre) -> list[np.ndarray]:
    """df satırlarıyla aynı sırada verilen tahminlere, hasta hasta uygular.

    df'nin 'patient' ve 'slice' sütunları olmalıdır; dönüş yine df sırasındadır.
    """
    df = df.reset_index(drop=True)
    sonuc: list[np.ndarray | None] = [None] * len(df)
    for _, grup in df.groupby("patient", sort=False):
        sira = grup.sort_values("slice").index.to_list()
        suzulmus = hacim_tutarliligi([tahminler[j] for j in sira], **parametre)
        for j, m in zip(sira, suzulmus):
            sonuc[j] = m
    return sonuc
