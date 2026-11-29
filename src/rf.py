"""El yapımı öznitelikler + Random Forest ile piksel sınıflandırma.

Derin öğrenme değildir: öznitelikler (Gauss, Sobel, LoG, LBP doku, asimetri...)
src/klasik.py içinde elle tanımlanır; Random Forest yalnızca bu özniteliklerden
"tümör / normal doku" ayrımını öğrenir. Eğitim CPU'da birkaç dakika sürer.
"""
from __future__ import annotations

import numpy as np

from . import klasik as K


def ornekle(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
            n_tumor: int = 200, n_normal: int = 200, n_bos: int = 80):
    """Bir kesitten dengeli piksel örnekleri çıkarır: (X, y)."""
    p = K.on_isle(img)
    b = p.beyin.astype(bool)
    if b.sum() < 300:
        return None, None
    F = K.oznitelikler(p)
    t = mask.astype(bool) & b
    nrm = b & ~t
    idx_t = np.flatnonzero(t)
    idx_n = np.flatnonzero(nrm)
    if idx_t.size:
        # Normal örneklerin yarısı tümörün yakın çevresinden: sınırı öğrenmek için.
        import cv2
        yakin = cv2.dilate(t.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & nrm
        idx_y = np.flatnonzero(yakin)
        k_t = min(n_tumor, idx_t.size)
        k_y = min(n_normal // 2, idx_y.size)
        sel = [rng.choice(idx_t, k_t, replace=False),
               rng.choice(idx_y, k_y, replace=False) if k_y else np.array([], int),
               rng.choice(idx_n, min(n_normal - k_y, idx_n.size), replace=False)]
    else:
        sel = [rng.choice(idx_n, min(n_bos, idx_n.size), replace=False)]
    idx = np.concatenate(sel).astype(int)
    Xf = F.reshape(-1, F.shape[-1])
    return Xf[idx], t.ravel()[idx].astype(np.uint8)


def olasilik_haritasi(model, img: np.ndarray, p: K.OnIsleme | None = None) -> np.ndarray:
    p = p or K.on_isle(img)
    b = p.beyin.astype(bool)
    prob = np.zeros(b.shape, np.float32)
    if b.sum() < 300:
        return prob
    F = K.oznitelikler(p)
    prob[b] = model.predict_proba(F[b])[:, 1]
    import cv2
    return cv2.GaussianBlur(prob, (0, 0), 1.0) * b


def tahmin(paket: dict, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kayıtlı paketle (model + eşik) bir kesiti bölütler: (maske, olasılık)."""
    p = K.on_isle(img)
    prob = olasilik_haritasi(paket["model"], img, p)
    m = K.son_isleme((prob > paket["esik"]).astype(np.uint8), p.beyin, min_alan=paket.get("min_alan", 40))
    return m, prob
