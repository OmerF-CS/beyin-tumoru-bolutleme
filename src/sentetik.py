"""Test amaçlı yapay (sentetik) MR veri seti üretici.

Gerçek Kaggle LGG veri setiyle aynı klasör ve dosya adı yapısını üretir; böylece
tüm kod hattı (veri okuma, eğitim, değerlendirme, demo) veri seti indirilmeden
sınanabilir.

Görüntüler gerçek MR değildir, ama klasik yöntemleri anlamlı biçimde sınamak
için gerçek FLAIR kesitlerinin temel özelliklerini taklit eder:
  * siyah arka plan, parlak kafa derisi (yağ), koyu kafatası
  * gri/beyaz cevher dokusu, koyu ventriküller ve beyin omurilik sıvısı
  * tek yarıküreye yerleşmiş, sınırları bulanık, düzensiz biçimli
    hiperintens tümör + ödem bölgesi (maske = FLAIR anormalliği)
  * aynı hastanın komşu kesitlerinde büyüyüp küçülen tümör (3B tutarlılık)
  * hastadan hastaya parlaklık/kontrast farkı ve gürültü
Kanallar gerçek veriyle aynı sıradadır: R = kontrast öncesi, G = FLAIR,
B = kontrast sonrası.
"""
from pathlib import Path

import cv2
import numpy as np

from .data_utils import imwrite_any


def _smooth_noise(rng, size, sigma):
    n = rng.normal(0, 1, (size, size)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigma)
    return n / (n.std() + 1e-6)


def _ellipse_mask(size, center, axes, angle):
    m = np.zeros((size, size), np.uint8)
    cv2.ellipse(m, (int(center[0]), int(center[1])), (max(1, int(axes[0])), max(1, int(axes[1]))),
                angle, 0, 360, 1, -1)
    return m.astype(bool)


def _slice(rng, size, p, s_frac):
    """Tek bir kesit üretir. p: hastaya özgü sabit parametreler, s_frac: kesitin
    hacim içindeki konumu (0 = alt, 1 = üst)."""
    c = np.array([size / 2, size / 2]) + p["shift"]
    # Kafa boyutu kesit konumuna göre değişir (alt/üst kesitlerde küçük).
    scale = 0.55 + 0.45 * np.sin(np.pi * (0.1 + 0.85 * s_frac))
    ax_head = np.array([0.36 * size, 0.44 * size]) * scale
    ang = p["angle"]

    head = _ellipse_mask(size, c, ax_head, ang)
    skull_in = _ellipse_mask(size, c, ax_head - 7, ang)
    brain = _ellipse_mask(size, c, ax_head - 11, ang)

    flair = np.zeros((size, size), np.float32)
    t1 = np.zeros((size, size), np.float32)
    flair[head] = 165  # kafa derisi / yağ
    t1[head] = 190
    flair[skull_in] = 25  # kafatası
    t1[skull_in] = 20

    # Gri / beyaz cevher dokusu.
    tex = p["tex"]
    wm = tex > 0.2
    flair[brain] = np.where(wm[brain], 92, 112)
    t1[brain] = np.where(wm[brain], 125, 100)
    # Beyin kenarındaki BOS (koyu ince halka).
    edge = brain & ~_ellipse_mask(size, c, ax_head - 15, ang)
    flair[edge] = 55
    t1[edge] = 45

    # Ventriküller: orta hattın iki yanında simetrik, kesit ortasında büyük.
    vsize = max(0.0, np.sin(np.pi * s_frac)) ** 2
    if vsize > 0.15:
        rot = np.deg2rad(ang)
        for side in (-1, 1):
            off = np.array([side * 0.07 * size * np.cos(rot), side * 0.07 * size * np.sin(rot)])
            v = _ellipse_mask(size, c + off, (0.035 * size * vsize + 2, 0.11 * size * vsize + 2), ang)
            flair[v & brain] = 38
            t1[v & brain] = 35

    # Tümör (FLAIR'de hiperintens, T1'de hafif hipointens) + bulanık sınır.
    mask = np.zeros((size, size), np.uint8)
    t_prof = p["t_on"] and abs(s_frac - p["t_center"]) < p["t_half"]
    if t_prof:
        k = 1 - abs(s_frac - p["t_center"]) / p["t_half"]  # 0..1, ortada en büyük
        blob = np.zeros((size, size), np.float32)
        for (dx, dy, ra, rb, a) in p["lobes"]:
            r = p["t_r"] * (0.35 + 0.65 * k)
            m = _ellipse_mask(size, c + p["t_pos"] * scale + np.array([dx, dy]) * r, (ra * r, rb * r), a)
            blob = np.maximum(blob, m.astype(np.float32))
        blob = cv2.GaussianBlur(blob, (0, 0), 2.5)
        blob += 0.25 * p["t_noise"] * blob  # düzensiz kenar
        mask = ((blob > 0.5) & brain).astype(np.uint8)
        soft = np.clip(cv2.GaussianBlur(blob, (0, 0), 1.5), 0, 1) * brain
        flair = flair * (1 - soft) + p["t_int"] * soft
        t1 = t1 * (1 - 0.6 * soft) + 80 * 0.6 * soft

    # Hastaya özgü yoğunluk ölçeği ve gürültü.
    g = p["gain"]
    noise = p["noise"]
    flair = flair * g + rng.normal(0, noise, flair.shape)
    t1 = t1 * g + rng.normal(0, noise, t1.shape)
    t1c = t1 * 1.05 + rng.normal(0, noise * 0.5, t1.shape)
    bg = ~head
    img = np.stack([t1, flair, t1c], axis=-1)
    img[bg] = 0
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    return img, mask * 255


def make_synthetic_dataset(root, n_patients=12, n_slices=10, size=256, seed=0) -> Path:
    root = Path(root) / "kaggle_3m"
    rng = np.random.default_rng(seed)
    for pi in range(n_patients):
        pid = f"TCGA_SN_{1000 + pi}_20000101"
        d = root / pid
        d.mkdir(parents=True, exist_ok=True)
        side = rng.choice([-1, 1])
        p = {
            "shift": rng.uniform(-8, 8, 2),
            "angle": float(rng.uniform(-8, 8)),
            "tex": _smooth_noise(rng, size, 6),
            "t_on": bool(rng.random() < 0.9),
            "t_center": float(rng.uniform(0.4, 0.6)),
            "t_half": float(rng.uniform(0.2, 0.35)),
            "t_pos": np.array([side * rng.uniform(0.12, 0.22) * size, rng.uniform(-0.15, 0.15) * size]),
            "t_r": float(rng.uniform(0.04, 0.11) * size),
            "t_int": float(rng.uniform(165, 215)),
            "t_noise": _smooth_noise(rng, size, 3),
            "lobes": [(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(0.6, 1.0),
                       rng.uniform(0.6, 1.0), rng.uniform(0, 180)) for _ in range(int(rng.integers(1, 4)))],
            "gain": float(rng.uniform(0.8, 1.15)),
            "noise": float(rng.uniform(4, 9)),
        }
        for s in range(1, n_slices + 1):
            s_frac = (s - 0.5) / n_slices
            img, mask = _slice(rng, size, p, s_frac)
            imwrite_any(d / f"{pid}_{s}.tif", img[..., ::-1])  # diske BGR yazılır
            imwrite_any(d / f"{pid}_{s}_mask.tif", mask.astype(np.uint8))
    return root
