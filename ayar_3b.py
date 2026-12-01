"""Komşu kesit tutarlılığı parametrelerini DOĞRULAMA hastalarında seçer.

Random Forest ve Asimetri + Chan–Vese için ayrı ayrı:
  1. Doğrulama hastalarının bütün kesitlerinde yöntemi çalıştırır.
  2. (yaricap, min_alan, buyuk_alan) ızgarasını dener (bkz. src/hacim.py).
  3. Bütün kesitler üzerinden ortalama Dice'ı en yüksek yapan ayarı seçer.
     (Tümörsüz bir kesitte boş tahmin Dice = 1 sayılır; böylece hem tümörü
     doğru bölütlemek hem de tümörsüz kesitte alarm vermemek ödüllendirilir.)
  4. Seçilen ayarları checkpoints/hacim_ayar.json dosyasına yazar.

Test hastalarına bu aşamada hiç bakılmaz.

Kullanım:
    python ayar_3b.py
"""
import argparse
import itertools
import json
import time

import numpy as np

import config
from src.data_utils import load_or_create_split, read_image, read_mask
from src.hacim import hacimlere_uygula
from src.metrics import dice
from src.utils import tqdm
from src.yontemler import klasik_ve_rf

AYAR_DOSYASI = config.CHECKPOINT_DIR / "hacim_ayar.json"
YONTEMLER = ["rf", "chan_vese"]
IZGARA = {"yaricap": [3, 6, 10], "min_alan": [0, 50, 100, 200], "buyuk_alan": [400, 800, 1500, 10**9]}


def olc(tahminler, gercekler):
    d = np.array([dice(p, g) for p, g in zip(tahminler, gercekler)])
    tumorlu = np.array([g.sum() > 0 for g in gercekler])
    tespit = np.array([p.sum() >= config.MIN_TUMOR_PIXELS for p in tahminler])
    return {"dice_tum_kesitler": float(d.mean()), "dice_tumorlu_kesit": float(d[tumorlu].mean()),
            "tespit_duyarlilik": float(tespit[tumorlu].mean()), "tespit_ozgulluk": float((~tespit[~tumorlu]).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    args = ap.parse_args()
    t0 = time.time()
    df = load_or_create_split(args.data_dir, config.SPLIT_FILE, config.VAL_RATIO, config.TEST_RATIO, config.SEED)
    va = df[df.split == "val"].reset_index(drop=True)
    print(f"Doğrulama: {va.patient.nunique()} hasta, {len(va)} kesit")
    gercek = [read_mask(r.mask_path) for _, r in va.iterrows()]
    goruntu = [read_image(r.image_path) for _, r in va.iterrows()]
    fonks = klasik_ve_rf()
    sonuc = {}
    for m in YONTEMLER:
        if m not in fonks:
            print(f"{m}: yöntem yok (RF için önce rf_egit.py), atlanıyor")
            continue
        ham = []
        for img in tqdm(goruntu, desc=config.MODEL_LABELS[m], leave=False):
            p = fonks[m](img)
            ham.append(p if p.sum() >= config.MIN_TUMOR_PIXELS else np.zeros_like(p))
        once = olc(ham, gercek)
        # Başlangıç: süzgeçsiz hâl (buyuk_alan=0 -> her bileşen tutulur). Yalnızca
        # doğrulamada GERÇEKTEN iyileştiren bir ayar bunun yerini alır.
        en_iyi = ({"yaricap": 3, "min_alan": 0, "buyuk_alan": 0}, once)
        for r, a, b in itertools.product(*IZGARA.values()):
            if a >= b:
                continue
            par = {"yaricap": r, "min_alan": a, "buyuk_alan": b}
            s = olc(hacimlere_uygula(va, ham, **par), gercek)
            if s["dice_tum_kesitler"] > en_iyi[1]["dice_tum_kesitler"] + 1e-9:
                en_iyi = (par, s)
        par, sonra = en_iyi
        sonuc[m] = {"parametre": par, "dogrulama_once": once, "dogrulama_sonra": sonra}
        print(f"\n{config.MODEL_LABELS[m]}")
        print(f"  seçilen ayar: yarıçap={par['yaricap']} px, min alan={par['min_alan']} px, "
              f"büyük alan={par['buyuk_alan'] if par['buyuk_alan'] < 10**9 else 'yok'}")
        for ad in ["dice_tum_kesitler", "dice_tumorlu_kesit", "tespit_duyarlilik", "tespit_ozgulluk"]:
            print(f"  {ad:20s}: {once[ad]:.3f} -> {sonra[ad]:.3f}")
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    AYAR_DOSYASI.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAyarlar kaydedildi: {AYAR_DOSYASI}  ({(time.time() - t0) / 60:.1f} dk)")


if __name__ == "__main__":
    main()
