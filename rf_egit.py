"""El yapımı öznitelikler + Random Forest piksel sınıflandırıcısının eğitimi.

Derin öğrenme ve GPU GEREKMEZ; CPU'da birkaç dakika sürer.

Adımlar:
  1. Eğitim hastalarının kesitlerinden dengeli piksel örnekleri toplanır
     (tümör, tümör çevresi, normal doku, tümörsüz kesitler).
  2. Her piksel için 15 el yapımı öznitelik çıkarılır (bkz. src/klasik.py).
  3. Random Forest eğitilir.
  4. Karar eşiği DOĞRULAMA hastalarında Dice'ı en yüksek yapan değer olarak
     seçilir (test kümesine bakılmaz).
  5. Model checkpoints/rf_model.joblib olarak, öznitelik önemleri
     results/figures/oznitelik_onemi.png olarak kaydedilir.

Kullanım:
    python rf_egit.py
    python rf_egit.py --agac 100 --max-train-patients 30
"""
import argparse
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import config
from src import klasik as K
from src.data_utils import load_or_create_split, read_image, read_mask
from src.rf import olasilik_haritasi, ornekle
from src.utils import tqdm

RF_PATH = config.CHECKPOINT_DIR / "rf_model.joblib"


def main():
    ap = argparse.ArgumentParser(description="Random Forest piksel sınıflandırıcı eğitimi")
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--agac", type=int, default=60, help="Ağaç sayısı")
    ap.add_argument("--derinlik", type=int, default=16, help="En fazla ağaç derinliği")
    ap.add_argument("--ornek", type=int, default=200, help="Tümörlü kesit başına tümör pikseli örneği")
    ap.add_argument("--max-train-patients", type=int, default=None, help="Hızlı test için hasta sınırı")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    t_start = time.time()
    rng = np.random.default_rng(args.seed)
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_or_create_split(args.data_dir, config.SPLIT_FILE, config.VAL_RATIO, config.TEST_RATIO, config.SEED)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if args.max_train_patients:
        keep = rng.choice(sorted(tr.patient.unique()), min(args.max_train_patients, tr.patient.nunique()), replace=False)
        tr = tr[tr.patient.isin(keep)]
        vkeep = rng.choice(sorted(va.patient.unique()), max(1, min(va.patient.nunique(), args.max_train_patients // 4)),
                           replace=False)
        va = va[va.patient.isin(vkeep)]
    print(f"Eğitim: {tr.patient.nunique()} hasta, {len(tr)} kesit | Doğrulama: {va.patient.nunique()} hasta, {len(va)} kesit")

    # ---------------------------------------------------------------- 1-2. örnekleme + öznitelik
    Xs, ys = [], []
    for _, row in tqdm(tr.iterrows(), total=len(tr), desc="Öznitelik çıkarımı"):
        X, y = ornekle(read_image(row.image_path), read_mask(row.mask_path), rng,
                       n_tumor=args.ornek, n_normal=args.ornek, n_bos=max(20, args.ornek * 2 // 5))
        if X is not None:
            Xs.append(X)
            ys.append(y)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    print(f"Örnek sayısı: {len(y)} piksel ({int(y.sum())} tümör, {int((1 - y).sum())} normal), "
          f"{X.shape[1]} öznitelik")

    # ---------------------------------------------------------------- 3. eğitim
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=args.agac, max_depth=args.derinlik, min_samples_leaf=40,
                                max_features="sqrt", max_samples=0.3, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=args.seed)
    rf.fit(X, y)
    print(f"Random Forest eğitildi ({time.time() - t0:.0f} sn)")

    # ---------------------------------------------------------------- 4. eşik seçimi (doğrulama)
    esikler = np.round(np.arange(0.30, 0.91, 0.05), 2)
    tp = np.zeros(len(esikler))
    fp = np.zeros(len(esikler))
    fn = np.zeros(len(esikler))
    for _, row in tqdm(va.iterrows(), total=len(va), desc="Doğrulama"):
        img, gt = read_image(row.image_path), read_mask(row.mask_path).astype(bool)
        p = K.on_isle(img)
        prob = olasilik_haritasi(rf, img, p)
        for i, t in enumerate(esikler):
            m = K.son_isleme((prob > t).astype(np.uint8), p.beyin).astype(bool)
            tp[i] += (m & gt).sum()
            fp[i] += (m & ~gt).sum()
            fn[i] += (~m & gt).sum()
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    best = int(np.argmax(dice))
    print("Doğrulama Dice (eşiğe göre): " + "  ".join(f"{t:.2f}:{d:.3f}" for t, d in zip(esikler, dice)))
    print(f"Seçilen eşik: {esikler[best]:.2f} (doğrulama global Dice = {dice[best]:.3f})")

    # ---------------------------------------------------------------- 5. kaydet + öznitelik önemi
    paket = {"model": rf, "esik": float(esikler[best]), "min_alan": 40, "val_dice": float(dice[best]),
             "oznitelik_adlari": K.OZNITELIK_ADLARI, "n_ornek": int(len(y))}
    joblib.dump(paket, RF_PATH, compress=3)
    print(f"Model kaydedildi: {RF_PATH} ({RF_PATH.stat().st_size / 1e6:.1f} MB)")

    imp = rf.feature_importances_
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(np.array(K.OZNITELIK_ADLARI)[order], imp[order], color="#457B9D")
    ax.set_xlabel("Önem (ortalama safsızlık azalması)")
    ax.set_title("Random Forest: öznitelik önemleri")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "oznitelik_onemi.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(esikler, dice, "o-", color="#E63946")
    ax.axvline(esikler[best], ls="--", color="#8D99AE")
    ax.set_xlabel("Karar eşiği")
    ax.set_ylabel("Doğrulama Dice")
    ax.set_title("RF karar eşiğinin seçimi (doğrulama kümesi)")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "rf_esik_secimi.png", dpi=150)
    plt.close()
    print(f"Toplam süre: {(time.time() - t_start) / 60:.1f} dk")


if __name__ == "__main__":
    main()
