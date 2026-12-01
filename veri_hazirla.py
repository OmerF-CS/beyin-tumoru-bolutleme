"""Kaggle'dan indirilen veri seti zip'ini bulup proje içindeki data/ klasörüne açar.

Zip'i elle açmaya gerek kalmaz: Kaggle "LGG MRI Segmentation" sayfasından inen
dosya (genellikle archive.zip) İndirilenler'de durması yeterlidir.

  - Veri zaten hazırsa (data/kaggle_3m veya başka bir yerde açılmış kaggle_3m)
    hiçbir şey yapmaz.
  - Zip'in içinde veri setinin iki kopyası vardır (kaggle_3m/ ve
    lgg-mri-segmentation/kaggle_3m/); yalnızca birini açar (~1 GB disk).

Kullanım:
    python veri_hazirla.py
    python veri_hazirla.py --zip "C:/Users/ad/Downloads/archive.zip"
"""
import argparse
import sys
import zipfile
from pathlib import Path

import config

HEDEF = config.ROOT / "data"


def hasta_sayisi(klasor: Path) -> int:
    return sum(1 for p in klasor.glob("TCGA_*") if p.is_dir())


def zip_ara() -> list[Path]:
    home = Path.home()
    yerler = [config.ROOT, config.ROOT.parent] + [home / d for d in ("Downloads", "İndirilenler", "Desktop",
                                                                      "Masaüstü", "Documents", "Belgeler")]
    bulunan, gorulen = [], set()
    for y in yerler:
        if not y.is_dir() or y in gorulen:
            continue
        gorulen.add(y)
        for z in sorted(y.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True):
            bulunan.append(z)
    return bulunan


def kaggle_on_eki(z: zipfile.ZipFile) -> str | None:
    """Zip içinde TCGA_ hasta klasörlerini içeren en kısa 'kaggle_3m/' yolunu döndürür."""
    onekler = set()
    for ad in z.namelist():
        parca = ad.split("/")
        for i, p in enumerate(parca[:-1]):
            if p == "kaggle_3m" and i + 1 < len(parca) and parca[i + 1].startswith("TCGA_"):
                onekler.add("/".join(parca[: i + 1]) + "/")
                break
    return min(onekler, key=len) if onekler else None


def ac(zip_yolu: Path) -> bool:
    try:
        z = zipfile.ZipFile(zip_yolu)
    except (zipfile.BadZipFile, OSError) as e:
        print(f"  {zip_yolu.name}: açılamadı ({e})")
        return False
    with z:
        onek = kaggle_on_eki(z)
        if onek is None:
            return False
        uyeler = [i for i in z.infolist() if i.filename.startswith(onek) and not i.is_dir()]
        toplam = sum(i.file_size for i in uyeler)
        hedef = HEDEF / "kaggle_3m"
        print(f"Veri seti zip'i bulundu: {zip_yolu}")
        print(f"  {len(uyeler)} dosya ({toplam / 1e6:.0f} MB) -> {hedef}")
        yazilan = 0
        for k, info in enumerate(uyeler, 1):
            goreli = info.filename[len(onek):]
            cikis = hedef / goreli
            cikis.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as kaynak, open(cikis, "wb") as f:
                while True:
                    blok = kaynak.read(1 << 20)
                    if not blok:
                        break
                    f.write(blok)
            yazilan += info.file_size
            if k % 500 == 0 or k == len(uyeler):
                print(f"  %{100 * yazilan / max(toplam, 1):5.1f}  ({k}/{len(uyeler)} dosya)", flush=True)
    n = hasta_sayisi(hedef)
    (HEDEF / ".acildi").write_text(str(zip_yolu), encoding="utf-8")
    print(f"Tamam: {n} hasta klasörü açıldı.")
    return n > 0


def main():
    ap = argparse.ArgumentParser(description="Kaggle LGG veri seti zip'ini data/ klasörüne açar")
    ap.add_argument("--zip", help="Zip dosyasının yolu (verilmezse İndirilenler vb. aranır)")
    args = ap.parse_args()

    if not args.zip:
        mevcut = Path(config.DATA_DIR)
        adaylar = [mevcut, mevcut / "kaggle_3m"]
        for a in adaylar:
            yarim = HEDEF in a.resolve().parents or a.resolve() == HEDEF
            if yarim and (HEDEF / "kaggle_3m").exists() and not (HEDEF / ".acildi").exists():
                print("Önceki açma işlemi yarım kalmış; yeniden açılıyor.")
                break
            if a.is_dir() and hasta_sayisi(a) > 0:
                print(f"Veri seti hazır: {a} ({hasta_sayisi(a)} hasta)")
                return 0

    zipler = [Path(args.zip)] if args.zip else zip_ara()
    for z in zipler:
        if ac(z):
            return 0
    print("HATA: Veri seti bulunamadı.")
    print("Kaggle'da 'LGG MRI Segmentation' (mateuszbuda) sayfasından veri setini indirin;")
    print("inen zip dosyasını İndirilenler klasöründe bırakmanız yeterlidir.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
