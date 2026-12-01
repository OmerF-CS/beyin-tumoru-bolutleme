"""Canlı demo: tarayıcıda çalışan beyin tümörü bölütleme arayüzü (Gradio).

Kullanım:
    python demo_app.py            -> tarayıcıda http://127.0.0.1:7860 açılır
    python demo_app.py --share    -> geçici herkese açık bağlantı da üretir

Özellikler:
  * Klasik bilgisayarlı görü yöntemleri (Otsu, K-ortalamalar, asimetri +
    histerezis / watershed / Chan–Vese) her zaman kullanılabilir; eğitim gerekmez.
  * rf_egit.py çalıştırıldıysa Random Forest (el yapımı öznitelikler) da listelenir.
  * PyTorch kurulu ve eğitilmiş model varsa derin öğrenme modelleri de eklenir.
  * "Ara adımları göster": klasik hattın her adımını (maske, CLAHE, Otsu,
    asimetri, aktif kontur...) ayrı ayrı gösterir.
  * Etkileşimli mod: giriş görüntüsünde tümörün üzerine tıklayınca bölge büyütme
    ile bölütleme yapılır.

NOT: Bu uygulama eğitim amaçlıdır; klinik tanıda kullanılamaz.
"""
import argparse
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

import config
from src import klasik as K
from src.data_utils import normalize, read_image, read_mask, to_rgb
from src.metrics import dice, iou
from src.visualize import overlay, prob_heatmap
from src.yontemler import KLASIK_FONKSIYONLAR, rf_paketi

RF = None  # Random Forest paketi (model + eşik)
DL = {}  # derin öğrenme modelleri: anahtar -> (model, checkpoint)
DEVICE = None


def load_models():
    global RF, DEVICE
    RF = rf_paketi()
    print("Random Forest: " + ("yüklendi" if RF else "yok (python rf_egit.py ile eğitilebilir)"))
    try:
        import torch
        from src.models import load_checkpoint
    except ImportError:
        print("PyTorch kurulu değil: derin öğrenme modelleri atlanıyor (isteğe bağlı).")
        return
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for m in config.MODEL_NAMES:
        ck = config.CHECKPOINT_DIR / f"{m}_best.pt"
        if ck.exists():
            try:
                DL[m] = load_checkpoint(ck, DEVICE)
                print(f"Yüklendi: {config.MODEL_LABELS[m]} ({DEVICE})")
            except Exception as e:
                print(f"UYARI: {ck.name} yüklenemedi ({e}); bu model listede gösterilmeyecek.")


def keys():
    """Arayüzde gösterilecek yöntemler (en güçlüsü başta)."""
    k = (["rf"] if RF else []) + ["chan_vese", "watershed", "asimetri", "kmeans", "otsu"]
    return k + list(DL)


def choices():
    return [config.MODEL_LABELS[k] for k in keys()]


def label_to_key(label):
    return next(k for k, v in config.MODEL_LABELS.items() if v == label)


# --------------------------------------------------------------------------
def get_input(image, file):
    """Yüklenen dosya varsa (ör. .tif) onu, yoksa görüntü kutusunu kullanır."""
    if file is not None:
        return read_image(getattr(file, "name", file))
    if image is None:
        return None
    return to_rgb(image)


def get_mask(mask, shape):
    if mask is None:
        return None
    m = mask if mask.ndim == 2 else mask[..., 0]
    m = (m > (127 if m.max() > 1 else 0)).astype(np.uint8)
    if m.shape != shape:
        m = cv2.resize(m, shape[::-1], interpolation=cv2.INTER_NEAREST)
    return m


def run(img, key, threshold):
    """Seçilen yöntemi çalıştırır: (harita, harita adı, maske, süre ms)."""
    t0 = time.perf_counter()
    if key == "rf":
        p = K.on_isle(img)
        from src.rf import olasilik_haritasi
        harita = olasilik_haritasi(RF["model"], img, p)
        pred = K.son_isleme((harita > threshold).astype(np.uint8), p.beyin, RF.get("min_alan", 40))
        adi = "Random Forest tümör olasılığı"
    elif key in KLASIK_FONKSIYONLAR:
        pred = KLASIK_FONKSIYONLAR[key](img)
        p = K.on_isle(img)
        a = K.asimetri_haritasi(p)
        harita = a / max(float(a.max()), 1e-6)
        adi = "Asimetri haritası (bir taraf karşısından ne kadar parlak)"
    else:
        import torch
        model, ck = DL[key]
        size = ck["img_size"]
        x = cv2.resize(img, (size, size)) if img.shape[:2] != (size, size) else img
        x = torch.from_numpy(normalize(x, config.MEAN, config.STD))[None].to(DEVICE)
        with torch.no_grad():
            harita = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
        if harita.shape != img.shape[:2]:
            harita = cv2.resize(harita, img.shape[1::-1])
        pred = (harita > threshold).astype(np.uint8)
        adi = "Derin öğrenme tümör olasılığı"
    if pred.sum() < config.MIN_TUMOR_PIXELS:
        pred = np.zeros_like(pred)
    return harita, adi, pred, 1000 * (time.perf_counter() - t0)


def info_text(img, pred, gt, baslik, ms, harita_adi):
    head = int(K.kafa_maskesi(img).sum())
    area = int(pred.sum())
    found = area > 0
    lines = [
        f"### {'SONUÇ: Tümör bölgesi bulundu' if found else 'SONUÇ: Tümör bölgesi bulunmadı'}",
        f"- **Yöntem:** {baslik}",
        f"- **Bölütlenen alan:** {area} piksel" + (f" (kafa bölgesinin %{100 * area / max(head, 1):.1f}'i)" if found else ""),
        f"- **Süre:** {ms:.0f} ms",
        f"- **Sağdaki harita:** {harita_adi}",
    ]
    if gt is not None:
        lines += ["", "**Uzman maskesiyle karşılaştırma**",
                  f"- Dice: **{dice(pred, gt):.3f}**   |   IoU: **{iou(pred, gt):.3f}**",
                  f"- Uzman maskesindeki alan: {int(gt.sum())} piksel"]
    lines += ["", "_Kırmızı: tahmin · Yeşil kontur: uzman maskesi · Eğitim amaçlıdır, tanı aracı değildir._"]
    return "\n".join(lines)


def segment(image, file, mask, model_label, threshold):
    img = get_input(image, file)
    if img is None:
        return None, None, "Lütfen bir MR görüntüsü yükleyin veya aşağıdaki örneklerden birini seçin."
    gt = get_mask(mask, img.shape[:2])
    key = label_to_key(model_label)
    harita, adi, pred, ms = run(img, key, threshold)
    return (overlay(img, pred=pred, gt=gt), prob_heatmap(img, harita),
            info_text(img, pred, gt, model_label, ms, adi))


def on_click(image, mask, tolerans, evt: gr.SelectData):
    """Etkileşimli mod: tıklanan noktadan bölge büyütme."""
    if image is None:
        return None, None, "Önce bir görüntü yükleyin, sonra tümörün üzerine tıklayın."
    img = to_rgb(image)
    x, y = int(evt.index[0]), int(evt.index[1])
    t0 = time.perf_counter()
    pred = K.bolge_buyutme(img, (x, y), tolerans)
    ms = 1000 * (time.perf_counter() - t0)
    gt = get_mask(mask, img.shape[:2])
    ov = overlay(img, pred=pred, gt=gt)
    cv2.drawMarker(ov, (x, y), (255, 220, 0), cv2.MARKER_CROSS, 14, 2)
    p = K.on_isle(img)
    return (ov, prob_heatmap(img, p.flair),
            info_text(img, pred, gt, f"Bölge büyütme (tohum: x={x}, y={y}, tolerans={tolerans:.2f})", ms,
                      "Normalize FLAIR (bölge büyütmenin çalıştığı görüntü)"))


def compare_all(image, file, mask, threshold):
    img = get_input(image, file)
    if img is None:
        return []
    gt = get_mask(mask, img.shape[:2])
    gallery = [(overlay(img, gt=gt) if gt is not None else img, "Uzman maskesi" if gt is not None else "Giriş görüntüsü")]
    for label in choices():
        _, _, pred, ms = run(img, label_to_key(label), threshold)
        cap = label + (f" | Dice {dice(pred, gt):.2f}" if gt is not None else "") + f" | {ms:.0f} ms"
        gallery.append((overlay(img, pred=pred, gt=gt), cap))
    return gallery


def _to_rgb_u8(x):
    if x.dtype != np.uint8:
        x = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    return np.stack([x] * 3, -1) if x.ndim == 2 else x


def steps(image, file):
    img = get_input(image, file)
    if img is None:
        return []
    return [(_to_rgb_u8(im), title) for im, title in K.ara_adimlar(img)]


def demo_examples():
    rows = []
    for p in sorted(Path(config.DEMO_DIR).glob("*_goruntu.png")):
        mp = p.with_name(p.name.replace("_goruntu.png", "_maske.png"))
        rows.append([str(p), str(mp) if mp.exists() else None])
    return rows


# --------------------------------------------------------------------------
def build_ui():
    labels = choices()
    thr0 = float(RF["esik"]) if RF else 0.5
    with gr.Blocks(title="Beyin Tümörü Bölütleme") as demo:
        gr.Markdown(
            "# MR Görüntülerinde Beyin Tümörü Bölütleme\n"
            "Bir FLAIR MR kesiti yükleyin (veya aşağıdan örnek seçin), yöntemi seçip **Bölütle**'ye basın. "
            "**Etkileşimli mod:** giriş görüntüsünde tümörün üzerine tıklayın, bölge büyütme ile bölütlensin."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp_img = gr.Image(type="numpy", label="MR görüntüsü — tümöre tıklayabilirsiniz", height=320)
                inp_file = gr.File(label="veya veri setinden .tif dosyası", file_types=[".tif", ".tiff", ".png", ".jpg"])
                inp_mask = gr.Image(type="numpy", image_mode="L", label="Uzman maskesi (isteğe bağlı)", height=180)
                model_dd = gr.Dropdown(labels, value=labels[0], label="Yöntem")
                thr = gr.Slider(0.05, 0.95, value=thr0, step=0.05, label="Karar eşiği (Random Forest / derin öğrenme)")
                tol = gr.Slider(0.03, 0.40, value=0.15, step=0.01, label="Bölge büyütme toleransı (tıklama modu)")
                with gr.Row():
                    btn = gr.Button("Bölütle", variant="primary")
                    btn_all = gr.Button("Tüm yöntemleri karşılaştır")
                btn_steps = gr.Button("Ara adımları göster (klasik hat)")
            with gr.Column(scale=2):
                with gr.Row():
                    out_ov = gr.Image(label="Bölütleme sonucu", height=360)
                    out_heat = gr.Image(label="Harita", height=360)
                out_info = gr.Markdown()
                gallery = gr.Gallery(label="Karşılaştırma / ara adımlar", columns=5, height=340)

        btn.click(segment, [inp_img, inp_file, inp_mask, model_dd, thr], [out_ov, out_heat, out_info])
        btn_all.click(compare_all, [inp_img, inp_file, inp_mask, thr], gallery)
        btn_steps.click(steps, [inp_img, inp_file], gallery)
        inp_img.select(on_click, [inp_img, inp_mask, tol], [out_ov, out_heat, out_info])

        ex = demo_examples()
        if ex:
            gr.Examples(ex, inputs=[inp_img, inp_mask],
                        label="Test hastalarından örnekler (yöntemler bu hastaları eğitimde görmedi)")
    return demo


class _Evt:  # self_check için sahte tıklama olayı
    def __init__(self, x, y):
        self.index = (x, y)


def self_check():
    """Arayüzü açmadan demo hattını sınar (kontrol_et.py tarafından kullanılır)."""
    ui = build_ui()
    ex = demo_examples()
    if ex:
        img = read_image(ex[0][0])
        mask = read_mask(ex[0][1]) * 255 if ex[0][1] else None
    else:
        img = np.zeros((256, 256, 3), np.uint8)
        cv2.circle(img, (128, 128), 100, (90, 90, 90), -1)
        cv2.circle(img, (160, 120), 18, (120, 200, 140), -1)
        mask = None
    for label in choices():
        ov, heat, info = segment(img, None, mask, label, 0.5)
        assert ov is not None and ov.shape == img.shape and heat.shape == img.shape, label
        print(f"  {label}: OK ({info.splitlines()[0].replace('#', '').strip()})")
    gallery = compare_all(img, None, mask, 0.5)
    assert len(gallery) == len(choices()) + 1
    st = steps(img, None)
    assert len(st) >= 8 and all(s[0].ndim == 3 for s in st)
    if mask is not None and mask.any():
        ys, xs = np.nonzero(mask)
        cx, cy = int(np.median(xs)), int(np.median(ys))
    else:
        cx, cy = img.shape[1] // 2, img.shape[0] // 2
    ov, _, info = on_click(img, mask, 0.15, _Evt(cx, cy))
    assert ov.shape == img.shape
    print(f"  Tıklama modu: OK ({info.splitlines()[0].replace('#', '').strip()})")
    print(f"DEMO KONTROLÜ BAŞARILI ({len(choices())} yöntem, {len(st)} ara adım, {len(ex)} örnek)")
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="Geçici herkese açık bağlantı oluştur")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--kontrol", action="store_true", help="Arayüzü açmadan demo hattını sına ve çık")
    args = ap.parse_args()
    load_models()
    if args.kontrol:
        self_check()
    else:
        import socket

        port = args.port
        for aday in range(args.port, args.port + 20):  # port doluysa (eski demo açık) sıradakini dene
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", aday)) != 0:
                    port = aday
                    break
        if port != args.port:
            print(f"Not: {args.port} portu kullanımda (eski bir demo açık olabilir); {port} kullanılıyor.")
        print(f"Demo adresi: http://127.0.0.1:{port}")
        build_ui().launch(server_name="127.0.0.1", server_port=port, share=args.share,
                          inbrowser=True, allowed_paths=[str(config.DEMO_DIR)])
