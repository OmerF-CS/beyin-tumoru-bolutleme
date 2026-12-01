#!/usr/bin/env bash
# Klasik bilgisayarlı görü deneyi (Linux/macOS). GPU gerekmez.
set -e
cd "$(dirname "$0")"
[ -f venv/bin/activate ] && source venv/bin/activate
echo "=== 0/4 Veri seti hazırlığı ===";                python veri_hazirla.py
echo "=== 1/4 Veri keşfi ===";                         python explore_data.py
echo "=== 2/4 Random Forest eğitimi ===";               python rf_egit.py
echo "=== 3/4 Komşu kesit ayarı (doğrulama) ===";      python ayar_3b.py
echo "=== 4/4 Tüm yöntemlerin değerlendirilmesi ===";   python evaluate.py
echo "Bitti! Sonuçlar: results/   Demo için: python demo_app.py"
echo "İsteğe bağlı derin öğrenme: pip install -r requirements-dl.txt && python train.py --model unet ..."
