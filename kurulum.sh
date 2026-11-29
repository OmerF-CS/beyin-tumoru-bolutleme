#!/usr/bin/env bash
# Kurulum (Linux/macOS). Kullanım: bash kurulum.sh      (klasik, hafif)
#                                  bash kurulum.sh dl   (+ isteğe bağlı PyTorch)
set -e
cd "$(dirname "$0")"
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if [ "$1" = "dl" ]; then
  if command -v nvidia-smi > /dev/null 2>&1; then
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
  else
    pip install torch torchvision
  fi
  pip install -r requirements-dl.txt
fi
python kontrol_et.py --hizli
echo "Demo için: source venv/bin/activate && python demo_app.py"
