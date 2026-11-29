@echo off
chcp 65001 > nul
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
REM ISTEGE BAGLI: uc U-Net modelini egitir ve tum yontemleri yeniden degerlendirir.
REM Once "kurulum.bat dl" ile PyTorch kurulmus olmalidir. GPU onerilir.

python -c "import torch" > nul 2>&1
if errorlevel 1 (
    echo PyTorch kurulu degil. Once: kurulum.bat dl
    pause
    exit /b 1
)
if exist checkpoints\*_best.pt (
    echo UYARI: checkpoints klasorundeki derin ogrenme modellerinin UZERINE YAZILACAK.
    echo Iptal etmek icin bu pencereyi kapatin, devam etmek icin bir tusa basin.
    pause > nul
)

echo === 1/4 U-Net (sifirdan) ===
python train.py --model unet --epochs 40 || goto :error
echo === 2/4 Attention U-Net ===
python train.py --model attention_unet --epochs 40 || goto :error
echo === 3/4 ResNet34 kodlayicili U-Net ===
python train.py --model resnet34_unet --epochs 40 || goto :error
echo === 4/4 Tum yontemlerin degerlendirilmesi ===
python evaluate.py || goto :error
echo Bitti! Sonuclar: results\
pause
goto :eof

:error
echo HATA olustu, yukaridaki mesaji kontrol edin.
pause
exit /b 1
