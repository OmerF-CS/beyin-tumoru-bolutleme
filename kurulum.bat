@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo ==================================================
echo   Beyin Tumoru Bolutleme - Kurulum (Windows)
echo ==================================================
echo Kullanim:  kurulum.bat        klasik yontemler (hafif, GPU gerekmez)
echo            kurulum.bat dl     + istege bagli derin ogrenme (PyTorch)
echo.

where python > nul 2>&1
if errorlevel 1 goto :nopython
python --version

if not exist venv\Scripts\activate.bat (
    echo Sanal ortam olusturuluyor: venv
    python -m venv venv
    if errorlevel 1 goto :error
)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo Klasik bilgisayarli goru paketleri kuruluyor...
pip install -r requirements.txt
if errorlevel 1 goto :error

if /i not "%~1"=="dl" goto :check

REM ---- Istege bagli: PyTorch. NVIDIA GPU varsa CUDA, yoksa CPU surumu ----
REM RTX 50xx serisi ekran kartlari icin asagidaki degeri cu128 yapin.
set CUDA_SURUM=cu126
nvidia-smi > nul 2>&1
if errorlevel 1 goto :cpu_torch
echo NVIDIA GPU bulundu. CUDA destekli PyTorch kuruluyor: %CUDA_SURUM%
pip install torch torchvision --index-url https://download.pytorch.org/whl/%CUDA_SURUM%
if errorlevel 1 goto :error
goto :dl_rest
:cpu_torch
echo NVIDIA GPU bulunamadi. PyTorch CPU surumu kuruluyor.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :error
:dl_rest
pip install -r requirements-dl.txt
if errorlevel 1 goto :error

:check
echo.
echo Kurulum tamamlandi. Otomatik kontrol calistiriliyor...
echo.
python kontrol_et.py --hizli
echo.
echo Demo icin: demo_baslat.bat   ^|   Deney icin: run_all.bat
pause
goto :eof

:nopython
echo HATA: Python bulunamadi.
echo https://www.python.org adresinden Python 3.11 veya 3.12 kurun ve
echo kurulumda "Add python.exe to PATH" secenegini isaretleyin.
pause
exit /b 1

:error
echo.
echo HATA: Kurulum basarisiz oldu. Yukaridaki mesaji kontrol edin (README - Sorun giderme).
pause
exit /b 1
