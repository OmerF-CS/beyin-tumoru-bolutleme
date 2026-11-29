@echo off
chcp 65001 > nul
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat

REM Gercek veriyle hizli test: 20 hastayla Random Forest + tum klasik yontemlerin degerlendirilmesi.
REM Tum ciktilar hizli_test\ klasorune yazilir; asil model ve sonuclar DEGISMEZ.
set BTB_CALISMA_DIZINI=%~dp0hizli_test
if exist results\split.csv (
    if not exist hizli_test\results mkdir hizli_test\results
    copy /y results\split.csv hizli_test\results\split.csv > nul
)

echo === 1/3 Random Forest - 20 egitim hastasi ===
python rf_egit.py --max-train-patients 20 || goto :error
echo === 2/3 Test kumesinde degerlendirme ===
python evaluate.py || goto :error
echo === 3/3 Demo ===
python demo_app.py
goto :eof

:error
echo HATA olustu, yukaridaki mesaji kontrol edin.
pause
exit /b 1
