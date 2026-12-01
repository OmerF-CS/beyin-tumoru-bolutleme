@echo off
chcp 65001 > nul
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
REM Klasik bilgisayarli goru deneyi: veri kesfi, Random Forest egitimi, degerlendirme.
REM GPU gerekmez; CPUda birkac dakika surer.

echo === 0/4 Veri seti hazirligi (zip varsa otomatik acilir) ===
python veri_hazirla.py || goto :error

echo === 1/4 Veri kesfi ===
python explore_data.py || goto :error

echo === 2/4 Random Forest egitimi (el yapimi oznitelikler) ===
python rf_egit.py || goto :error

echo === 3/4 Komsu kesit tutarliligi ayari (yalnizca dogrulama hastalari) ===
python ayar_3b.py || goto :error

echo === 4/4 Test kumesinde tum yontemlerin degerlendirilmesi ===
python evaluate.py || goto :error

echo.
echo Bitti! Sonuclar: results\    Demo icin: demo_baslat.bat
echo Istege bagli derin ogrenme karsilastirmasi icin: derin_ogrenme.bat
pause
goto :eof

:error
echo HATA olustu, yukaridaki mesaji kontrol edin.
pause
exit /b 1
