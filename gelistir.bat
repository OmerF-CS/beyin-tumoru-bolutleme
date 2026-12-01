@echo off
chcp 65001 > nul
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
REM Egitilmis Random Forest yeniden egitilmeden: komsu kesit ayari + degerlendirme.
echo === 1/2 Komsu kesit tutarliligi ayari (yalnizca dogrulama hastalari) ===
python ayar_3b.py || goto :error
echo === 2/2 Test kumesinde degerlendirme ===
python evaluate.py || goto :error
echo.
echo Bitti! Sonuclar: results\
pause
goto :eof
:error
echo HATA olustu, yukaridaki mesaji kontrol edin.
pause
exit /b 1
