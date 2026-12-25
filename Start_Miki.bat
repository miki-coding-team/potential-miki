@echo off
setlocal
cd /d "%~dp0"

echo.
echo ==========================
echo       Starting Miki
echo ==========================
echo.

where py >nul 2>nul
if %errorlevel%==0 (
    py -3 "%~dp0Miki_first_boot_windows.py"
) else (
    python "%~dp0Miki_first_boot_windows.py"
)

if errorlevel 1 (
    echo.
    echo Miki stopped with an error.
    pause
)
endlocal
