@echo off
chcp 65001 >nul
cd /d "%~dp0"

".venv\Scripts\python.exe" "app.py"

if %errorlevel% neq 0 (
    echo.
    echo Wystapil blad podczas uruchamiania aplikacji.
    pause
)