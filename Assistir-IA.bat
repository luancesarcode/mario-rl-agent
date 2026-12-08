@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Execute Instalar-Windows.bat primeiro.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m src.remaster.run agente --model "models\ppo-rl-puro-bandeira.zip" %*
if errorlevel 1 (
    pause
    exit /b 1
)
