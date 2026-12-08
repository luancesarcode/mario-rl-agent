@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "VENV_PYTHON=.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    py -3.12-64 -c "import tkinter" >nul 2>&1
    if errorlevel 1 (
        echo Instale o Python 3.12 de 64 bits com Tcl/Tk e o Python Launcher.
        echo https://www.python.org/downloads/release/python-31210/
        goto failure
    )
    py -3.12-64 -m venv .venv
    if errorlevel 1 goto failure
)

"%VENV_PYTHON%" -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
if errorlevel 1 goto failure
"%VENV_PYTHON%" -m pip install --disable-pip-version-check -r "src\remaster\requirements.txt"
if errorlevel 1 goto failure
"%VENV_PYTHON%" -c "import torch"
if errorlevel 1 (
    echo Se o erro mencionar uma DLL, instale ou atualize o Visual C++ Redistributable x64:
    echo https://aka.ms/vc14/vc_redist.x64.exe
    goto failure
)
"%VENV_PYTHON%" -c "import tkinter; from src.remaster import run, dashboard"
if errorlevel 1 goto failure

echo.
echo Tudo pronto. Abra Jogar.bat ou Assistir-IA.bat.
pause
exit /b 0

:failure
echo.
echo A instalacao falhou. Confira a mensagem acima.
pause
exit /b 1
