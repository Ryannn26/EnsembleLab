@echo off
title EnsembleLab (Anaconda launcher)
cd /d "%~dp0"

set "CONDA_ROOT=%USERPROFILE%\anaconda3"
set "ENV_PY=%CONDA_ROOT%\envs\ensemblelab\python.exe"

if not exist "%CONDA_ROOT%\Scripts\conda.exe" (
    echo [ERROR] Anaconda not found in %CONDA_ROOT%
    pause
    exit /b 1
)

if not exist "%ENV_PY%" (
    echo First run: creating a clean Python 3.12 environment "ensemblelab"...
    echo This takes a few minutes and only happens once.
    call "%CONDA_ROOT%\Scripts\conda.exe" create -y -n ensemblelab --override-channels -c conda-forge python=3.12
    if errorlevel 1 (
        echo [ERROR] Could not create the conda environment. Check your internet connection.
        pause
        exit /b 1
    )
    "%ENV_PY%" -m pip install --upgrade pip
    "%ENV_PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Package installation failed. See messages above.
        pause
        exit /b 1
    )
)

echo.
echo Starting EnsembleLab... your browser will open at http://127.0.0.1:8000
echo Keep this window open while you use the app. Close it (or press Ctrl+C) to stop.
echo.
"%ENV_PY%" app.py --open
pause
