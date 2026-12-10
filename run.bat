@echo off
title EnsembleLab - Disease Prediction ^& Ensemble Benchmark
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PY_EXE="
if exist "%LOCALAPPDATA%\Python\bin\python.exe" set "PY_EXE=%LOCALAPPDATA%\Python\bin\python.exe"
if not defined PY_EXE (
    for /d %%D in ("%LOCALAPPDATA%\Python\pythoncore-*") do (
        if not defined PY_EXE if exist "%%~D\python.exe" set "PY_EXE=%%~D\python.exe"
    )
)
if not defined PY_EXE (
    for /f "delims=" %%i in ('where python 2^>nul') do (
        echo %%i | find /i "WindowsApps" >nul
        if errorlevel 1 if not defined PY_EXE set "PY_EXE=%%i"
    )
)
if not defined PY_EXE set "PY_EXE=python"

echo.
echo Starting EnsembleLab using: "!PY_EXE!"
echo Loading ML libraries (scikit-learn, XGBoost, LightGBM)...
echo Your browser will open automatically as soon as the server is ready.
echo.

"!PY_EXE!" "%~dp0app.py" --open
if errorlevel 1 (
    echo.
    echo [ERROR] EnsembleLab stopped unexpectedly. See details above.
    echo.
)
pause
