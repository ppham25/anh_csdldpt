@echo off
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "PY=py -3.13"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist ".venv-rembg\Scripts\python.exe" set "PY=.venv-rembg\Scripts\python.exe"
%PY% -B tools\tach_1_anh.py %*
if errorlevel 1 pause
