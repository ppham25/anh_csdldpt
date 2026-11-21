@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
if exist ".venv-rembg\Scripts\python.exe" (
    ".venv-rembg\Scripts\python.exe" -B src\app.py %*
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B src\app.py %*
) else (
    py -3.13 -B src\app.py %*
)
if errorlevel 1 pause
endlocal
