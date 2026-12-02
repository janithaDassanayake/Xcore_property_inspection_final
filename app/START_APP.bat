@echo off
REM Start Property Inspection AI -> http://127.0.0.1:8000  (keep this window open; close it to stop the app)
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo The app environment is missing: venv ^(packages: requirements.txt^).
  pause
  exit /b 1
)
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8000"
set PYTHONUNBUFFERED=1
start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:%PORT%"
venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port %PORT%
pause
