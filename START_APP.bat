@echo off
REM Start the XCORE Property Inspection app -> http://127.0.0.1:8765  (keep the window open; close it to stop the app)
if not exist "%~dp0detector\venv\Scripts\python.exe" (
  echo The detector environment is missing: detector\venv ^(packages: detector\requirements.txt^).
  pause
  exit /b 1
)
cd /d "%~dp0app"
set PYTHONIOENCODING=utf-8
call START_APP.bat 8765
