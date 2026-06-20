@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo .venv was not found.
  echo Please run setup first, or ask Codex to recreate the virtual environment.
  pause
  exit /b 1
)
echo Starting MangaLocalizer web app...
echo The app will choose an available local port.
".venv\Scripts\python.exe" web_app.py
pause
