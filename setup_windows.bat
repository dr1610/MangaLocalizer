@echo off
setlocal
cd /d "%~dp0"

echo [MangaLocalizer] Creating Python virtual environment...
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
  if errorlevel 1 (
    echo Failed to create .venv. Install Python 3.10+ and try again.
    pause
    exit /b 1
  )
) else (
  echo .venv already exists.
)

echo [MangaLocalizer] Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
  echo Failed to upgrade pip.
  pause
  exit /b 1
)

echo [MangaLocalizer] Installing requirements...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Failed to install requirements.
  pause
  exit /b 1
)

if not exist "input" mkdir input
if not exist "output" mkdir output
if not exist "data" mkdir data
if not exist "models\llm" mkdir models\llm

echo.
echo Setup complete.
echo Optional next step: prepare_ollama_model.bat
pause
