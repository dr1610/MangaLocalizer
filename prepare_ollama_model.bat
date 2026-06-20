@echo off
setlocal
cd /d "%~dp0"

set "MODEL=%~1"
if "%MODEL%"=="" set "MODEL=hf.co/Aratako/Qwen3-8B-ERP-v0.1-GGUF:Q4_K_M"

where ollama >nul 2>nul
if errorlevel 1 (
  if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
    set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
  ) else if exist "C:\Program Files\Ollama\ollama.exe" (
    set "OLLAMA=C:\Program Files\Ollama\ollama.exe"
  ) else (
    echo Ollama was not found.
    echo Install it from https://ollama.com/ and run this script again.
    pause
    exit /b 1
  )
) else (
  set "OLLAMA=ollama"
)

echo [MangaLocalizer] Pulling local model:
echo %MODEL%
"%OLLAMA%" pull "%MODEL%"
if errorlevel 1 (
  echo Failed to pull the model. Check your internet connection and Ollama installation.
  pause
  exit /b 1
)

echo.
echo Model is ready. Start the app with start_web.bat.
pause
