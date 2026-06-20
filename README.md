# MangaLocalizer

MangaLocalizer is a local-first manga dialogue translation app. It detects text areas in manga pages, runs OCR, translates the text with a selectable LLM, lets you edit the lines, and generates preview/final images with the translated text placed back into the page.

The app can use cloud APIs, but the recommended setup is local Ollama so API keys are not required for translation.

## Features

- Upload one or more JPG / PNG / WEBP manga pages from the web UI.
- Detect manga text regions with `tori29umai/rtdetrv4-x-manga109s`.
- Read Japanese text with MangaOCR.
- Translate by page context using OpenAI, Gemini, or local Ollama.
- Edit OCR and translation results before final rendering.
- Generate detected, clean, typeset, final preview, JSON, ZIP, source TXT, and translation TXT outputs.
- Japanese / English UI language switch.

## Recommended local LLM

The default local model is:

```text
hf.co/Aratako/Qwen3-8B-ERP-v0.1-GGUF:Q4_K_M
```

This is a practical default for manga dialogue localization because it is Qwen-based, Japanese-capable, and light enough for many consumer PCs compared with 14B+ models.

Better quality, if your PC has enough memory:

```text
qwen3:14b
qwen2.5:14b
gemma3:12b
```

## Requirements

- Windows 10/11
- Python 3.10 or newer
- Ollama for local LLM translation: <https://ollama.com/>
- Internet access on first run so the detector/OCR/model files can be downloaded

GPU is optional. The app runs on CPU, but OCR/detection/LLM generation will be slower.

## Quick Start

Open PowerShell or Command Prompt in this folder and run:

```bat
setup_windows.bat
```

Then prepare the recommended local LLM:

```bat
prepare_ollama_model.bat
```

Start the app:

```bat
start_web.bat
```

Open the URL printed in the terminal, usually:

```text
http://127.0.0.1:7860
```

## Manual Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install Ollama, then pull the recommended model:

```powershell
ollama pull hf.co/Aratako/Qwen3-8B-ERP-v0.1-GGUF:Q4_K_M
```

Run:

```powershell
.\.venv\Scripts\python.exe web_app.py
```

## Using the Web App

1. Drop manga images into the Input panel.
2. Choose source/target language.
3. Select `Local Ollama` as the provider.
4. Choose an installed or recommended local model.
5. Click Translate.
6. Edit the translated lines if needed.
7. Download the final image or ZIP package.

API keys entered in the UI are only used for the current request and are not saved.

## Project Layout

```text
MangaLocalizer/
  app.py
  web_app.py
  requirements.txt
  start_web.bat
  setup_windows.bat
  prepare_ollama_model.bat
  config/settings.json
  detector/
  llm/
  ocr/
  static/
  templates/
```

Runtime folders are intentionally ignored by Git:

```text
input/
output/
data/
.venv/
__pycache__/
models/llm/
```

## GitHub Packaging

To create a clean distribution copy for GitHub on this machine:

```powershell
.\package_for_github.ps1
```

The script copies source files to:

```text
D:\for github\MangaLocalizer
```

It excludes virtual environments, caches, uploaded images, generated outputs, and heavyweight model files.

## Configuration

Main settings live in `config/settings.json`.

Important LLM fields:

```json
{
  "llm": {
    "provider": "ollama",
    "target_language": "English",
    "ollama_model": "hf.co/Aratako/Qwen3-8B-ERP-v0.1-GGUF:Q4_K_M"
  }
}
```

Set `provider` to `none`, `openai`, `gemini`, or `ollama`.

## Special Thanks

This app builds on excellent open models, libraries, and local AI tooling:

- `tori29umai/rtdetrv4-x-manga109s` for manga text region detection.
- MangaOCR for Japanese manga text recognition.
- Ollama for local LLM serving.
- Qwen/Qwen-based GGUF models, including `hf.co/Aratako/Qwen3-8B-ERP-v0.1-GGUF`, for local Japanese-capable translation.
- Hugging Face for model hosting and distribution.
- Flask for the local web app.
- Pillow, ONNX Runtime, NumPy, TorchVision, Requests, and tqdm for the image processing and runtime foundation.

Please respect the licenses and usage terms of each upstream model, dataset, and library.

## Notes

- The first detection/OCR run may download model files and can take time.
- Very large local LLMs may fail if RAM/VRAM is insufficient.
- Do not commit copyrighted manga pages, generated outputs, API keys, or downloaded model binaries.
