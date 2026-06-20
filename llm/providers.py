from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import requests


SYSTEM_PROMPT = (
    "You are a professional manga localization editor. Translate Japanese manga OCR "
    "into natural, readable English for English-speaking manga readers. Preserve "
    "speaker intent, emotion, jokes, tension, and mature content when present. Keep "
    "lines concise enough for speech bubbles. Do not add explanations."
)

TRANSLATION_RULES = """Rules:
- Translate as manga dialogue.
- Keep it concise.
- Do not add explanations.
- Do not add context.
- Keep it short enough to fit inside the speech bubble.
- Prefer natural short phrases.
- Maximum 12 words when possible."""


@dataclass
class LLMRequest:
    provider: str
    model: str
    target_language: str
    api_key: str = ""
    source_language: str = "Auto"


def translate_detections(
    detections: list[dict[str, Any]],
    request: LLMRequest,
) -> list[dict[str, Any]]:
    if request.provider == "none":
        return detections

    # Stable backup behavior: every detected text region with OCR text is translated.
    # Region classification is kept for typesetting decisions, not for excluding OCR/translation.
    page_items = [
        {
            "id": index,
            "text": normalize_source_text(item.get("clean_text") or item.get("ocr_text") or ""),
        }
        for index, item in enumerate(detections, start=1)
        if normalize_source_text(item.get("clean_text") or item.get("ocr_text") or "")
    ]
    if page_items:
        try:
            translations = translate_page(page_items, request)
            if covers_page_items(page_items, translations):
                return apply_page_translations(detections, translations)
            raise ValueError("LLM returned an incomplete page translation.")
        except Exception as exc:
            fallback = []
            for item in detections:
                copied = dict(item)
                copied["page_translation_error"] = str(exc)
                fallback.append(copied)
            detections = fallback

    translated: list[dict[str, Any]] = []
    for detection in detections:
        item = dict(detection)
        source_text = normalize_source_text(item.get("clean_text") or item.get("ocr_text") or "")
        if not source_text:
            item["translated_text"] = ""
            translated.append(item)
            continue

        try:
            item["translated_text"] = translate_text(source_text, request)
            item.pop("translation_error", None)
            item.pop("page_translation_error", None)
        except Exception as exc:
            item["translated_text"] = ""
            item["translation_error"] = str(exc)

        translated.append(item)

    return translated


def normalize_source_text(text: Any) -> str:
    return repair_mojibake(str(text)).strip()


def repair_mojibake(text: str) -> str:
    value = str(text)
    if not looks_like_mojibake(value):
        return value
    try:
        repaired = value.encode("cp932", errors="strict").decode("utf-8", errors="strict")
    except UnicodeError:
        repaired = value.encode("cp932", errors="replace").decode("utf-8", errors="replace")
    repaired = repaired.replace("\ufffd", "")
    if repaired.strip() and mojibake_score(repaired) < mojibake_score(value):
        return repaired
    return value


def looks_like_mojibake(text: str) -> bool:
    return mojibake_score(text) >= 2


def mojibake_score(text: str) -> int:
    markers = (
        "\u7e3a",
        "\u7e67",
        "\u8b41",
        "\u8373",
        "\u9b06",
        "\u8737",
        "\x80",
        "\uff7c",
    )
    return sum(text.count(marker) for marker in markers)


def translate_page(
    page_items: list[dict[str, Any]],
    request: LLMRequest,
) -> dict[int, str]:
    prompt = build_page_prompt(page_items, request)
    text = generate_text(prompt, request)
    parsed = parse_translation_json(text)
    translations: dict[int, str] = {}
    for item in parsed:
        item_id = int(item.get("id"))
        translation = str(item.get("translation", "") or item.get("text", "")).strip()
        translations[item_id] = translation
    return translations


def covers_page_items(page_items: list[dict[str, Any]], translations: dict[int, str]) -> bool:
    """Return True only when page translation produced usable text for every requested item."""
    if not page_items:
        return True
    for item in page_items:
        try:
            item_id = int(item.get("id"))
        except (TypeError, ValueError):
            return False
        if not translations.get(item_id, "").strip():
            return False
    return True


def apply_page_translations(
    detections: list[dict[str, Any]],
    translations: dict[int, str],
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for index, detection in enumerate(detections, start=1):
        item = dict(detection)
        item["translated_text"] = translations.get(index, "")
        item.pop("translation_error", None)
        item.pop("page_translation_error", None)
        enriched.append(item)
    return enriched


def translate_text(text: str, request: LLMRequest) -> str:
    provider = request.provider.lower()
    if provider == "openai":
        return translate_openai(text, request)
    if provider == "gemini":
        return translate_gemini(text, request)
    if provider == "ollama":
        return translate_ollama(text, request)
    raise ValueError(f"Unsupported LLM provider: {request.provider}")


def build_prompt(text: str, request: LLMRequest) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"{TRANSLATION_RULES}\n\n"
        f"Source language: {request.source_language}\n"
        f"Target language: {request.target_language}\n"
        "OCR text:\n"
        f"{text}"
    )


def build_page_prompt(page_items: list[dict[str, Any]], request: LLMRequest) -> str:
    payload = json.dumps(page_items, ensure_ascii=False, indent=2)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"{TRANSLATION_RULES}\n\n"
        f"Source language: {request.source_language}\n"
        f"Target language: {request.target_language}\n"
        "Translate the following manga speech/text items as one page, using context "
        "across items. Return JSON only. Do not include markdown fences, thoughts, "
        "analysis, or commentary. Use this exact shape:\n"
        '[{"id": 1, "translation": "..."}, {"id": 2, "translation": "..."}]\n\n'
        "Input JSON:\n"
        f"{payload}"
    )


def generate_text(prompt: str, request: LLMRequest) -> str:
    provider = request.provider.lower()
    if provider == "openai":
        return generate_openai(prompt, request)
    if provider == "gemini":
        return generate_gemini(prompt, request)
    if provider == "ollama":
        return generate_ollama(prompt, request)
    raise ValueError(f"Unsupported LLM provider: {request.provider}")


def translate_openai(text: str, request: LLMRequest) -> str:
    return generate_openai(build_prompt(text, request), request)


def generate_openai(prompt: str, request: LLMRequest) -> str:
    if not request.api_key:
        raise ValueError("OpenAI API key is required.")

    response = requests.post(
        "https://api.openai.com/v1/responses",
        headers={
            "Authorization": f"Bearer {request.api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": request.model,
            "input": prompt,
        },
        timeout=90,
    )
    response.raise_for_status()
    data = response.json()
    return extract_openai_text(data)


def extract_openai_text(data: dict[str, Any]) -> str:
    if data.get("output_text"):
        return str(data["output_text"]).strip()

    parts: list[str] = []
    for output in data.get("output", []):
        for content in output.get("content", []):
            text = content.get("text")
            if text:
                parts.append(str(text))
    return "\n".join(parts).strip()


def translate_gemini(text: str, request: LLMRequest) -> str:
    return generate_gemini(build_prompt(text, request), request)


def generate_gemini(prompt: str, request: LLMRequest) -> str:
    if not request.api_key:
        raise ValueError("Gemini API key is required.")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{request.model}:generateContent"
    response = requests.post(
        url,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": request.api_key,
        },
        json={
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                    ]
                }
            ]
        },
        timeout=90,
    )
    response.raise_for_status()
    data = response.json()
    return extract_gemini_text(data)


def extract_gemini_text(data: dict[str, Any]) -> str:
    parts: list[str] = []
    for candidate in data.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = part.get("text")
            if text:
                parts.append(str(text))
    return "\n".join(parts).strip()


def translate_ollama(text: str, request: LLMRequest) -> str:
    return extract_single_translation(generate_ollama(build_prompt(text, request), request))


def generate_ollama(prompt: str, request: LLMRequest) -> str:
    payload = {
        "model": request.model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.2,
        },
        "think": False,
    }
    response = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json=payload,
        timeout=180,
    )
    if response.status_code == 404:
        available = list_ollama_models()
        raise RuntimeError(
            f"Ollama model not found: {request.model}. "
            f"Available models: {', '.join(available) if available else 'none'}"
        )
    response.raise_for_status()
    data = response.json()
    return str(data.get("response", "")).strip()


def extract_single_translation(text: str) -> str:
    raw = strip_thinking_text(text).strip()
    if not raw:
        return ""
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if isinstance(parsed, str):
        return parsed.strip()
    if isinstance(parsed, dict):
        for key in ("translation", "text", "translated_text", "result", "answer"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        string_values = [value.strip() for value in parsed.values() if isinstance(value, str) and value.strip()]
        if len(string_values) == 1:
            return string_values[0]
        if string_values:
            return " ".join(string_values)
    if isinstance(parsed, list) and parsed:
        first = parsed[0]
        if isinstance(first, dict):
            for key in ("translation", "text", "translated_text", "result", "answer"):
                value = first.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        if isinstance(first, str):
            return first.strip()
    return raw


def parse_translation_json(text: str) -> list[dict[str, Any]]:
    raw = strip_thinking_text(text).strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()

    start = raw.find("[")
    end = raw.rfind("]")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(raw[start : end + 1])
        if not isinstance(parsed, list):
            raise ValueError("LLM JSON result is not a list.")
        return parsed

    if raw.startswith("{") and raw.endswith("}"):
        parsed_object = json.loads(raw)
        if isinstance(parsed_object, dict):
            if isinstance(parsed_object.get("translations"), list):
                return parsed_object["translations"]
            if isinstance(parsed_object.get("items"), list):
                return parsed_object["items"]
            if "id" in parsed_object and ("translation" in parsed_object or "text" in parsed_object):
                return [parsed_object]

    raise ValueError(f"LLM did not return a JSON array: {raw[:300]}")


def strip_thinking_text(text: str) -> str:
    raw = str(text or "")
    lowered = raw.lower()
    while "<think>" in lowered and "</think>" in lowered:
        start = lowered.find("<think>")
        end = lowered.find("</think>", start)
        raw = raw[:start] + raw[end + len("</think>") :]
        lowered = raw.lower()
    return raw.strip()


def list_ollama_models() -> list[str]:
    models = []
    try:
        response = requests.get("http://127.0.0.1:11434/api/tags", timeout=5)
        response.raise_for_status()
        data = response.json()
        models.extend(model.get("name", "") for model in data.get("models", []) if model.get("name"))
    except Exception:
        pass

    models.extend(list_ollama_manifest_models())
    return sorted_unique(models)


def list_ollama_manifest_models() -> list[str]:
    roots = []
    env_root = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_root:
        roots.append(Path(env_root))
    roots.extend(
        [
            Path("D:/Ollama/models"),
            Path("D:/Ollama"),
            Path.home() / ".ollama" / "models",
        ]
    )

    models = []
    seen_roots = set()
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            resolved = root
        if str(resolved).lower() in seen_roots:
            continue
        seen_roots.add(str(resolved).lower())
        manifest_root = root / "manifests"
        if manifest_root.exists():
            models.extend(models_from_manifest_root(manifest_root))
    return models


def models_from_manifest_root(manifest_root: Path) -> list[str]:
    models = []
    for path in manifest_root.rglob("*"):
        if not path.is_file():
            continue
        try:
            rel = path.relative_to(manifest_root)
        except ValueError:
            continue
        parts = rel.parts
        if len(parts) < 3:
            continue
        host = parts[0]
        tag = parts[-1]
        namespace_parts = parts[1:-1]
        if host == "registry.ollama.ai":
            if namespace_parts and namespace_parts[0] == "library" and len(namespace_parts) >= 2:
                models.append(f"{namespace_parts[1]}:{tag}")
            elif namespace_parts:
                models.append(f"{'/'.join(namespace_parts)}:{tag}")
        elif host == "hf.co":
            if len(namespace_parts) >= 2:
                models.append(f"hf.co/{'/'.join(namespace_parts)}:{tag}")
        else:
            models.append(f"{'/'.join(namespace_parts)}:{tag}" if namespace_parts else tag)
    return models


def sorted_unique(values: list[str]) -> list[str]:
    unique = []
    seen = set()
    for value in values:
        model = str(value).strip()
        if not model or model.lower() in seen:
            continue
        seen.add(model.lower())
        unique.append(model)
    return sorted(unique, key=lambda item: (model_priority(item), item.lower()))


def model_priority(model: str) -> int:
    lowered = model.lower()
    if "qwen3-8b-erp" in lowered:
        return 0
    if "qwen3" in lowered:
        return 1
    if "qwen2.5" in lowered:
        return 2
    return 3


def download_ollama_model(model_name: str) -> str:
    model = normalize_ollama_model_reference(model_name)
    if not model:
        raise ValueError("Model name is empty.")

    executable = find_ollama_executable()
    completed = run_ollama_pull(executable, model)
    if completed.returncode != 0 and "not a valid quantization scheme" in (completed.stderr + completed.stdout):
        retry_model = fallback_hf_quant_model(model)
        if retry_model != model:
            retry = run_ollama_pull(executable, retry_model)
            if retry.returncode == 0:
                return (retry.stdout or f"Downloaded {retry_model}").strip()
            completed = retry
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout or "ollama pull failed").strip()
        raise RuntimeError(
            f"{message}\n\n"
            "Hint: Hugging Face GGUF models usually need tags such as :Q4_K_M, :Q5_K_M, or :Q8_0. "
            "For Qwen3.6-27B, try batiai/qwen3.6-27b:q4 or hf.co/batiai/Qwen3.6-27B-GGUF:Q4_K_M."
        )
    return (completed.stdout or f"Downloaded {model}").strip()


def run_ollama_pull(executable: Path, model: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(executable), "pull", model],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
        check=False,
    )


def normalize_ollama_model_reference(value: str) -> str:
    raw = value.strip()
    if not raw:
        return ""
    if raw.startswith("hf.co/"):
        return normalize_hf_quant_tag(raw)
    if "://" not in raw:
        return raw

    parsed = urlparse(raw)
    parts = [unquote(part) for part in parsed.path.split("/") if part]
    if parsed.netloc.lower() in {"huggingface.co", "www.huggingface.co"} and len(parts) >= 2:
        model = f"hf.co/{parts[0]}/{parts[1]}"
        if len(parts) >= 3:
            model = f"{model}:{parts[2]}"
        return normalize_hf_quant_tag(model)
    if "library" in parts:
        index = parts.index("library")
        if index + 1 < len(parts):
            model = parts[index + 1]
            if index + 2 < len(parts):
                model = f"{model}:{parts[index + 2]}"
            return model
    if parts:
        return parts[-1]
    return raw


def normalize_hf_quant_tag(model: str) -> str:
    if not model.startswith("hf.co/") or ":" not in model:
        return model
    base, tag = model.rsplit(":", 1)
    aliases = {
        "q2": "Q2_K",
        "q3": "Q3_K_M",
        "iq3": "IQ3_M",
        "q4": "Q4_K_M",
        "iq4": "IQ4_XS",
        "q5": "Q5_K_M",
        "q6": "Q6_K",
        "q8": "Q8_0",
    }
    return f"{base}:{aliases.get(tag.lower(), tag)}"


def fallback_hf_quant_model(model: str) -> str:
    if not model.startswith("hf.co/"):
        return model
    if ":" not in model:
        return f"{model}:Q4_K_M"
    return normalize_hf_quant_tag(model)


def find_ollama_executable() -> Path:
    candidates = [
        Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe",
        Path("C:/Program Files/Ollama/ollama.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path("ollama")
