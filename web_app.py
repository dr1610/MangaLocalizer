from __future__ import annotations

import json
import os
import socket
import textwrap
import zipfile
from collections import deque
from datetime import date
from io import BytesIO
from pathlib import Path

from flask import Flask, render_template, request, send_file, send_from_directory, session, url_for
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from werkzeug.utils import secure_filename

from app import draw_detections, ensure_directories, load_settings, resolve_project_path, save_json
from detector import MangaRadar
from llm import (
    LLMRequest,
    list_ollama_models,
    normalize_ollama_model_reference,
    translate_detections,
)
from ocr import MangaTextOCR, add_ocr_to_detections


app = Flask(__name__)
app.secret_key = os.environ.get("MANGATRANSLATOR_SECRET_KEY", "mangatranslator-local-dev")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

SETTINGS = load_settings()
PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = resolve_project_path(SETTINGS["input_dir"])
OUTPUT_DIR = resolve_project_path(SETTINGS["output_dir"])
DATA_DIR = resolve_project_path(SETTINGS["data_dir"])
LOCAL_LLM_DIR = PROJECT_ROOT / "models" / "llm"
ensure_directories(INPUT_DIR, OUTPUT_DIR, DATA_DIR, LOCAL_LLM_DIR)

RADAR: MangaRadar | None = None
OCR: MangaTextOCR | None = None
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
EDIT_LENGTH_WARNING = 80
LANGUAGE_OPTIONS = [
    ("English", "英語 / English"),
    ("Japanese", "日本語 / Japanese"),
    ("Spanish", "スペイン語 / Spanish"),
    ("Chinese", "中国語 / Chinese"),
    ("Hindi", "ヒンディー語 / Hindi"),
    ("Arabic", "アラビア語 / Arabic"),
    ("French", "フランス語 / French"),
    ("Portuguese", "ポルトガル語 / Portuguese"),
    ("Russian", "ロシア語 / Russian"),
    ("German", "ドイツ語 / German"),
]
SOURCE_LANGUAGE_OPTIONS = [
    ("Auto", "Auto detect"),
    ("Japanese", "Japanese"),
    ("English", "English"),
    ("Spanish", "Spanish"),
    ("Chinese", "Chinese"),
    ("Korean", "Korean"),
    ("French", "French"),
    ("Portuguese", "Portuguese"),
    ("Russian", "Russian"),
    ("German", "German"),
]
TARGET_LANGUAGE_OPTIONS = [
    ("English", "English"),
    ("Japanese", "Japanese"),
    ("Spanish", "Spanish"),
    ("Chinese", "Chinese"),
    ("Hindi", "Hindi"),
    ("Arabic", "Arabic"),
    ("French", "French"),
    ("Portuguese", "Portuguese"),
    ("Russian", "Russian"),
    ("German", "German"),
]


@app.route("/", methods=["GET", "POST"])
def index():
    form = default_form()
    status = None
    error = None

    if request.method == "POST" and request.form.get("action") == "reset_page":
        session.pop("visible_json_names", None)
        return render_page(form=default_form(), results=[], status=None, error=None)

    if request.method == "POST" and request.form.get("action") == "load_edit":
        json_name = request.form.get("json_name", "")
        try:
            result = result_from_json_name(json_name)
            remember_json_names([json_name])
            status = f"Loaded editor: {json_name}"
            return render_page(form=form, results=visible_results(json_name), status=status, error=None)
        except Exception as exc:
            return render_page(form=form, results=visible_results(), status=None, error=str(exc))

    if request.method == "POST" and request.form.get("action") == "save_edits":
        json_name = request.form.get("json_name", "")
        try:
            saved_name = save_translation_edits(json_name, request.form)
            remember_json_names([saved_name])
            status = f"Saved edits: {saved_name}"
            return render_page(form=form, results=visible_results(saved_name), status=status, error=None)
        except Exception as exc:
            return render_page(form=form, results=visible_results(), status=None, error=str(exc))

    if request.method == "POST" and request.form.get("action") == "create_preview":
        json_name = request.form.get("json_name", "")
        try:
            saved_name = save_translation_edits(json_name, request.form)
            preview_name = create_typesetting_preview(saved_name)
            remember_json_names([saved_name])
            status = f"Created typesetting preview: {preview_name}"
            return render_page(form=form, results=visible_results(saved_name), status=status, error=None)
        except Exception as exc:
            return render_page(form=form, results=visible_results(), status=None, error=str(exc))

    if request.method == "POST" and request.form.get("action") == "create_clean_preview":
        json_name = request.form.get("json_name", "")
        try:
            saved_name = save_translation_edits(json_name, request.form)
            clean_name = create_clean_text_preview(saved_name)
            remember_json_names([saved_name])
            status = f"Created text removal preview: {clean_name}"
            return render_page(form=form, results=visible_results(saved_name), status=status, error=None)
        except Exception as exc:
            return render_page(form=form, results=visible_results(), status=None, error=str(exc))

    if request.method == "POST" and request.form.get("action") == "create_final_preview":
        json_name = request.form.get("json_name", "")
        try:
            saved_name = save_translation_edits(json_name, request.form)
            final_name = create_final_preview(saved_name)
            remember_json_names([saved_name])
            status = f"Created final preview: {final_name}"
            return render_page(form=form, results=visible_results(saved_name), status=status, error=None)
        except Exception as exc:
            return render_page(form=form, results=visible_results(), status=None, error=str(exc))

    if request.method == "POST" and request.form.get("action") == "retranslate_page":
        json_name = request.form.get("json_name", "")
        try:
            active_form = form_from_request()
            saved_name = save_translation_edits(json_name, request.form)
            retranslated_name = retranslate_existing_page(saved_name, active_form)
            final_name = create_final_preview(retranslated_name)
            remember_json_names([retranslated_name])
            status = f"Retranslated page and created final preview: {final_name}"
            return render_page(form=active_form, results=visible_results(retranslated_name), status=status, error=None)
        except Exception as exc:
            return render_page(form=form_from_request(), results=visible_results(), status=None, error=str(exc))

    if request.method == "GET":
        return render_page(form=form, results=[], status=None, error=None)

    form = form_from_request()
    uploads = collect_uploads()
    if not uploads:
        legacy_upload = request.files.get("image")
        if legacy_upload and legacy_upload.filename:
            uploads = [legacy_upload]
    if not uploads:
        return render_page(form=form, results=visible_results(), status=None, error="No image file was selected.")

    results = []
    for index, uploaded in enumerate(uploads, start=1):
        results.append(process_upload(uploaded, form, index))

    success_count = sum(1 for item in results if not item.get("error"))
    remember_json_names([str(item["json_name"]) for item in results if not item.get("error") and item.get("json_name")])
    visible = visible_results()
    errors = [item for item in results if item.get("error")]
    status = f"Processed {success_count} / {len(results)} image(s)."
    return render_page(form=form, results=errors + visible, status=status, error=None)


def remember_json_names(json_names: list[str]) -> None:
    current = [name for name in session.get("visible_json_names", []) if isinstance(name, str)]
    for json_name in json_names:
        if json_name and json_name not in current:
            current.append(json_name)
    session["visible_json_names"] = current[-16:]


def visible_results(focus_name: str | None = None) -> list[dict[str, object]]:
    names = [name for name in session.get("visible_json_names", []) if isinstance(name, str)]
    if focus_name:
        names = [name for name in names if name != focus_name]
        names.insert(0, focus_name)

    results = []
    kept_names = []
    for name in names:
        try:
            results.append(result_from_json_name(name))
            kept_names.append(name)
        except Exception:
            continue
    session["visible_json_names"] = kept_names[-16:]
    return results


def collect_uploads() -> list[object]:
    uploads = []
    for field_name in ("images", "images[]", "image"):
        uploads.extend(file for file in request.files.getlist(field_name) if file and file.filename)
    return uploads


def process_upload(uploaded, form: dict[str, object], index: int = 1) -> dict[str, object]:
    original_name = safe_upload_filename(uploaded.filename or "", index)
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return {
            "input_name": original_name,
            "error": "Unsupported file type. Use jpg, jpeg, png, or webp.",
        }

    try:
        input_dir, output_dir, data_dir = today_work_dirs()
        input_path = unique_path(input_dir / original_name)
        uploaded.save(input_path)

        radar = get_radar()
        detections = radar.detect_image(input_path)
        detections = add_region_types(input_path, detections)

        if form["enable_ocr"]:
            ocr = get_ocr()
            # OCRはまず吹き出し内セリフに絞ります。
            # オノマトペや背景直書き文字は絵と一体化していることが多く、
            # ここで翻訳・写植すると四角い座布団や大きな塗り潰しで絵を壊しやすいためです。
            speech_items = [item for item in detections if should_process_text_region(item)]
            detections = add_ocr_to_detections(
                input_path,
                detections,
                ocr,
                padding=int(SETTINGS.get("ocr_padding", 8)),
            )

        llm_request = build_llm_request(form)
        detections = translate_detections(detections, llm_request)

        output_path = output_dir / f"{input_path.stem}_detected.jpg"
        json_path = data_dir / f"{input_path.stem}_detections.json"
        draw_detections(input_path, detections, output_path)
        save_json(detections, json_path)
        create_final_preview(relative_to_root(json_path, DATA_DIR))
    except Exception as exc:
        return {
            "input_name": original_name,
            "error": str(exc),
        }

    json_text = json.dumps(detections, ensure_ascii=False, indent=2)
    json_rel = relative_to_root(json_path, DATA_DIR)
    return {
        "input_name": original_name,
        "count": len(detections),
        "detections": detections,
        "output_name": relative_to_root(output_path, OUTPUT_DIR),
        "json_name": json_rel,
        "source_image_url": url_for("serve_input", filename=relative_to_root(input_path, INPUT_DIR)),
        "image_url": url_for("serve_output", filename=relative_to_root(output_path, OUTPUT_DIR)),
        "json_url": url_for("serve_data", filename=json_rel),
        "download_url": url_for("download_page_zip", json_name=json_rel),
        "source_text_url": url_for("download_text_file", kind="source", json_name=json_rel),
        "translation_text_url": url_for("download_text_file", kind="translation", json_name=json_rel),
        "json_text": json_text,
    }


def today_work_dirs() -> tuple[Path, Path, Path]:
    """今日の処理結果を日付フォルダへまとめます。"""
    folder_name = date.today().isoformat()
    input_dir = INPUT_DIR / folder_name
    output_dir = OUTPUT_DIR / folder_name
    data_dir = DATA_DIR / folder_name
    ensure_directories(input_dir, output_dir, data_dir)
    return input_dir, output_dir, data_dir


def relative_to_root(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def json_subdir_for_path(json_path: Path) -> Path:
    parent = json_path.parent
    if parent == DATA_DIR:
        return Path()
    return parent.relative_to(DATA_DIR)


def output_dir_for_json(json_path: Path) -> Path:
    subdir = json_subdir_for_path(json_path)
    return OUTPUT_DIR / subdir if str(subdir) != "." else OUTPUT_DIR


def add_region_types(image_path: Path, detections: list[dict[str, object]]) -> list[dict[str, object]]:
    """検出結果に、吹き出し内セリフか背景直書き文字かの分類を追加します。"""
    image = Image.open(image_path).convert("RGB")
    enriched: list[dict[str, object]] = []
    for detection in detections:
        item = dict(detection)
        bbox = item.get("bbox")
        region_type = classify_text_region(image, bbox)
        item["region_type"] = region_type
        item["skip_translation"] = region_type != "speech_bubble"
        enriched.append(item)
    return enriched


def ensure_region_types_for_stem(
    stem: str,
    detections: list[object],
    preferred_subdir: Path | None = None,
) -> list[object]:
    """古いJSONに region_type がない場合でも、表示やプレビュー時に分類を補完します。"""
    try:
        source_path = find_source_image(stem, preferred_subdir)
    except FileNotFoundError:
        enriched = []
        for item in detections:
            if isinstance(item, dict):
                copied = dict(item)
                copied.setdefault("region_type", "sfx_or_background_text")
                copied.setdefault("skip_translation", True)
                enriched.append(copied)
            else:
                enriched.append(item)
        return enriched

    image = Image.open(source_path).convert("RGB")
    enriched = []
    for item in detections:
        if not isinstance(item, dict):
            enriched.append(item)
            continue
        copied = dict(item)
        # 以前の厳しすぎる分類で speech_bubble が sfx 扱いになったJSONもあるため、
        # 元画像が見つかる場合は毎回軽く再分類します。OCR/翻訳本文は保持します。
        region_type = classify_text_region(image, copied.get("bbox"))
        copied["region_type"] = region_type
        copied["skip_translation"] = region_type != "speech_bubble"
        enriched.append(copied)
    return enriched


def classify_text_region(image: Image.Image, bbox) -> str:
    """白い吹き出しらしい領域だけを speech_bubble として扱います。

    漫画のオノマトペや背景直書き文字は、絵の線・効果線・背景色と強く結びついています。
    Phase 1/2ではそこへ無理に英語を置くより、まず白い吹き出し内のセリフを安定して
    翻訳する方が読みやすいページになります。迷う領域は安全側で未処理にします。
    """
    if not isinstance(bbox, list) or len(bbox) != 4:
        return "sfx_or_background_text"

    width, height = image.size
    try:
        x1, y1, x2, y2 = [int(value) for value in bbox]
    except (TypeError, ValueError):
        return "sfx_or_background_text"

    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    region_width = x2 - x1
    region_height = y2 - y1
    area = region_width * region_height
    image_area = max(1, width * height)

    aspect_ratio = region_width / max(1, region_height)
    cropped = image.crop((x1, y1, x2, y2)).convert("L")
    gray_data = list(cropped.getdata())
    if not gray_data:
        return "sfx_or_background_text"

    bright_ratio = sum(1 for value in gray_data if value >= 235) / len(gray_data)

    # 縦書きのセリフは検出bboxが文字列ぴったりになり、細長く見えることがあります。
    # そのためbboxだけでなく周囲を少し広げ、白い吹き出しの中にあるかも確認します。
    pad_x = max(8, int(region_width * 0.45))
    pad_y = max(8, int(region_height * 0.18))
    px1 = max(0, x1 - pad_x)
    py1 = max(0, y1 - pad_y)
    px2 = min(width, x2 + pad_x)
    py2 = min(height, y2 + pad_y)
    padded = image.crop((px1, py1, px2, py2)).convert("L")
    padded_data = list(padded.getdata())
    padded_bright_ratio = (
        sum(1 for value in padded_data if value >= 235) / len(padded_data)
        if padded_data
        else 0.0
    )

    if area < 650 or area / image_area < 0.00018:
        if padded_bright_ratio < 0.55:
            return "sfx_or_background_text"

    if aspect_ratio < 0.10 or aspect_ratio > 7.5:
        if padded_bright_ratio < 0.55:
            return "sfx_or_background_text"

    if bright_ratio >= 0.25 or padded_bright_ratio >= 0.55:
        return "speech_bubble"
    return "sfx_or_background_text"


def should_process_text_region(item: dict[str, object]) -> bool:
    return item.get("region_type") == "speech_bubble" and not item.get("skip_translation", False)


def estimate_text_color(image: Image.Image, bbox) -> dict[str, object]:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return default_text_color()
    try:
        x1, y1, x2, y2 = clamp_bbox(bbox, image.size)
    except (TypeError, ValueError):
        return default_text_color()

    crop = image.crop((x1, y1, x2, y2)).convert("RGB")
    pixels = list(crop.getdata())
    if not pixels:
        return default_text_color()

    samples = []
    for r, g, b in pixels:
        luminance = perceived_luminance(r, g, b)
        chroma = max(r, g, b) - min(r, g, b)
        if luminance < 150 or (chroma > 55 and luminance < 225):
            samples.append((r, g, b))

    if not samples:
        return default_text_color()

    rgb = tuple(channel_median(samples, channel) for channel in range(3))
    label = label_text_color(rgb)
    confidence = min(1.0, len(samples) / max(24, len(pixels) * 0.08))
    return {
        "rgb": list(rgb),
        "hex": rgb_to_hex(rgb),
        "label": label,
        "confidence": round(confidence, 2),
    }


def default_text_color() -> dict[str, object]:
    return {"rgb": [20, 20, 20], "hex": "#141414", "label": "black", "confidence": 0.0}


def channel_median(samples: list[tuple[int, int, int]], channel: int) -> int:
    values = sorted(pixel[channel] for pixel in samples)
    return int(values[len(values) // 2])


def perceived_luminance(r: int, g: int, b: int) -> float:
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#" + "".join(f"{value:02x}" for value in rgb)


def label_text_color(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    luminance = perceived_luminance(r, g, b)
    chroma = max(r, g, b) - min(r, g, b)
    if luminance < 80 and chroma < 55:
        return "black"
    if chroma < 35:
        return "gray"
    if r >= g + 35 and r >= b + 35:
        return "pink" if b > g + 20 else "red"
    if b >= r + 35 and b >= g + 20:
        return "blue"
    if g >= r + 25 and g >= b + 25:
        return "green"
    if r > 140 and g > 95 and b < 95:
        return "orange"
    return "mixed"


def speaker_hint_from_color(color_info: object) -> str:
    if not isinstance(color_info, dict):
        return "Speaker: black"
    label = str(color_info.get("label") or "black").strip().lower()
    return f"Speaker: {label}"


def merge_processed_regions(
    original: list[dict[str, object]],
    processed_speech_items: list[dict[str, object]],
) -> list[dict[str, object]]:
    """OCR済みの吹き出しだけを元の検出配列へ戻します。"""
    merged: list[dict[str, object]] = []
    processed_iter = iter(processed_speech_items)
    for item in original:
        if should_process_text_region(item):
            merged.append(next(processed_iter, item))
        else:
            merged.append(item)
    return merged


def safe_upload_filename(filename: str, index: int) -> str:
    original_suffix = Path(filename).suffix.lower()
    safe_name = secure_filename(filename)
    if safe_name:
        if Path(safe_name).suffix:
            return safe_name
        if original_suffix in ALLOWED_EXTENSIONS:
            return f"{safe_name}{original_suffix}"
        return safe_name
    suffix = original_suffix if original_suffix in ALLOWED_EXTENSIONS else ".png"
    return f"upload_{index}{suffix}"


@app.route("/output/<path:filename>")
def serve_output(filename: str):
    return send_from_directory(OUTPUT_DIR, filename)


@app.route("/input/<path:filename>")
def serve_input(filename: str):
    return send_from_directory(INPUT_DIR, filename)


@app.route("/data/<path:filename>")
def serve_data(filename: str):
    return send_from_directory(DATA_DIR, filename, mimetype="application/json")


@app.route("/download/page/<path:json_name>")
def download_page_zip(json_name: str):
    json_path = safe_json_path(json_name)
    zip_buffer = build_download_zip([json_path])
    stem = json_path.name.removesuffix("_detections.json")
    return send_file(
        zip_buffer,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"{stem}_mangatranslator.zip",
    )


@app.route("/download/text/<kind>/<path:json_name>")
def download_text_file(kind: str, json_name: str):
    if kind not in {"source", "translation"}:
        raise ValueError("Text download kind must be source or translation.")
    json_path = safe_json_path(json_name)
    text = build_text_export(json_path, kind)
    stem = json_path.name.removesuffix("_detections.json")
    suffix = "source_text" if kind == "source" else "translated_text"
    buffer = BytesIO(text.encode("utf-8"))
    return send_file(
        buffer,
        mimetype="text/plain; charset=utf-8",
        as_attachment=True,
        download_name=f"{stem}_{suffix}.txt",
    )


@app.route("/download/all")
def download_all_visible():
    json_paths = []
    for json_name in session.get("visible_json_names", []):
        try:
            json_paths.append(safe_json_path(str(json_name)))
        except Exception:
            continue
    if not json_paths:
        json_paths = [safe_json_path(name) for name in list_detection_json_files()]
    zip_buffer = build_download_zip(json_paths)
    return send_file(
        zip_buffer,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"mangatranslator_{date.today().isoformat()}_all.zip",
    )


def build_download_zip(json_paths: list[Path]) -> BytesIO:
    buffer = BytesIO()
    added: set[Path] = set()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for json_path in json_paths:
            for path in files_for_download(json_path):
                resolved = path.resolve()
                if resolved in added or not path.exists():
                    continue
                added.add(resolved)
                archive.write(path, path.relative_to(PROJECT_ROOT).as_posix() if "PROJECT_ROOT" in globals() else path.name)
            stem = json_path.name.removesuffix("_detections.json")
            export_dir = json_path.parent.relative_to(DATA_DIR).as_posix()
            prefix = f"data/{export_dir}" if export_dir != "." else "data"
            archive.writestr(f"{prefix}/{stem}_source_text.txt", build_text_export(json_path, "source"))
            archive.writestr(f"{prefix}/{stem}_translated_text.txt", build_text_export(json_path, "translation"))
    buffer.seek(0)
    return buffer


def files_for_download(json_path: Path) -> list[Path]:
    stem = json_path.name.removesuffix("_detections.json")
    subdir = json_subdir_for_path(json_path)
    output_dir = output_dir_for_json(json_path)
    files = [json_path]

    for name in (
        f"{stem}_detected.jpg",
        f"{stem}_typeset_preview.jpg",
        f"{stem}_text_removed_preview.jpg",
        f"{stem}_final_preview.jpg",
    ):
        candidate = output_dir / name
        if candidate.exists():
            files.append(candidate)

    try:
        files.append(find_source_image(stem, subdir))
    except FileNotFoundError:
        pass
    return files


def build_text_export(json_path: Path, kind: str) -> str:
    with json_path.open("r", encoding="utf-8") as file:
        detections = json.load(file)
    if not isinstance(detections, list):
        raise ValueError("Detection JSON must be a list.")

    lines = []
    for index, item in enumerate(detections, start=1):
        if not isinstance(item, dict):
            continue
        if kind == "source":
            text = str(item.get("clean_text") or item.get("ocr_text") or "").strip()
        else:
            text = str(item.get("edited_text") or item.get("translated_text") or "").strip()
        if not text:
            continue
        lines.append(f"{index}. {text}")
    return "\n".join(lines).strip() + ("\n" if lines else "")


def render_page(form: dict[str, object], results, status: str | None, error: str | None):
    llm_settings = SETTINGS.get("llm", {})
    recommended_models = llm_settings.get("recommended_local_models", [])
    nsfw_models = llm_settings.get("nsfw_local_models", [])
    local_file_models = scan_local_llm_models()
    installed_ollama_models = list_ollama_models()
    local_models = merge_model_lists(installed_ollama_models, recommended_models, nsfw_models)
    if installed_ollama_models and str(form.get("ollama_model", "")) not in local_models:
        form["ollama_model"] = installed_ollama_models[0]
    if installed_ollama_models and str(form.get("llm_provider", "none")) == "none":
        form["llm_provider"] = "ollama"
    active_result = next(
        (item for item in results if isinstance(item, dict) and not item.get("error")),
        None,
    )
    return render_template(
        "index.html",
        results=results,
        active_result=active_result,
        error=error,
        status=status,
        form=form,
        local_models=local_models,
        installed_ollama_models=installed_ollama_models,
        local_file_models=local_file_models,
        recommended_models=recommended_models,
        nsfw_models=nsfw_models,
        source_language_options=SOURCE_LANGUAGE_OPTIONS,
        target_language_options=TARGET_LANGUAGE_OPTIONS,
        json_files=list_detection_json_files(),
        edit_table=render_edit_table,
    )


def scan_local_llm_models() -> list[str]:
    """Scan prepared LM Studio / llama.cpp model files under models/llm.

    The web app intentionally does not download models. Setup can place GGUF files
    or model folders here; this function only lists what already exists.
    """
    if not LOCAL_LLM_DIR.exists():
        return []

    models: list[str] = []
    for path in sorted(LOCAL_LLM_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".gguf":
            models.append(path.relative_to(LOCAL_LLM_DIR).as_posix())
        elif path.is_dir() and path != LOCAL_LLM_DIR:
            has_gguf = any(child.is_file() and child.suffix.lower() == ".gguf" for child in path.iterdir())
            if has_gguf:
                models.append(path.relative_to(LOCAL_LLM_DIR).as_posix())
    return models


def merge_model_lists(*groups) -> list[str]:
    merged = []
    for group in groups:
        if not isinstance(group, list):
            continue
        for value in group:
            model = str(value).strip()
            if model and model not in merged:
                merged.append(model)
    return merged


def render_edit_table(result: dict[str, object]) -> str:
    json_name = str(result.get("json_name", ""))
    form_id = f"edit-form-{dom_id(json_name)}"
    detections = result.get("detections", [])
    if not isinstance(detections, list):
        detections = []

    rows = []
    for index, item in enumerate(detections):
        if not isinstance(item, dict):
            continue
        ocr = escape_html(str(item.get("ocr_text", "")))
        clean = escape_html(str(item.get("clean_text", "")))
        translated = escape_html(str(item.get("translated_text") or item.get("translation_error") or ""))
        edited_value = str(item.get("edited_text") or item.get("translated_text") or "")
        edited = escape_html(edited_value)
        warning = ""
        if len(edited_value) > EDIT_LENGTH_WARNING:
            warning = f'<div class="warn">Long: {len(edited_value)} chars</div>'
        rows.append(
            "<tr>"
            f"<td>{index + 1}</td>"
            f"<td>{ocr}</td>"
            f"<td>{clean}</td>"
            f"<td>{translated}</td>"
            "<td>"
            f'<textarea name="edited_text_{index}" form="{form_id}">{edited}</textarea>'
            f"{warning}"
            "</td>"
            "</tr>"
        )

    table = (
        f'<form id="{form_id}" method="post" action="#{form_id}" data-preserve-scroll="true">'
        f'<input type="hidden" name="json_name" value="{escape_attr(json_name)}">'
        '<div class="edit-form-actions">'
        '<button class="secondary" type="submit" name="action" value="save_edits" data-i18n="saveEdited">Save edits</button>'
        '<button class="neutral" type="submit" name="action" value="create_preview" data-i18n="previewTypeset">Create typesetting preview</button>'
        '<button class="neutral" type="submit" name="action" value="create_clean_preview" data-i18n="previewClean">Create text removal preview</button>'
        '<button class="neutral" type="submit" name="action" value="create_final_preview" data-i18n="previewFinal">Create final preview</button>'
        f'<span class="muted" data-i18n="warningNote">Warnings appear over {EDIT_LENGTH_WARNING} characters.</span>'
        "</div>"
        "</form>"
        '<div class="table-scroll">'
        '<table class="edit-table">'
        "<thead><tr><th>#</th><th>OCR</th><th data-i18n=\"clean\">Clean</th><th data-i18n=\"translation\">Translation</th><th data-i18n=\"edited\">Edited</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
        "</div>"
    )
    return table

def save_translation_edits(json_name: str, form_data) -> str:
    json_path = safe_json_path(json_name)
    with json_path.open("r", encoding="utf-8") as file:
        detections = json.load(file)
    if not isinstance(detections, list):
        raise ValueError("Detection JSON must be a list.")
    stem = json_path.name.removesuffix("_detections.json")
    detections = ensure_region_types_for_stem(stem, detections, json_subdir_for_path(json_path))

    for index, item in enumerate(detections):
        if not isinstance(item, dict):
            continue
        key = f"edited_text_{index}"
        if key not in form_data:
            # プレビュー作成などのPOSTで編集欄が送信されなかった場合、
            # 既存の翻訳・編集テキストを空文字で壊さないようにします。
            edited = str(item.get("edited_text") or "").strip()
        else:
            edited = str(form_data.get(key, "")).strip()
        item["edited_text"] = edited
        item["edited_length"] = len(edited)
        item["edited_length_warning"] = len(edited) > EDIT_LENGTH_WARNING

    save_json(detections, json_path)
    return relative_to_root(json_path, DATA_DIR)


def retranslate_existing_page(json_name: str, form: dict[str, object]) -> str:
    json_path = safe_json_path(json_name)
    with json_path.open("r", encoding="utf-8") as file:
        detections = json.load(file)
    if not isinstance(detections, list):
        raise ValueError("Detection JSON must be a list.")

    stem = json_path.name.removesuffix("_detections.json")
    detections = ensure_region_types_for_stem(stem, detections, json_subdir_for_path(json_path))
    llm_request = build_llm_request(form)
    detections = translate_detections(detections, llm_request)
    for item in detections:
        if not isinstance(item, dict):
            continue
        item["edited_text"] = str(item.get("translated_text") or "")
        item["edited_length"] = len(item["edited_text"])
        item["edited_length_warning"] = item["edited_length"] > EDIT_LENGTH_WARNING
        if item["edited_text"]:
            item.pop("translation_error", None)
            item.pop("page_translation_error", None)
    save_json(detections, json_path)
    return relative_to_root(json_path, DATA_DIR)


def result_from_json_name(json_name: str) -> dict[str, object]:
    json_path = safe_json_path(json_name)
    with json_path.open("r", encoding="utf-8") as file:
        detections = json.load(file)
    if not isinstance(detections, list):
        raise ValueError("Detection JSON must be a list.")

    stem = json_path.name.removesuffix("_detections.json")
    detections = ensure_region_types_for_stem(stem, detections, json_subdir_for_path(json_path))
    output_dir = output_dir_for_json(json_path)
    output_rel_dir = output_dir.relative_to(OUTPUT_DIR).as_posix() if output_dir != OUTPUT_DIR else ""
    output_name = f"{stem}_detected.jpg"
    output_path = output_dir / output_name
    preview_name = f"{stem}_typeset_preview.jpg"
    preview_path = output_dir / preview_name
    clean_name = f"{stem}_text_removed_preview.jpg"
    clean_path = output_dir / clean_name
    final_name = f"{stem}_final_preview.jpg"
    final_path = output_dir / final_name
    output_rel = f"{output_rel_dir}/{output_name}" if output_rel_dir else output_name
    preview_rel = f"{output_rel_dir}/{preview_name}" if output_rel_dir else preview_name
    clean_rel = f"{output_rel_dir}/{clean_name}" if output_rel_dir else clean_name
    final_rel = f"{output_rel_dir}/{final_name}" if output_rel_dir else final_name
    json_rel = relative_to_root(json_path, DATA_DIR)
    source_image_url = ""
    try:
        source_path = find_source_image(stem, json_subdir_for_path(json_path))
        if source_path.is_relative_to(INPUT_DIR):
            source_image_url = url_for("serve_input", filename=relative_to_root(source_path, INPUT_DIR))
    except FileNotFoundError:
        source_image_url = ""
    json_text = json.dumps(detections, ensure_ascii=False, indent=2)
    return {
        "input_name": json_rel,
        "count": len(detections),
        "detections": detections,
        "output_name": output_rel,
        "json_name": json_rel,
        "source_image_url": source_image_url,
        "image_url": url_for("serve_output", filename=output_rel) if output_path.exists() else "",
        "preview_name": preview_name if preview_path.exists() else "",
        "preview_url": url_for("serve_output", filename=preview_rel) if preview_path.exists() else "",
        "clean_name": clean_name if clean_path.exists() else "",
        "clean_url": url_for("serve_output", filename=clean_rel) if clean_path.exists() else "",
        "final_name": final_name if final_path.exists() else "",
        "final_url": url_for("serve_output", filename=final_rel) if final_path.exists() else "",
        "json_url": url_for("serve_data", filename=json_rel),
        "download_url": url_for("download_page_zip", json_name=json_rel),
        "source_text_url": url_for("download_text_file", kind="source", json_name=json_rel),
        "translation_text_url": url_for("download_text_file", kind="translation", json_name=json_rel),
        "json_text": json_text,
    }


def create_typesetting_preview(json_name: str) -> str:
    json_path = safe_json_path(json_name)
    stem = json_path.name.removesuffix("_detections.json")
    with json_path.open("r", encoding="utf-8") as file:
        detections = json.load(file)
    if not isinstance(detections, list):
        raise ValueError("Detection JSON must be a list.")
    detections = ensure_region_types_for_stem(stem, detections, json_subdir_for_path(json_path))

    source_path = find_source_image(stem, json_subdir_for_path(json_path))
    image = Image.open(source_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)

    for item in detections:
        if not isinstance(item, dict):
            continue
        if not should_process_text_region(item):
            continue
        text = str(item.get("edited_text") or item.get("translated_text") or "").strip()
        if not text:
            continue
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = clamp_bbox(bbox, image.size)
        text_box = inset_bbox((x1, y1, x2, y2), 7)
        draw.rounded_rectangle(text_box, radius=8, fill=(255, 255, 255, 226), outline=(30, 90, 180, 220), width=2)
        draw_text_in_box(draw, text, inset_bbox(text_box, 6))

    combined = Image.alpha_composite(image, overlay).convert("RGB")
    preview_name = f"{stem}_typeset_preview.jpg"
    output_dir = output_dir_for_json(json_path)
    ensure_directories(output_dir)
    preview_path = output_dir / preview_name
    combined.save(preview_path, format="JPEG", quality=95)
    return preview_name


def create_clean_text_preview(json_name: str) -> str:
    json_path = safe_json_path(json_name)
    stem = json_path.name.removesuffix("_detections.json")
    with json_path.open("r", encoding="utf-8") as file:
        detections = json.load(file)
    if not isinstance(detections, list):
        raise ValueError("Detection JSON must be a list.")
    detections = ensure_region_types_for_stem(stem, detections, json_subdir_for_path(json_path))

    source_path = find_source_image(stem, json_subdir_for_path(json_path))
    image = build_text_removed_image(source_path, detections)
    clean_name = f"{stem}_text_removed_preview.jpg"
    output_dir = output_dir_for_json(json_path)
    ensure_directories(output_dir)
    clean_path = output_dir / clean_name
    image.save(clean_path, format="JPEG", quality=95)
    return clean_name


def create_final_preview(json_name: str) -> str:
    json_path = safe_json_path(json_name)
    stem = json_path.name.removesuffix("_detections.json")
    with json_path.open("r", encoding="utf-8") as file:
        detections = json.load(file)
    if not isinstance(detections, list):
        raise ValueError("Detection JSON must be a list.")
    detections = ensure_region_types_for_stem(stem, detections, json_subdir_for_path(json_path))

    source_path = find_source_image(stem, json_subdir_for_path(json_path))

    # 最終プレビューでは、吹き出し内セリフだけを白く消して英語横書きで写植します。
    # オノマトペや背景直書き文字は絵と一体化した漫画表現なので、デフォルトでは何もしません。
    # ここで四角い座布団を敷くと、背景色に近い不自然な板が出たり、絵を大きく隠したりします。
    source_image = Image.open(source_path).convert("RGB")
    base_image = build_text_removed_image(
        source_path,
        detections,
        only_with_translation=True,
    ).convert("RGBA")
    draw_text = ImageDraw.Draw(base_image)

    for item in detections:
        if not isinstance(item, dict):
            continue
        if not should_process_text_region(item):
            continue
        text = str(item.get("edited_text") or item.get("translated_text") or "").strip()
        bbox = item.get("bbox")
        if not text or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        text_box = bubble_text_box(source_image, bbox)
        draw_text_in_box(
            draw_text,
            text,
            inset_bbox(text_box, 8),
            text_color=(10, 18, 28, 255),
            stroke_color=None,
            stroke_width=0,
        )

    final_name = f"{stem}_final_preview.jpg"
    output_dir = output_dir_for_json(json_path)
    ensure_directories(output_dir)
    final_path = output_dir / final_name
    base_image.convert("RGB").save(final_path, format="JPEG", quality=95)
    return final_name


def build_text_removed_image(
    source_path: Path,
    detections: list[object],
    only_with_translation: bool = False,
) -> Image.Image:
    image = Image.open(source_path).convert("RGB")
    for item in detections:
        if not isinstance(item, dict):
            continue
        if not should_process_text_region(item):
            continue
        if only_with_translation:
            text = str(item.get("edited_text") or item.get("translated_text") or "").strip()
            if not text:
                # Final previews leave untranslated bubbles untouched so failed translations do not erase source text.
                continue
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        clean_text_region(image, bbox)
    return image


def bubble_text_box(image: Image.Image, bbox: list[object]) -> tuple[int, int, int, int]:
    source_box = clamp_bbox(bbox, image.size)
    fill_box = expanded_bbox(source_box, image.size)
    mask = build_bubble_interior_mask(image, source_box, fill_box)
    mask_box = mask.getbbox()
    if not mask_box:
        return source_box
    return clamp_tuple_bbox(mask_box, image.size)


def clamp_tuple_bbox(
    box: tuple[int, int, int, int],
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = [int(value) for value in box]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2



def clean_text_region(image: Image.Image, bbox: list[object]) -> None:
    source_box = clamp_bbox(bbox, image.size)
    fill_box = expanded_bbox(source_box, image.size)
    interior_mask = build_bubble_interior_mask(image, source_box, fill_box)
    fill_mask = build_bubble_fill_shape_mask(image.size, interior_mask, source_box)

    patch = Image.new("RGB", image.size, (255, 255, 255))
    image.paste(patch, mask=fill_mask)


def clamp_bbox(bbox: list[object], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = [int(value) for value in bbox]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def inset_bbox(box: tuple[int, int, int, int], inset: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return min(x1 + inset, x2 - 1), min(y1 + inset, y2 - 1), max(x2 - inset, x1 + 1), max(y2 - inset, y1 + 1)


def expanded_bbox(
    box: tuple[int, int, int, int],
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    width, height = image_size
    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = max(18, int(box_w * 1.8), int(box_h * 0.46))
    pad_y = max(14, int(box_h * 0.38), int(box_w * 0.8))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def build_bubble_fill_shape_mask(
    image_size: tuple[int, int],
    interior_mask: Image.Image,
    source_box: tuple[int, int, int, int],
) -> Image.Image:
    mask_box = interior_mask.getbbox()
    if not mask_box:
        return fallback_rounded_mask(image_size, source_box)

    x1, y1, x2, y2 = clamp_tuple_bbox(mask_box, image_size)
    width = x2 - x1
    height = y2 - y1
    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)
    pad_x = max(1, min(5, width // 40))
    pad_y = max(1, min(5, height // 40))
    box = (x1 + pad_x, y1 + pad_y, x2 - pad_x, y2 - pad_y)
    if width > height * 1.35 or height > width * 1.15:
        draw.ellipse(box, fill=255)
    else:
        radius = max(8, min(width, height) // 4)
        draw.rounded_rectangle(box, radius=radius, fill=255)
    return mask.filter(ImageFilter.GaussianBlur(0.35))



def build_bubble_interior_mask(
    image: Image.Image,
    source_box: tuple[int, int, int, int],
    fill_box: tuple[int, int, int, int],
) -> Image.Image:
    fx1, fy1, fx2, fy2 = fill_box
    crop = image.crop(fill_box).convert("RGB")
    crop_w, crop_h = crop.size
    pixels = crop.load()
    sx1, sy1, sx2, sy2 = source_box
    local_seed_box = (
        max(0, sx1 - fx1),
        max(0, sy1 - fy1),
        min(crop_w, sx2 - fx1),
        min(crop_h, sy2 - fy1),
    )

    candidates = bytearray(crop_w * crop_h)
    for y in range(crop_h):
        for x in range(crop_w):
            r, g, b = pixels[x, y]
            if is_bubble_white(r, g, b):
                candidates[y * crop_w + x] = 1

    seeds = collect_white_seeds(candidates, crop_w, crop_h, local_seed_box)
    if not seeds:
        return fallback_rounded_mask(image.size, source_box)

    visited = bytearray(crop_w * crop_h)
    queue: deque[tuple[int, int]] = deque(seeds)
    while queue:
        x, y = queue.popleft()
        index = y * crop_w + x
        if visited[index] or not candidates[index]:
            continue
        visited[index] = 1
        if x > 0:
            queue.append((x - 1, y))
        if x + 1 < crop_w:
            queue.append((x + 1, y))
        if y > 0:
            queue.append((x, y - 1))
        if y + 1 < crop_h:
            queue.append((x, y + 1))

    local_mask = Image.frombytes("L", (crop_w, crop_h), bytes(255 if value else 0 for value in visited))
    local_mask = local_mask.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(0.9))

    full_mask = Image.new("L", image.size, 0)
    full_mask.paste(local_mask, fill_box[:2])
    return full_mask


def collect_white_seeds(
    candidates: bytearray,
    width: int,
    height: int,
    seed_box: tuple[int, int, int, int],
) -> list[tuple[int, int]]:
    x1, y1, x2, y2 = seed_box
    seeds = []
    step_x = max(1, (x2 - x1) // 8)
    step_y = max(1, (y2 - y1) // 8)
    for y in range(y1, y2, step_y):
        for x in range(x1, x2, step_x):
            if candidates[y * width + x]:
                seeds.append((x, y))
    if seeds:
        return seeds

    cx = max(0, min(width - 1, (x1 + x2) // 2))
    cy = max(0, min(height - 1, (y1 + y2) // 2))
    radius = max(4, min(width, height) // 8)
    for y in range(max(0, cy - radius), min(height, cy + radius + 1)):
        for x in range(max(0, cx - radius), min(width, cx + radius + 1)):
            if candidates[y * width + x]:
                seeds.append((x, y))
    return seeds


def is_bubble_white(r: int, g: int, b: int) -> bool:
    lightness = (r + g + b) / 3
    chroma = max(r, g, b) - min(r, g, b)
    return lightness >= 218 and chroma <= 46


def estimate_inner_white(
    image: Image.Image,
    source_box: tuple[int, int, int, int],
    fill_box: tuple[int, int, int, int],
    mask: Image.Image,
) -> tuple[int, int, int]:
    fx1, fy1, fx2, fy2 = fill_box
    crop = image.crop(fill_box).convert("RGB")
    mask_crop = mask.crop(fill_box)
    pixels = crop.load()
    mask_pixels = mask_crop.load()
    samples = []
    for y in range(crop.height):
        for x in range(crop.width):
            if mask_pixels[x, y] < 128:
                continue
            r, g, b = pixels[x, y]
            if is_bubble_white(r, g, b):
                samples.append((r, g, b))
    if len(samples) < 12:
        x1, y1, x2, y2 = source_box
        return estimate_fill_color(image, (x1, y1, x2, y2))
    channels = []
    for channel in range(3):
        values = sorted(pixel[channel] for pixel in samples)
        midpoint = len(values) // 2
        channels.append(values[midpoint])
    return tuple(max(244, min(255, value)) for value in channels)


def fallback_rounded_mask(
    image_size: tuple[int, int],
    box: tuple[int, int, int, int],
) -> Image.Image:
    x1, y1, x2, y2 = box
    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)
    pad = 1
    draw.rounded_rectangle((x1 - pad, y1 - pad, x2 + pad, y2 + pad), radius=8, fill=255)
    return mask


def estimate_fill_color(image: Image.Image, bbox: tuple[int, int, int, int]) -> tuple[int, int, int]:
    x1, y1, x2, y2 = bbox
    width, height = image.size
    pad = 8
    samples = []
    regions = [
        (max(0, x1 - pad), max(0, y1 - pad), min(width, x2 + pad), max(0, y1)),
        (max(0, x1 - pad), min(height, y2), min(width, x2 + pad), min(height, y2 + pad)),
        (max(0, x1 - pad), max(0, y1), max(0, x1), min(height, y2)),
        (min(width, x2), max(0, y1), min(width, x2 + pad), min(height, y2)),
    ]
    for region in regions:
        if region[2] <= region[0] or region[3] <= region[1]:
            continue
        crop = image.crop(region).resize((1, 1))
        samples.append(crop.getpixel((0, 0)))
    if not samples:
        return (255, 255, 255)
    avg = tuple(int(sum(pixel[channel] for pixel in samples) / len(samples)) for channel in range(3))
    if sum(avg) > 650:
        return (255, 255, 255)
    return avg


def find_source_image(stem: str, preferred_subdir: Path | None = None) -> Path:
    search_input_dirs = []
    search_output_dirs = []
    if preferred_subdir and str(preferred_subdir) != ".":
        search_input_dirs.append(INPUT_DIR / preferred_subdir)
        search_output_dirs.append(OUTPUT_DIR / preferred_subdir)
    search_input_dirs.append(INPUT_DIR)
    search_output_dirs.append(OUTPUT_DIR)

    for input_dir in search_input_dirs:
        for suffix in ALLOWED_EXTENSIONS:
            candidate = input_dir / f"{stem}{suffix}"
            if candidate.exists():
                return candidate

    for suffix in ALLOWED_EXTENSIONS:
        matches = sorted(INPUT_DIR.rglob(f"{stem}{suffix}"), key=lambda path: path.stat().st_mtime, reverse=True)
        if matches:
            return matches[0]

    for path in INPUT_DIR.rglob("*"):
        if path.is_file() and path.stem == stem and path.suffix.lower() in ALLOWED_EXTENSIONS:
            return path

    for output_dir in search_output_dirs:
        detected = output_dir / f"{stem}_detected.jpg"
        if detected.exists():
            return detected
    detected_matches = sorted(OUTPUT_DIR.rglob(f"{stem}_detected.jpg"), key=lambda path: path.stat().st_mtime, reverse=True)
    if detected_matches:
        return detected_matches[0]
    raise FileNotFoundError(f"Source image was not found for: {stem}")


def draw_text_in_box(
    draw: ImageDraw.ImageDraw,
    text: str,
    box: tuple[int, int, int, int],
    text_color=(10, 18, 28, 255),
    stroke_color=None,
    stroke_width: int = 0,
) -> None:
    x1, y1, x2, y2 = box
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)

    cleaned_text = " ".join(str(text).split())
    if not cleaned_text:
        return

    max_font_size = min(96, max(14, int(min(width * 0.22, height * 0.18))))
    min_font_size = 11
    for font_size in range(max_font_size, min_font_size - 1, -1):
        font = load_preview_font(font_size)
        lines = wrap_text_for_box(cleaned_text, font, width, draw)
        line_gap = max(2, font_size // 5)
        total_height = lines_total_height(draw, lines, font, line_gap)
        if lines and total_height <= height and all(text_size(draw, line, font)[0] <= width for line in lines):
            draw_centered_lines(
                draw,
                lines,
                font,
                box,
                text_color,
                stroke_color,
                stroke_width,
                line_gap,
            )
            return

    # 最小サイズでも入らない場合は、bbox内に収まる量だけ残して末尾を省略します。
    font = load_preview_font(min_font_size)
    line_gap = 2
    lines = fit_text_with_ellipsis(cleaned_text, font, width, height, draw, line_gap)
    draw_centered_lines(draw, lines, font, box, text_color, stroke_color, stroke_width, line_gap)


def wrap_text_for_box(text: str, font: ImageFont.ImageFont, width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    words: list[str] = []
    for word in text.split():
        words.extend(split_long_word(word, font, width, draw))
    if not words:
        return [text]
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if text_size(draw, candidate, font)[0] <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def split_long_word(word: str, font: ImageFont.ImageFont, width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    """英語の長い単語やURL風文字列もbbox外へ出さないため、必要なら文字単位で分割します。"""
    if text_size(draw, word, font)[0] <= width:
        return [word]

    chunks: list[str] = []
    current = ""
    for char in word:
        candidate = f"{current}{char}"
        if current and text_size(draw, candidate, font)[0] > width:
            chunks.append(current)
            current = char
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks or [word]


def lines_total_height(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.ImageFont,
    line_gap: int,
) -> int:
    if not lines:
        return 0
    heights = [max(1, text_size(draw, line, font)[1]) for line in lines]
    return sum(heights) + max(0, len(lines) - 1) * line_gap


def fit_text_with_ellipsis(
    text: str,
    font: ImageFont.ImageFont,
    width: int,
    height: int,
    draw: ImageDraw.ImageDraw,
    line_gap: int,
) -> list[str]:
    ellipsis = "…"
    candidate = text
    while candidate:
        lines = wrap_text_for_box(f"{candidate}{ellipsis}", font, width, draw)
        if lines_total_height(draw, lines, font, line_gap) <= height:
            return lines
        candidate = candidate[:-1].rstrip()
    return [ellipsis] if text_size(draw, ellipsis, font)[0] <= width else []


def draw_centered_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.ImageFont,
    box: tuple[int, int, int, int],
    text_color,
    stroke_color,
    stroke_width: int,
    line_gap: int,
) -> None:
    x1, y1, x2, y2 = box
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    total_height = lines_total_height(draw, lines, font, line_gap)
    y = y1 + max(0, (height - total_height) // 2)
    for line in lines:
        line_width, line_height = text_size(draw, line, font)
        x = x1 + max(0, (width - line_width) // 2)
        draw.text(
            (x, y),
            line,
            fill=text_color,
            font=font,
            stroke_width=stroke_width,
            stroke_fill=stroke_color,
        )
        y += max(1, line_height) + line_gap


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def load_preview_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def list_detection_json_files() -> list[str]:
    return sorted(
        path.relative_to(DATA_DIR).as_posix()
        for path in DATA_DIR.rglob("*_detections.json")
        if path.is_file()
    )


def safe_json_path(json_name: str) -> Path:
    relative = Path(str(json_name).replace("\\", "/"))
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError("Invalid JSON path.")
    if not relative.name.endswith("_detections.json"):
        raise ValueError("Only *_detections.json files can be edited.")
    path = (DATA_DIR / relative).resolve()
    data_root = DATA_DIR.resolve()
    if data_root not in path.parents and path != data_root:
        raise ValueError("JSON path is outside data directory.")
    if not path.exists():
        raise FileNotFoundError(f"JSON file was not found: {relative.as_posix()}")
    return path


def escape_html(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def escape_attr(value: str) -> str:
    return escape_html(value).replace(" ", "_")


def dom_id(value: str) -> str:
    safe = []
    for char in str(value):
        if char.isalnum():
            safe.append(char)
        else:
            safe.append("-")
    return "".join(safe).strip("-") or "item"


def default_form() -> dict[str, object]:
    llm_settings = SETTINGS.get("llm", {})
    return {
        "enable_ocr": bool(SETTINGS.get("enable_ocr", True)),
        "llm_provider": llm_settings.get("provider", "none"),
        "source_language": llm_settings.get("source_language", "Auto"),
        "target_language": llm_settings.get("target_language", "English"),
        "openai_model": llm_settings.get("openai_model", "gpt-5.2"),
        "gemini_model": llm_settings.get("gemini_model", "gemini-2.5-flash"),
        "ollama_model": llm_settings.get("ollama_model", "dolphin-llama3:8b"),
    }


def form_from_request() -> dict[str, object]:
    provider = request.form.get("llm_provider", "none")
    llm_settings = SETTINGS.get("llm", {})
    return {
        "enable_ocr": request.form.get("enable_ocr") == "on",
        "llm_provider": provider,
        "source_language": request.form.get("source_language", "Auto").strip() or "Auto",
        "target_language": request.form.get("target_language", "English").strip() or "English",
        "openai_model": request.form.get("openai_model", "").strip()
        or llm_settings.get("openai_model", "gpt-5.2"),
        "gemini_model": request.form.get("gemini_model", "").strip()
        or llm_settings.get("gemini_model", "gemini-2.5-flash"),
        "api_key": request.form.get("api_key", "").strip(),
        "ollama_model": request.form.get("ollama_model", "").strip()
        or llm_settings.get("ollama_model", "dolphin-llama3:8b"),
    }


def resolve_available_ollama_model(model: str) -> str:
    available = list_ollama_models()
    if not available:
        return model
    normalized = normalize_ollama_model_reference(model)
    for candidate in available:
        if candidate == normalized:
            return candidate
    lowered = normalized.lower()
    for candidate in available:
        if candidate.lower() == lowered:
            return candidate
    for candidate in available:
        candidate_lower = candidate.lower()
        if candidate_lower.startswith(lowered) or lowered.startswith(candidate_lower):
            return candidate
    preferred_terms = ("qwen3-8b-erp", "qwen3:14b", "qwen3-ja", "qwen2.5:14b")
    for term in preferred_terms:
        for candidate in available:
            if term in candidate.lower():
                return candidate
    return available[0]


def build_llm_request(form: dict[str, object]) -> LLMRequest:
    provider = str(form.get("llm_provider", "none"))
    if provider == "ollama":
        model = normalize_ollama_model_reference(str(form.get("ollama_model", "")))
        model = resolve_available_ollama_model(model)
        if not model:
            raise ValueError(
                "No prepared Ollama model was selected. Start Ollama or check D:\\Ollama\\models."
            )
    elif provider == "gemini":
        model = str(form.get("gemini_model", SETTINGS.get("llm", {}).get("gemini_model", "gemini-2.5-flash")))
    elif provider == "openai":
        model = str(form.get("openai_model", SETTINGS.get("llm", {}).get("openai_model", "gpt-5.2")))
    else:
        model = ""

    return LLMRequest(
        provider=provider,
        model=model,
        target_language=str(form.get("target_language", "English")),
        api_key=str(form.get("api_key", "")),
        source_language=str(form.get("source_language", "Auto")),
    )


def get_radar() -> MangaRadar:
    global RADAR
    if RADAR is None:
        RADAR = MangaRadar(
            model_name=SETTINGS["model_name"],
            target_class=SETTINGS.get("target_class", "text"),
            score_threshold=SETTINGS.get("score_threshold", 0.4),
            device=SETTINGS.get("device", "auto"),
        )
    return RADAR


def get_ocr() -> MangaTextOCR:
    global OCR
    if OCR is None:
        OCR = MangaTextOCR()
    return OCR


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 10000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not create a unique upload name for: {path.name}")


def find_available_port(host: str = "127.0.0.1", start_port: int = 7860) -> int:
    for port in range(start_port, start_port + 50):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind((host, port))
            return port
        except OSError:
            continue
    raise RuntimeError(f"No available local port found from {start_port} to {start_port + 49}.")


if __name__ == "__main__":
    host = "127.0.0.1"
    requested_port = int(os.environ.get("MANGATRANSLATOR_PORT", "7860"))
    port = find_available_port(host=host, start_port=requested_port)
    print(f"Open http://{host}:{port} in your browser.")
    app.run(host=host, port=port, debug=False)
