from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
SETTINGS_PATH = PROJECT_DIR / "config" / "settings.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    print("MangaTranslator Phase 1: text region detection")

    try:
        settings = load_settings()
        input_dir = resolve_project_path(settings["input_dir"])
        output_dir = resolve_project_path(settings["output_dir"])
        data_dir = resolve_project_path(settings["data_dir"])
        ensure_directories(input_dir, output_dir, data_dir)

        image_paths = find_images(input_dir)
        if not image_paths:
            print(f"No image files found in input folder: {input_dir}")
            print("Put jpg / jpeg / png / webp files into input, then run: python app.py")
            return

        try:
            from detector import MangaRadar
        except ImportError as exc:
            raise RuntimeError(
                "Required libraries are not installed. Run: pip install -r requirements.txt. "
                f"Original error: {exc}"
            ) from exc

        radar = MangaRadar(
            model_name=settings["model_name"],
            target_class=settings.get("target_class", "text"),
            score_threshold=settings.get("score_threshold", 0.4),
            device=settings.get("device", "auto"),
        )
        ocr = None
        if settings.get("enable_ocr", False):
            try:
                from ocr import MangaTextOCR

                ocr = MangaTextOCR()
            except Exception as exc:
                print(f"[WARN] MangaOCR is disabled because it could not be loaded: {exc}")

        processed_count = 0
        total_detections = 0

        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = lambda items, **_: items

        for image_path in tqdm(image_paths, desc="Processing images"):
            try:
                detections = radar.detect_image(image_path)
                if ocr is not None:
                    from ocr import add_ocr_to_detections

                    detections = add_ocr_to_detections(
                        image_path,
                        detections,
                        ocr,
                        padding=int(settings.get("ocr_padding", 8)),
                    )
                output_image_path = output_dir / f"{image_path.stem}_detected.jpg"
                json_path = data_dir / f"{image_path.stem}_detections.json"

                draw_detections(image_path, detections, output_image_path)
                save_json(detections, json_path)

                processed_count += 1
                total_detections += len(detections)
                print(
                    f"[OK] {image_path.name}: {len(detections)} detections "
                    f"-> {output_image_path.name}, {json_path.name}"
                )
            except Exception as exc:
                print(f"[ERROR] Failed to process {image_path.name}.")
                print(f"        Reason: {exc}")
                print("        This image was skipped. Continuing with the next image.")

        print("Done.")
        print(f"Processed images: {processed_count} / {len(image_paths)}")
        print(f"Total detections: {total_detections}")
        print(f"Detected images folder: {output_dir}")
        print(f"JSON folder: {data_dir}")

    except Exception as exc:
        print("[FATAL] Could not start the app.")
        print(f"Reason: {exc}")


def load_settings() -> dict[str, Any]:
    if not SETTINGS_PATH.exists():
        raise FileNotFoundError(f"Settings file was not found: {SETTINGS_PATH}")

    try:
        with SETTINGS_PATH.open("r", encoding="utf-8") as file:
            settings = json.load(file)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"settings.json is not valid JSON: {exc}") from exc

    required_keys = ["model_name", "input_dir", "output_dir", "data_dir"]
    missing = [key for key in required_keys if key not in settings]
    if missing:
        raise KeyError(f"settings.json is missing required keys: {', '.join(missing)}")

    return settings


def resolve_project_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def ensure_directories(*directories: Path) -> None:
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def find_images(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def draw_detections(image_path: Path, detections: list[dict[str, Any]], output_path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for index, detection in enumerate(detections, start=1):
        x1, y1, x2, y2 = detection["bbox"]
        draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
        draw.text((x1, max(y1 - 14, 0)), str(index), fill="red", font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="JPEG", quality=95)


def save_json(detections: list[dict[str, Any]], json_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(detections, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
