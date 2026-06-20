from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import Image


class MangaTextOCR:
    """Lazy MangaOCR wrapper for detected manga text boxes."""

    def __init__(self) -> None:
        try:
            from manga_ocr import MangaOcr
        except ImportError as exc:
            raise RuntimeError(
                "manga-ocr is not installed. Run: pip install -r requirements.txt"
            ) from exc

        print("[MangaOCR] Loading OCR model...")
        self.model = MangaOcr()

    def read_crop(self, image: Image.Image) -> str:
        text = self.model(image)
        return str(text).strip()


def clean_ocr_text(text: str) -> str:
    cleaned = repair_mojibake(str(text)).replace("\u3000", " ").strip()
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = cleaned.replace("｡", "。").replace("､", "、")
    cleaned = re.sub(r"([。、！？!?])\1{2,}", r"\1\1", cleaned)
    return cleaned


def repair_mojibake(text: str) -> str:
    """UTF-8の日本語がcp932として化けた時だけ、元の文字列へ戻します。

    MangaOCRの結果が「縺」「繧」を多く含む文字化けになると、LLMは翻訳できません。
    典型的な文字化けだけを復元し、正常な日本語はそのまま残します。
    """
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
    markers = ("縺", "繧", "譁", "荳", "鬆", "蜷", "\x80", "ｼ")
    return sum(text.count(marker) for marker in markers)


def add_ocr_to_detections(
    image_path: str | Path,
    detections: list[dict[str, Any]],
    ocr: MangaTextOCR,
    padding: int = 8,
) -> list[dict[str, Any]]:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    enriched: list[dict[str, Any]] = []

    for detection in detections:
        item = dict(detection)
        x1, y1, x2, y2 = item["bbox"]
        crop_box = (
            max(0, int(x1) - padding),
            max(0, int(y1) - padding),
            min(width, int(x2) + padding),
            min(height, int(y2) + padding),
        )

        try:
            crop = image.crop(crop_box)
            item["ocr_text"] = repair_mojibake(ocr.read_crop(crop))
            item["clean_text"] = clean_ocr_text(item["ocr_text"])
        except Exception as exc:
            item["ocr_text"] = ""
            item["clean_text"] = ""
            item["ocr_error"] = str(exc)

        enriched.append(item)

    return enriched
