from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image


CLASS_NAMES = {
    0: "body",
    1: "text",
    2: "frame",
}

INPUT_SIZE = 1280


class MangaRadar:
    """Hugging Face ONNX detector wrapper for Manga109-s RT-DETRv4."""

    def __init__(
        self,
        model_name: str,
        target_class: str = "text",
        score_threshold: float = 0.4,
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.target_class = str(target_class).strip().lower()
        self.score_threshold = float(score_threshold)

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self.ort = ort
        self.providers = self._resolve_providers(device)

        try:
            print(f"[MangaRadar] Preparing Hugging Face model: {self.model_name}")
            model_path = hf_hub_download(repo_id=self.model_name, filename="model.onnx")
            print(f"[MangaRadar] Model file: {model_path}")
            print(f"[MangaRadar] ONNX providers: {', '.join(self.providers)}")
            self.session = self.ort.InferenceSession(model_path, providers=self.providers)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load MangaRadar model.\n"
                f"Model name: {self.model_name}\n"
                "Check these points:\n"
                "  1. Internet access is available for the first model download.\n"
                "  2. requirements.txt has been installed.\n"
                "  3. Hugging Face model.onnx can be downloaded.\n"
                f"Original error: {exc}"
            ) from exc

    def detect_image(self, image_path: str | Path) -> list[dict[str, Any]]:
        """Run object detection on one image and return filtered detections."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file was not found: {path}")

        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to open image: {path}\nOriginal error: {exc}") from exc

        return self.detect_pil(image)

    def detect_pil(self, image: Image.Image) -> list[dict[str, Any]]:
        """Run object detection on a PIL image and return filtered detections."""
        try:
            image_array, original_size = self._preprocess(image)
            input_names = {item.name for item in self.session.get_inputs()}
            inputs: dict[str, np.ndarray] = {}

            if "images" in input_names:
                inputs["images"] = image_array
            else:
                inputs[self.session.get_inputs()[0].name] = image_array

            if "orig_target_sizes" in input_names:
                inputs["orig_target_sizes"] = original_size

            outputs = self.session.run(None, inputs)
        except Exception as exc:
            raise RuntimeError(
                "Inference failed. Check the image format, memory size, and onnxruntime setup.\n"
                f"Original error: {exc}"
            ) from exc

        return self._format_outputs(outputs)

    def _preprocess(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        width, height = image.size
        resized = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        array = array.transpose(2, 0, 1)[None]
        original_size = np.array([[width, height]], dtype=np.int64)
        return array, original_size

    def _format_outputs(self, outputs: list[np.ndarray]) -> list[dict[str, Any]]:
        if len(outputs) < 3:
            raise RuntimeError("Unexpected model outputs. Expected labels, boxes, and scores.")

        labels = np.asarray(outputs[0])[0]
        boxes = np.asarray(outputs[1])[0]
        scores = np.asarray(outputs[2])[0]
        detections: list[dict[str, Any]] = []

        for label_id, box, score in zip(labels, boxes, scores):
            score_value = float(score)
            if score_value < self.score_threshold:
                continue

            label = CLASS_NAMES.get(int(label_id), str(int(label_id)))
            if self.target_class and label != self.target_class:
                continue

            x1, y1, x2, y2 = [int(round(float(value))) for value in box]
            detections.append(
                {
                    "label": label,
                    "score": round(score_value, 4),
                    "bbox": [x1, y1, x2, y2],
                }
            )

        detections.sort(key=lambda item: item["score"], reverse=True)
        return detections

    def _resolve_providers(self, device: str) -> list[str]:
        normalized = str(device).strip().lower()
        available = self.ort.get_available_providers()
        has_cuda = "CUDAExecutionProvider" in available

        if normalized == "auto":
            if has_cuda:
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]
            return ["CPUExecutionProvider"]

        if normalized == "cuda":
            if not has_cuda:
                raise RuntimeError(
                    "settings.json requested device=cuda, but CUDAExecutionProvider is not available. "
                    "Install onnxruntime-gpu for GPU, or set device to auto/cpu."
                )
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        if normalized == "cpu":
            return ["CPUExecutionProvider"]

        raise ValueError("device must be one of: auto, cpu, cuda.")
