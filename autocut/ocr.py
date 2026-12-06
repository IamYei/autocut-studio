"""OCR for selected broadcast crops, with Apple Vision and portable PP-OCR."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .media import MediaError

BACKENDS = ("auto", "apple", "portable")
PROGRAMS = Path(__file__).resolve().parents[1] / "programs"
MODELS = (PROGRAMS / "korean-ocr-det.onnx", PROGRAMS / "korean-ocr-rec.onnx")
SWIFT_SOURCE = Path(__file__).with_name("vision_ocr.swift")


def select_backend(backend: str, command: str | None = None) -> str:
    if backend not in BACKENDS:
        raise MediaError(f"Unknown OCR backend: {backend}")
    if command:
        if backend != "auto":
            raise MediaError("Choose an OCR backend or an external OCR command.")
        return "external"
    apple = sys.platform == "darwin" and shutil.which("swiftc") is not None
    if backend == "apple" and not apple:
        raise MediaError("Apple Vision OCR requires macOS and swiftc.")
    return ("apple" if apple else "portable") if backend == "auto" else backend


@lru_cache(maxsize=8)
def _file_digest(path: Path, _mtime: int, _size: int) -> bytes:
    return hashlib.sha256(path.read_bytes()).digest()


def _digest(path: Path) -> bytes:
    info = path.stat()
    return _file_digest(path, info.st_mtime_ns, info.st_size)


class OCR:
    def __init__(self, work: Path, backend: str = "auto", command: str | None = None) -> None:
        self.backend = select_backend(backend, command)
        self.work = work
        self.command = command
        self.model: PortableOCR | None = None

    def cache_key(self) -> bytes:
        if self.backend == "apple":
            # Preserve previously cached Apple results.
            return _digest(SWIFT_SOURCE)
        if self.backend == "external":
            return _digest(Path(shutil.which(self.command) or self.command))
        return hashlib.sha256(_digest(Path(__file__)) + b"".join(map(_digest, MODELS))).digest()

    def read(self, jobs: list[dict], *, allow_partial: bool = False, timeout: float | None = None,
             prefer_cpu: bool = False) -> dict:
        if not jobs:
            return {}
        if self.backend == "portable":
            if self.model is None:
                self.model = PortableOCR(*MODELS)
            results = {job["id"]: {"lines": self.model.read(Path(job["path"]), single_line=job.get("single_line", False))}
                       for job in jobs}
        else:
            args = [self.command]
            if self.backend == "apple":
                cache_root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "autocut" / "bin"
                digest = _digest(SWIFT_SOURCE).hex()[:16]
                try:
                    cache_root.mkdir(parents=True, exist_ok=True)
                    binary = cache_root / f"vision-ocr-{digest}"
                except OSError:
                    self.work.mkdir(parents=True, exist_ok=True)
                    binary = self.work / "vision-ocr"
                if not binary.exists():
                    tmp_bin = binary.with_name(f"{binary.name}.{os.getpid()}.tmp")
                    subprocess.run(["swiftc", "-O", str(SWIFT_SOURCE), "-o", str(tmp_bin)], check=True)
                    os.replace(tmp_bin, binary)
                cpu_mode = prefer_cpu or os.environ.get("AUTOCUT_OCR_CPU") == "1"
                args = [str(binary.resolve()), "--cpu"] if cpu_mode else [str(binary.resolve())]
            try:
                output = subprocess.run(
                    args, input="".join(json.dumps(job) + "\n" for job in jobs), text=True,
                    encoding="utf-8", stdout=subprocess.PIPE, check=True, timeout=timeout,
                )
                lines = output.stdout.splitlines()
            except subprocess.TimeoutExpired as exc:
                if not allow_partial:
                    raise
                lines = (exc.stdout or b"").decode("utf-8", errors="replace").splitlines()
                if lines and not lines[-1].endswith("}"):
                    lines.pop()
            results = {item["id"]: item for item in map(json.loads, lines)}
        requested = {job["id"] for job in jobs}
        if allow_partial:
            return {key: item["lines"] for key, item in results.items()
                    if key in requested and not item.get("error") and item.get("lines")}
        if results.keys() != requested:
            raise MediaError("OCR results did not match the requested image IDs.")
        if any(item.get("error") for item in results.values()):
            raise MediaError("OCR failed on one or more image jobs.")
        return {key: item["lines"] for key, item in results.items()}


class PortableOCR:
    def __init__(self, detection: Path, recognition: Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise MediaError("Portable OCR requires an ONNX Runtime package.") from exc
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 4
        available = set(ort.get_available_providers()) if hasattr(ort, "get_available_providers") else {"CPUExecutionProvider"}
        if os.environ.get("AUTOCUT_OCR_CPU") == "1":
            providers = ["CPUExecutionProvider"]
        else:
            # Prefer GPU providers with FP32 fidelity on Win/Linux; macOS defaults to Apple Vision ANE.
            preferred = ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            providers = [p for p in preferred if p in available] or ["CPUExecutionProvider"]
        try:
            try:
                self.detection = ort.InferenceSession(str(detection), settings, providers=providers)
                self.recognition = ort.InferenceSession(str(recognition), settings, providers=providers)
            except Exception:
                self.detection = ort.InferenceSession(str(detection), settings, providers=["CPUExecutionProvider"])
                self.recognition = ort.InferenceSession(str(recognition), settings, providers=["CPUExecutionProvider"])
            self.characters = [""] + self.recognition.get_modelmeta().custom_metadata_map["character"].splitlines()
            self.characters += [""]  # The exported model has one unused output class.
        except Exception as exc:
            raise MediaError(f"Could not initialize portable OCR: {exc}") from exc

    def read(self, path: Path, *, single_line: bool = False) -> list[dict]:
        with Image.open(path) as opened:
            image = cv2.cvtColor(np.asarray(opened.convert("RGB")), cv2.COLOR_RGB2BGR)
        if single_line:
            text, confidence = self.recognize(image)
            return [{"text": text, "confidence": confidence, "x": 0.0, "y": .5}] if text else []
        height, width = image.shape[:2]
        # A little whitespace helps find boxes right against the crop edges.
        padded = cv2.copyMakeBorder(image, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
        h, w = padded.shape[:2]
        scale = min(1.5, 1536 / max(h, w))
        rows, cols = (max(32, round(dimension * scale / 32) * 32) for dimension in (h, w))
        resized = cv2.resize(padded, (cols, rows))
        tensor = resized.astype(np.float32).transpose(2, 0, 1)[None] / 127.5 - 1
        scores, = self.detection.run(None, {self.detection.get_inputs()[0].name: tensor})
        probability = scores[0, 0]
        bitmap = cv2.dilate((probability > .3).astype(np.uint8), np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, box_w, box_h = cv2.boundingRect(contour)
            if min(box_w, box_h) < 4:
                continue
            local = contour - (x, y)
            mask = cv2.drawContours(np.zeros((box_h, box_w), dtype=np.uint8), [local.astype(np.int32)], -1, 1, -1)
            if cv2.mean(probability[y:y + box_h, x:x + box_w], mask)[0] < .45:
                continue
            size = min(box_w, box_h)
            left = max(0, round((x - .85 * size) * w / cols) - 8)
            top = max(0, round((y - .48 * size) * h / rows) - 8)
            right = min(width, round((x + box_w + .65 * size) * w / cols) - 8)
            bottom = min(height, round((y + box_h + .48 * size) * h / rows) - 8)
            if right > left and bottom > top:
                boxes.append((left, top, right, bottom))
        lines = []
        # Adjacent text on the same line is read together to preserve word gaps.
        rows = []
        for left, top, right, bottom in sorted(boxes):
            for i, (a, b, c, d) in enumerate(rows):
                height_overlap = min(bottom, d) - max(top, b)
                if height_overlap >= .7 * min(bottom - top, d - b) and left - c < .85 * (d - b):
                    rows[i] = (a, min(b, top), max(c, right), max(d, bottom))
                    break
            else:
                rows.append((left, top, right, bottom))
        for left, top, right, bottom in rows:
            text, confidence = self.recognize(image[top:bottom, left:right])
            if any(letter.isalnum() for letter in text) and confidence >= .35:
                lines.append({"text": text, "confidence": confidence, "x": left / width,
                              "y": 1 - (top + bottom) / (2 * height)})
        return lines

    def recognize(self, image: np.ndarray) -> tuple[str, float]:
        height, width = image.shape[:2]
        target_width = min(1536, max(1, round(48 * width / height)))
        resized = cv2.resize(image, (target_width, 48))
        tensor = np.zeros((1, 3, 48, max(320, target_width)), dtype=np.float32)
        tensor[0, :, :, :target_width] = resized.transpose(2, 0, 1) / 127.5 - 1
        output, = self.recognition.run(None, {self.recognition.get_inputs()[0].name: tensor})
        probability = output[0]
        winners = probability.argmax(axis=1)
        keep = (winners != 0) & (winners != np.r_[0, winners[:-1]])
        indexes = winners[keep]
        text = "".join(self.characters[index] for index in indexes).strip()
        confidence = float(probability[keep, indexes].mean()) if len(indexes) else 0.0
        return text, confidence
