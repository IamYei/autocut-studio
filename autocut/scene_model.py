"""Fast multi-class visual scene classifier (ONNX) + dataset export for training.

Designed for speed (<2 ms per 32-frame batch on CoreML/CUDA/CPU) and program-
agnostic broadcast segmentation across weekly shows, year-end festivals, and
award ceremonies.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .media import FrameIndex, MediaError, read_frame_png, write_json
from .vision import PROVIDERS

SCENE_MODEL_PATH = Path(__file__).resolve().parents[1] / "programs" / "scene-classifier.onnx"
SCENE_LABELS = ("stage", "mc_studio", "title_card", "award_board", "vcr_intro", "ad_transition")
SCENE_SIZE = (96, 54)
SCENE_BATCH = 32


def scene_tensor(image: Image.Image) -> np.ndarray:
    resized = image.convert("RGB").resize(SCENE_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0


class FastSceneClassifier:
    """Lightweight batched ONNX visual scene classifier."""

    def __init__(self, backend: str = "auto", model: Path = SCENE_MODEL_PATH) -> None:
        if not model.is_file():
            raise MediaError(f"Scene classifier model not found: {model}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise MediaError("Scene classifier requires onnxruntime.") from exc

        available = ort.get_available_providers()
        # Prefer CoreML (Metal GPU / Apple Neural Engine) on macOS and CUDA on Windows/Linux,
        # falling back cleanly to 2-thread CPU if the accelerator cannot partition this graph.
        preferred = "coreml" if sys.platform == "darwin" else "cuda"
        order = (preferred, "cpu") if backend == "auto" else (backend,)
        choices = [name for name in order if PROVIDERS.get(name) in available]
        if not choices:
            choices = ["cpu"] if "CPUExecutionProvider" in available else []
        if not choices:
            raise MediaError(f"No usable ONNX Runtime providers: {available}")

        model_bytes = model.read_bytes()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        errors = []
        selected = "cpu"
        active: list[str] = []
        self.session = None
        for candidate in choices:
            provider = PROVIDERS[candidate]
            providers: list = [provider]
            if candidate == "coreml":
                providers = [(provider, {"MLComputeUnits": "CPUAndGPU", "ModelFormat": "MLProgram"})]
            try:
                session = ort.InferenceSession(model_bytes, sess_options=options, providers=providers)
                active = session.get_providers()
                if provider in active or candidate == "cpu":
                    self.session = session
                    selected = candidate
                    break
            except Exception as exc:
                errors.append(f"{candidate}: {exc}")
        if self.session is None:
            raise MediaError(f"Failed to initialize scene classifier: {'; '.join(errors)}")

        self.info = {
            "model": model.name,
            "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
            "requested_backend": backend,
            "selected_backend": selected,
            "providers": active,
            "labels": list(SCENE_LABELS),
            "frames": 0,
            "inference_seconds": 0.0,
        }

    def predict_images(self, paths: list[Path]) -> list[dict]:
        if not paths:
            return []
        tensor = np.zeros((SCENE_BATCH, 3, SCENE_SIZE[1], SCENE_SIZE[0]), dtype=np.float32)
        results: list[dict] = []
        input_name = self.session.get_inputs()[0].name
        for offset in range(0, len(paths), SCENE_BATCH):
            batch = paths[offset:offset + SCENE_BATCH]
            for row, path in enumerate(batch):
                with Image.open(path) as img:
                    tensor[row] = scene_tensor(img)
            tensor[len(batch):].fill(0)
            started = perf_counter()
            probs, = self.session.run(None, {input_name: tensor})
            self.info["inference_seconds"] += perf_counter() - started
            for path, row_probs in zip(batch, probs[:len(batch)]):
                best = int(np.argmax(row_probs))
                results.append({
                    "path": str(path),
                    "label": SCENE_LABELS[best],
                    "confidence": round(float(row_probs[best]), 4),
                    "scores": {name: round(float(val), 4) for name, val in zip(SCENE_LABELS, row_probs)},
                })
        self.info["frames"] += len(paths)
        return results


def load_scene_classifier(backend: str = "auto", model: Path = SCENE_MODEL_PATH) -> FastSceneClassifier | None:
    if backend == "legacy" or not model.is_file():
        return None
    try:
        return FastSceneClassifier(backend, model=model)
    except MediaError:
        return None


KIND_TO_SCENE_LABEL = {
    "stage": "stage",
    "encore": "stage",
    "mc": "mc_studio",
    "interview": "mc_studio",
    "award": "award_board",
    "chart": "award_board",
    "vcr": "vcr_intro",
    "intro": "vcr_intro",
    "promo": "vcr_intro",
    "ad": "ad_transition",
    "other": "ad_transition",
}


def export_training_dataset(
    source: Path,
    index: FrameIndex,
    timeline: dict,
    destination: Path,
    *,
    samples_per_segment: int = 5,
    width: int = 320,
) -> dict:
    """Export labeled JPEG crops from a reviewed timeline for fast ONNX model training."""
    destination.mkdir(parents=True, exist_ok=True)
    frames_dir = destination / "frames"
    frames_dir.mkdir(exist_ok=True)
    records = []
    label_counts: dict[str, int] = {name: 0 for name in SCENE_LABELS}
    for segment in timeline.get("segments", []):
        kind = str(segment.get("kind", "")).casefold()
        label = KIND_TO_SCENE_LABEL.get(kind)
        if not label:
            continue
        start = int(segment["start_frame"])
        end = int(segment["end_frame"])
        span = end - start
        if span <= 1:
            continue
        count = max(1, min(samples_per_segment, span))
        step = span / (count + 1)
        for idx in range(1, count + 1):
            frame = min(end - 1, max(start, int(round(start + idx * step))))
            out_path = frames_dir / f"{segment['id']}-{frame}.png"
            png = read_frame_png(source, index, frame, width=width, deinterlace=True)
            out_path.write_bytes(png)
            records.append({
                "file": f"frames/{out_path.name}",
                "segment_id": segment["id"],
                "kind": kind,
                "label": label,
                "frame": frame,
                "seconds": round(index.seconds(frame), 3),
            })
            label_counts[label] += 1
    manifest = {
        "schema": "autocut.training-dataset.v1",
        "source": str(source),
        "samples": len(records),
        "label_counts": label_counts,
        "records": records,
    }
    write_json(destination / "dataset.json", manifest)
    return manifest
