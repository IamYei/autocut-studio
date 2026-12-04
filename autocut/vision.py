"""Batched title card inference shared by the broadcast detectors."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .media import MediaError
from .progress import Progress, emit

MODEL = Path(__file__).resolve().parents[1] / "programs" / "stage-card.onnx"
BACKENDS = ("auto", "cpu", "coreml", "cuda", "legacy")
PROVIDERS = {"cpu": "CPUExecutionProvider", "coreml": "CoreMLExecutionProvider", "cuda": "CUDAExecutionProvider"}
BATCH = 32
LABELS = ("background", "inkigayo", "music-bank")
SIZE = (96, 24)
CARD_THRESHOLD = .85


def card_crop(image: Image.Image) -> np.ndarray:
    width, height = image.size
    roi = image.convert("RGB").crop((width // 5, height * 3 // 4, width * 4 // 5, height * 11 // 12))
    return np.asarray(roi.resize(SIZE, Image.Resampling.BILINEAR), dtype=np.float32).transpose(2, 0, 1) / 255


class StageCardModel:
    def __init__(self, backend: str, model: Path = MODEL) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise MediaError("Visual inference requires an ONNX Runtime package.") from exc
        available = ort.get_available_providers()
        preferred = "coreml" if sys.platform == "darwin" else "cuda"
        order = (preferred, "cpu") if backend == "auto" else (backend,)
        choices = [name for name in order if PROVIDERS.get(name) in available]
        if not choices:
            raise MediaError(f"Vision backend {backend!r} is unavailable. ONNX Runtime providers: {available}")
        model_bytes = model.read_bytes()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        errors = []
        for selected in choices:
            provider = PROVIDERS[selected]
            providers = [provider]
            if selected == "coreml":
                providers = [(provider, {"MLComputeUnits": "CPUAndGPU", "ModelFormat": "MLProgram"})]
            try:
                session = ort.InferenceSession(model_bytes, sess_options=options, providers=providers)
                session.disable_fallback()
                active = session.get_providers()
            except Exception as exc:
                errors.append(f"{selected}: {exc}")
                continue
            if provider in active:
                self.session = session
                break
            errors.append(f"{selected}: runtime registered {active}")
        else:
            raise MediaError(f"Could not initialize visual model. {'; '.join(errors)}")
        self.info = {
            "requested_backend": backend, "selected_backend": selected, "providers": active,
            "model_sha256": hashlib.sha256(model_bytes).hexdigest(), "frames": 0,
            "inference_seconds": 0.0, "threshold": CARD_THRESHOLD,
        }
        if errors:
            self.info["initialization_errors"] = errors

    def scan(self, paths: list[Path], programme: str, progress: Progress | None = None) -> dict[int, float]:
        label = LABELS.index(programme)
        tensor = np.zeros((BATCH, 3, SIZE[1], SIZE[0]), dtype=np.float32)
        scores = {}
        for offset in range(0, len(paths), BATCH):
            batch = paths[offset:offset + BATCH]
            for row, path in enumerate(batch):
                with Image.open(path) as image:
                    tensor[row] = card_crop(image)
            tensor[len(batch):].fill(0)
            begin = perf_counter()
            probabilities, = self.session.run(["probabilities"], {"images": tensor})
            self.info["inference_seconds"] += perf_counter() - begin
            batch_scores = {int(path.stem): round(float(probability[label]), 5)
                            for path, probability in zip(batch, probabilities)}
            scores.update(batch_scores)
            emit(progress, "title_scan", "running", processed_frames=len(scores), total_frames=len(paths),
                 sampled_seconds=list(batch_scores), inference_seconds=self.info["inference_seconds"],
                 hits=[{"seconds": second, "score": score} for second, score in batch_scores.items()
                       if score >= CARD_THRESHOLD])
        self.info["frames"] += len(paths)
        return scores


def load_stage_card_model(backend: str) -> StageCardModel | None:
    from importlib.util import find_spec

    if backend == "legacy" or (backend == "auto" and find_spec("onnxruntime") is None):
        return None
    return StageCardModel(backend)
