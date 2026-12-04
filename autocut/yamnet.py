"""Portable sound features for the broadcast timeline."""

from __future__ import annotations

import numpy as np

from .media import MediaError

RATE = 16000
STFT_LENGTH, STFT_HOP, FFT_LENGTH = 400, 160, 512
PATCH, PATCH_HOP, MEL_BANDS = 96, 48, 64
BATCH = 32


def log_mel(samples: np.ndarray) -> np.ndarray:
    samples = samples.astype(np.float32) / 32768
    minimum = STFT_LENGTH + (PATCH - 1) * STFT_HOP
    hops = max(0, -((minimum - len(samples)) // (PATCH_HOP * STFT_HOP)))
    padded = np.pad(samples, (0, minimum + hops * PATCH_HOP * STFT_HOP - len(samples)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, STFT_LENGTH)[::STFT_HOP]
    window = np.hanning(STFT_LENGTH + 1)[:-1].astype(np.float32)
    bin_hz = np.arange(FFT_LENGTH // 2 + 1) * RATE / FFT_LENGTH
    mel = 1127 * np.log1p(bin_hz / 700)
    edges = np.linspace(1127 * np.log1p(125 / 700), 1127 * np.log1p(7500 / 700), MEL_BANDS + 2)
    rising = (mel[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - mel[:, None]) / (edges[2:] - edges[1:-1])
    matrix = np.maximum(0, np.minimum(rising, falling)).astype(np.float32)
    output = np.empty((len(frames), MEL_BANDS), dtype=np.float32)
    for offset in range(0, len(frames), 4096):
        section = slice(offset, offset + 4096)
        magnitude = np.abs(np.fft.rfft(frames[section] * window, FFT_LENGTH))
        # Accelerate may raise floating-point flags for finite matrix products.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            output[section] = np.log(magnitude @ matrix + .001)
    if not np.isfinite(output).all():
        raise MediaError("Audio spectrogram contains non-finite values.")
    return output


def classify(samples: np.ndarray, model: bytes) -> tuple[np.ndarray, np.ndarray]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise MediaError("Portable audio classification requires ONNX Runtime.") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    try:
        session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise MediaError(f"Could not initialize the portable audio model: {exc}") from exc
    features = log_mel(samples)
    positions = np.arange(0, len(features) - PATCH + 1, PATCH_HOP)
    rows = []
    offsets = np.arange(PATCH)
    for offset in range(0, len(positions), BATCH):
        batch = positions[offset:offset + BATCH]
        patches = features[batch[:, None] + offsets][:, None]
        scores, = session.run(["scores"], {"patches": patches})
        rows.append(scores)
    centers = (positions * STFT_HOP + (PATCH - 1) * STFT_HOP / 2 + STFT_LENGTH / 2) / RATE
    return centers, np.concatenate(rows)


def timeline_scores(centers: np.ndarray, scores: np.ndarray, duration: float) -> np.ndarray:
    """Aggregate YAMNet patches on the detector's 3 s windows, 2.25 s apart."""
    times = np.arange(1.5, max(1.51, duration), 2.25)
    times[0] = min(times[0], duration / 2 if duration < 3 else duration)
    first = np.minimum(np.searchsorted(centers, times - 1.5), len(centers) - 1)
    stop = np.maximum(first + 1, np.searchsorted(centers, times + 1.5, side="right"))
    crowd = scores[:, 3:].max(axis=1)
    means = np.concatenate((scores[:, :3], crowd[:, None]), axis=1)
    sums = np.vstack((np.zeros(4), np.cumsum(means, axis=0, dtype=np.float64)))
    combined = np.clip((sums[stop] - sums[first]) / (stop - first)[:, None], 0, 1)
    # The three event classes have a narrower operating range with YAMNet.
    # Keep music and speech as probabilities and scale the evidence for vocals and crowds.
    combined[:, 2] **= .4
    combined[:, 3] = np.minimum(1, 3 * np.sqrt(combined[:, 3]))
    return np.column_stack((times, combined))
