"""Shared dissolve, blackout, and shot-cut boundary scoring utilities."""

from __future__ import annotations

import numpy as np


def dissolve_strength(frames: np.ndarray, span: int) -> np.ndarray:
    """Measure consistent pixel displacement through four successive blend intervals."""
    scores = np.zeros(len(frames), dtype=np.float32)
    if span < 1 or len(frames) <= 4 * span:
        return scores
    count = len(frames) - 4 * span
    pixels = frames.reshape(len(frames), -1).astype(np.float32)
    steps = [
        pixels[offset + span:offset + span + count] - pixels[offset:offset + count]
        for offset in range(0, 4 * span, span)
    ]
    lengths = [np.linalg.norm(step, axis=1) for step in steps]
    agreement = np.minimum.reduce([
        np.einsum("ij,ij->i", first, second) / (a * b + 1e-6)
        for first, second, a, b in zip(steps, steps[1:], lengths, lengths[1:])
    ])
    scores[2 * span:2 * span + count] = (
        np.maximum(0, agreement) * np.minimum.reduce(lengths) / np.sqrt(pixels.shape[1])
    )
    return scores


def detect_scene_checked_blackout(arr: np.ndarray) -> int | None:
    """Return blackout midpoint only when scenes before and after the dark dip differ cleanly.

    Prevents dark strobe stage lighting from being mistaken for an inter-segment fade-to-black.
    """
    n_frames = len(arr)
    if n_frames < 5:
        return None
    means = np.mean(arr, axis=1)
    black_idxs = np.flatnonzero(means < 14.0)
    if black_idxs.size == 0:
        return None
    first_b = int(black_idxs[0])
    last_b = int(black_idxs[-1])
    mid_b = int(black_idxs[len(black_idxs) // 2])
    if first_b >= 2 and last_b + 2 < n_frames:
        pre = np.mean(arr[:first_b], axis=0)
        post = np.mean(arr[last_b + 1:], axis=0)
        pre_norm = float(np.linalg.norm(pre))
        post_norm = float(np.linalg.norm(post))
        if pre_norm > 1e-3 and post_norm > 1e-3:
            sim = float(np.dot(pre, post) / (pre_norm * post_norm))
            mean_diff = float(np.mean(np.abs(pre - post)))
            # If lighting and appearance before and after a very brief dark dip match, skip strobe flicker.
            if sim >= 0.96 and mean_diff < 12.0 and len(black_idxs) <= 4:
                return None
    return mid_b


def detect_dissolve_peak(arr: np.ndarray, span: int = 3) -> tuple[int, float] | None:
    """Detect smooth cross-fade/dissolve boundary when hard cuts are absent."""
    if len(arr) <= 4 * span:
        return None
    scores = dissolve_strength(arr, span)
    peak_i = int(np.argmax(scores))
    peak_val = float(scores[peak_i])
    if peak_val >= 11.5:
        return peak_i, peak_val
    return None
