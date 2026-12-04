"""Verify speech-led MC candidates against the recurring Inkigayo studio set."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .media import FrameIndex

PROFILE = Path(__file__).resolve().parents[1] / "programs" / "inkigayo-studio.npz"
MIN_MATCHES = 12


class StudioMatcher:
    def __init__(self, frames: Path, profile: Path = PROFILE) -> None:
        self.frames = frames
        self.detector = cv2.ORB_create(nfeatures=650, edgeThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        with np.load(profile) as data:
            self.references = [
                (data[f"points_{number}"], data[f"descriptors_{number}"])
                for number in range(int(data["count"]))
            ]
        self.score = lru_cache(maxsize=2048)(self._score)

    def _score(self, second: int) -> int:
        points, descriptors = features(self.detector, self.frames / f"{second:06d}.jpg")
        if descriptors is None or len(descriptors) < MIN_MATCHES:
            return 0
        best = 0
        for reference_points, reference_descriptors in self.references:
            matches = {}
            for first, runner_up in self.matcher.knnMatch(reference_descriptors, descriptors, k=2):
                if first.distance < .72 * runner_up.distance:
                    prior = matches.get(first.trainIdx)
                    if prior is None or first.distance < prior.distance:
                        matches[first.trainIdx] = first
            if len(matches) >= MIN_MATCHES:
                _, inliers = cv2.estimateAffinePartial2D(
                    reference_points[[match.queryIdx for match in matches.values()]],
                    points[list(matches)], ransacReprojThreshold=3,
                )
                if inliers is not None:
                    best = max(best, int(inliers.sum()))
        return best

    def chart_visible(self, second: int) -> bool:
        path = self.frames / f"{second:06d}.jpg"
        image = cv2.imread(str(path)) if path.is_file() else None
        if image is None:
            return False
        blue, green, red = image[4:38, 365:495].astype(np.int16).transpose(2, 0, 1)
        cyan_header = np.mean((blue - red > 95) & (green - red > 65))
        white_panel = np.mean(image[314:340, 140:478].min(axis=2) > 200)
        red_labels = image[96:310, 100:120].astype(np.int16)
        pink_column = np.mean(red_labels[:, :, 2] - red_labels[:, :, 1] > 65)
        return bool(cyan_header > .65 and white_panel > .55 and pink_column > .45)


def features(detector, path: Path):
    if not path.is_file():
        return [], None
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return [], None
    keypoints, descriptors = detector.detectAndCompute(image[15:240, 8:615], None)
    return np.float32([point.pt for point in keypoints]), descriptors


def studio_speech_ranges(
    index: FrameIndex, sound: np.ndarray, occupied: list[tuple[int, int]], matcher: StudioMatcher,
) -> list[tuple[int, int, int, int]]:
    """Return bounded studio spans as (first match, last match, gap start, gap end)."""
    times, _, speech, _, _ = sound.T
    speech_times = times[speech >= .55]
    spans = []
    gaps = zip([0, *(end for _, end in occupied)], [*(start for start, _ in occupied), len(index.pts)])
    for low, high in gaps:
        start, stop = index.seconds(low), index.seconds(high)
        if stop - start < 4:
            continue
        hits = []
        for second in range(int(np.ceil(start)), int(np.ceil(stop))):
            nearest = np.searchsorted(speech_times, second - 5)
            if nearest < len(speech_times) and speech_times[nearest] <= second + 5:
                if matcher.score(second) >= MIN_MATCHES and not matcher.chart_visible(second):
                    hits.append(second)
        groups = []
        for second in hits:
            previous = groups[-1][-1] if groups else second - 21
            if second - previous <= 20 and not any(
                matcher.chart_visible(t) for t in range(previous + 1, second)
            ):
                groups[-1].append(second)
            else:
                groups.append([second])
        for group in groups:
            first, last = group[0], group[-1]
            speaking = speech[(times >= first - 1) & (times <= last + 1)]
            if last - first < 3 or len(group) < 4:
                continue
            clear_speech = np.count_nonzero(speaking >= .55) >= 2
            # Short announcements can straddle the classifier's audio windows.
            short_announcement = (
                4 <= last - first <= 6 and len(group) == last - first + 1
                and np.count_nonzero(speaking >= .50) >= 2 and np.any(speaking >= .65)
                and all(matcher.score(second) >= 2 * MIN_MATCHES for second in group)
            )
            if clear_speech or short_announcement:
                spans.append((first, last, low, high))
    return spans


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a studio reference profile from a 640x360 video proxy.")
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("reference_seconds", type=int, nargs="+")
    args = parser.parse_args()
    detector = cv2.ORB_create(nfeatures=650, edgeThreshold=12)
    data = {"count": len(args.reference_seconds)}
    for number, second in enumerate(args.reference_seconds):
        points, descriptors = features(detector, args.frames / f"{second:06d}.jpg")
        if descriptors is None or len(descriptors) < MIN_MATCHES:
            parser.error(f"Reference at second {second} has too few features.")
        data[f"points_{number}"] = points
        data[f"descriptors_{number}"] = descriptors
    np.savez_compressed(args.output, **data)


if __name__ == "__main__":
    main()
