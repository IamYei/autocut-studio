"""Match recurring Music Bank studio backgrounds in the one-frame-per-second proxy."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from math import ceil
from pathlib import Path

import cv2
import numpy as np


PROFILE = Path(__file__).resolve().parents[1] / "programs" / "music-bank-uhd-studio.npz"
MIN_INLIERS = 14
STUDIO_REGIONS = {
    "right": (.68, .18, .95, .69),
    "left": (0, 50 / 360, 198 / 640, 290 / 360),
}


def studio_features(detector, path: Path, region: str = "right"):
    if not path.is_file():
        return None
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return studio_image_features(detector, image, region)


def studio_image_features(detector, image: np.ndarray, region: str):
    height, width = image.shape
    left, top, right, bottom = STUDIO_REGIONS[region]
    crop = image[int(height * top):int(height * bottom),
                 int(width * left):int(width * right)]
    points, descriptors = detector.detectAndCompute(crop, None)
    if descriptors is None or len(descriptors) < MIN_INLIERS:
        return None
    return np.float32([point.pt for point in points]), descriptors


def studio_detector():
    return cv2.ORB_create(nfeatures=700, scaleFactor=1.2, nlevels=6,
                          edgeThreshold=12, patchSize=23)


class MusicBankStudioMatcher:
    def __init__(self, profile: Path = PROFILE) -> None:
        with np.load(profile) as archive:
            if int(archive["version"]) != 3:
                raise ValueError("Unsupported Music Bank studio profile version.")
            self.references = {
                region: [
                    (archive[f"{region}_points_{second}"], archive[f"{region}_descriptors_{second}"])
                    for second in archive[f"{region}_seconds"]
                ]
                for region in STUDIO_REGIONS
            }
        self.detector = studio_detector()
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.frame_score = lru_cache(maxsize=2048)(self._frame_score)

    def _frame_score(self, frame_path: Path) -> int:
        return self._feature_score(studio_features(self.detector, frame_path), "right")

    def image_score(self, image: np.ndarray) -> int:
        return max(self._feature_score(studio_image_features(self.detector, image, region), region)
                   for region in STUDIO_REGIONS)

    def _feature_score(self, features, region: str) -> int:
        if features is None:
            return 0
        points, descriptors = features
        best = 0
        for reference_points, reference_descriptors in self.references[region]:
            matches = {}
            for pair in self.matcher.knnMatch(reference_descriptors, descriptors, k=2):
                if len(pair) != 2 or pair[0].distance >= 0.75 * pair[1].distance:
                    continue
                match = pair[0]
                closest = matches.get(match.trainIdx)
                if closest is None or match.distance < closest.distance:
                    matches[match.trainIdx] = match
            if len(matches) < MIN_INLIERS:
                continue
            before = reference_points[[match.queryIdx for match in matches.values()]]
            after = points[list(matches)]
            _, inliers = cv2.estimateAffinePartial2D(before, after, ransacReprojThreshold=3)
            if inliers is not None:
                best = max(best, int(inliers.sum()))
        return best

    def arrival_score(self, frames: Path, seconds: float) -> float:
        center = ceil(seconds)
        scores = [self.frame_score(frames / f"{time:06}.jpg") for time in range(center - 4, center + 4)]
        before = sorted(scores[:4])
        after = sorted(scores[4:])
        if after[1] < MIN_INLIERS or max(scores[4:6]) < MIN_INLIERS:
            return 0.0
        return round(min(1.0, max(0, after[1] - before[-2]) / 20), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Music Bank studio references from a 1 fps proxy.")
    parser.add_argument("frames", type=Path)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    info = json.loads(args.configuration.read_text(encoding="utf-8-sig"))
    seconds = info["anchors_seconds"]
    arrays = {"version": np.array(3)}
    detector = studio_detector()
    for region in STUDIO_REGIONS:
        anchors = []
        for second in seconds:
            path = args.frames / f"{second:06}.jpg"
            features = studio_features(detector, path, region)
            if features is not None:
                arrays[f"{region}_points_{second}"], arrays[f"{region}_descriptors_{second}"] = features
                anchors.append(second)
        if not anchors or (region == "right" and anchors != seconds):
            parser.error(f"Missing usable studio references for the {region} region.")
        arrays[f"{region}_seconds"] = np.asarray(anchors, dtype=np.int64)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    main()
