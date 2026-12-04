"""Compare automatic detections against a reviewed timeline on the same source."""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

from .media import FrameIndex, MediaError


def evaluate(index: FrameIndex, reviewed: dict, detections: dict, tolerance: float = 0.5) -> dict:
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative.")
    expected = (index.media["size"], len(index.pts), index.pts[0], index.time_base)
    reference = (
        reviewed["source_size"], reviewed["frame_count"], reviewed["first_pts"],
        Fraction(reviewed["video_time_base"]),
    )
    if expected != reference or detections["frame_count"] != len(index.pts):
        raise MediaError("The reference and detections must use the same source frame index.")
    if not reviewed.get("source_fingerprint") or reviewed["source_fingerprint"] != detections.get("source_fingerprint"):
        raise MediaError("The reference and detections have different source fingerprints.")

    kinds = {"stage", "encore"}
    segments = [s for s in reviewed["segments"] if s["kind"] in kinds]
    candidates = [candidate for candidate in detections["candidates"] if candidate["kind"] in kinds]
    unmatched = {candidate["id"]: candidate for candidate in candidates}
    if len(unmatched) != len(candidates):
        raise MediaError("Detection IDs must be unique.")
    outcomes = []
    for segment in segments:
        start, end = segment["start_frame"], segment["end_frame"]
        center = (index.seconds(start) + index.seconds(end)) / 2
        matching = []
        for candidate in unmatched.values():
            if candidate["kind"] != segment["kind"]:
                continue
            card = candidate.get("title_card")
            anchor = sum(card) / 2 if card else candidate.get("anchor_seconds", candidate.get("winner_overlay_seconds"))
            if anchor is not None and index.seconds(start) <= anchor < index.seconds(end):
                matching.append((abs(anchor - center), candidate["id"]))
        candidate = unmatched.pop(min(matching)[1]) if matching else None
        outcome = {"reference_id": segment["id"], "detection_id": candidate["id"] if candidate else None}
        for edge in ("start", "end"):
            frame = candidate.get(f"suggested_{edge}_frame") if candidate else None
            error = index.seconds(frame) - index.seconds(segment[f"{edge}_frame"]) if frame is not None else None
            outcome[f"{edge}_error_seconds"] = round(error, 6) if error is not None else None
            outcome[f"{edge}_within_tolerance"] = error is not None and abs(error) <= tolerance
        outcomes.append(outcome)
    identity_matched = sum(item["detection_id"] is not None for item in outcomes)
    boundary_matched = sum(
        item["start_within_tolerance"] and item["end_within_tolerance"] for item in outcomes
    )
    return {
        "reference_count": len(segments), "detected_count": len(candidates),
        "matched_count": identity_matched,
        "identity_matched_count": identity_matched,
        "tolerance_seconds": tolerance,
        "starts_within_tolerance": sum(item["start_within_tolerance"] for item in outcomes),
        "ends_within_tolerance": sum(item["end_within_tolerance"] for item in outcomes),
        "both_within_tolerance": boundary_matched,
        "boundary_matched_count": boundary_matched,
        "unmatched_detection_ids": sorted(unmatched), "segments": outcomes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("detections", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.5)
    args = parser.parse_args()
    index = FrameIndex(**json.loads(args.index.read_text(encoding="utf-8-sig"))["index"])
    reviewed = json.loads(args.reviewed.read_text(encoding="utf-8-sig"))
    detections = json.loads(args.detections.read_text(encoding="utf-8-sig"))
    print(json.dumps(evaluate(index, reviewed, detections, args.tolerance), indent=2))


if __name__ == "__main__":
    main()
