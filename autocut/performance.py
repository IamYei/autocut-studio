"""Align reviewed performance references to another copy of the same audio."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .media import FrameIndex, MediaError, audio_filters, bounded_input, ffmpeg, publish_file, source_identity, write_json
from .progress import Progress, emit

RATE = 8000
HOP = 320
WINDOW = 640
ANCHOR = 150
BAND_EDGES = (5, 8, 12, 17, 24, 33, 45, 60, 80, 105, 137, 177, 230, 299)


def save_reference(source: Path, index: FrameIndex, segment: dict, directory: Path) -> Path:
    if not index.audio:
        raise MediaError("Performance references require an audio track.")
    directory = directory.resolve()
    first, stop = segment["start_frame"], segment["end_frame"]
    start_seconds = index.seconds(first)
    duration = index.seconds(stop) - start_seconds
    if duration < 3 * ANCHOR * HOP / RATE + WINDOW / RATE:
        raise MediaError("The reference performance must be at least 18.08 seconds long.")
    filters, mapping = audio_filters(index, first, stop, [index.audio[0]["index"]])
    # Preserve the picture clock when the first audio packet follows the cut.
    filters[0] = filters[0].replace("[a0]", f",aresample={RATE}:async=1:first_pts=0[a0]")
    spec = {"audio": "performance.flac", "duration_seconds": duration,
            **{key: segment[key] for key in ("artist", "title") if segment.get(key)}}
    spec["chapters"] = [
        {"kind": item["kind"], "start_seconds": index.seconds(item["start_frame"]) - start_seconds,
         "end_seconds": index.seconds(item["end_frame"]) - start_seconds,
         **({"title": item["title"]} if item.get("title") else {})}
        for item in segment.get("chapters", [])
    ]
    if any(left["end_seconds"] > right["start_seconds"] for left, right in zip(spec["chapters"], spec["chapters"][1:])):
        raise MediaError("Performance reference chapters cannot overlap.")
    directory.mkdir()
    try:
        with tempfile.TemporaryDirectory(prefix=".autocut-reference-", dir=directory) as temporary:
            audio = Path(temporary) / spec["audio"]
            ffmpeg(*bounded_input(source, index, first, stop), "-vn", "-filter_complex", filters[0],
                   *mapping, "-ac", "1", "-c:a", "flac", str(audio))
            if source_identity(source) != index.media:
                raise MediaError("Source changed while saving the reference.")
            if abs(len(read_audio(audio)) / RATE - duration) > .1:
                raise MediaError("Source audio does not cover the reviewed performance.")
            publish_file(audio, directory / spec["audio"])
            write_json(directory / "references.json", [spec])
    except BaseException:
        (directory / spec["audio"]).unlink(missing_ok=True)
        directory.rmdir()
        raise
    return directory / "references.json"


def read_audio(path: Path, *, stream: int | None = None, origin: float = 0) -> np.ndarray:
    mapping = "0:a:0" if stream is None else f"0:{stream}"
    timestamps = ["-copyts"] if stream is not None else []
    alignment = f"asetpts=PTS-({origin:.9f})/TB" if stream is not None else "asetpts=PTS-STARTPTS"
    pcm = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", *timestamps, "-i", str(path), "-map", mapping, "-vn",
        "-af", f"{alignment},aresample={RATE}:async=1:first_pts=0",
        "-ac", "1", "-c:a", "pcm_s16le", "-f", "s16le", "-",
    ])
    return np.frombuffer(pcm, dtype="<i2")


def features(samples: np.ndarray) -> np.ndarray:
    if len(samples) < WINDOW + HOP:
        return np.empty((0, len(BAND_EDGES) - 1), dtype=np.float32)
    rows = np.lib.stride_tricks.sliding_window_view(samples, WINDOW)[::HOP]
    window = np.hanning(WINDOW)
    bands = []
    for start in range(0, len(rows), 2048):
        spectrum = np.abs(np.fft.rfft(rows[start:start + 2048] * window))
        energy = np.add.reduceat(spectrum[:, :BAND_EDGES[-1]], BAND_EDGES[:-1], axis=1)
        bands.append(np.log1p(energy / 256).astype(np.float32))
    changes = np.diff(np.concatenate(bands), axis=0)
    norms = np.linalg.norm(changes, axis=1, keepdims=True)
    return changes / np.maximum(norms, 0.5)


def correlation(source: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """Compare each full placement of the pattern using normalized dot products."""
    count = len(pattern)
    if not count or count > len(source):
        return np.array([])
    size = 1 << (len(source) + count - 2).bit_length()
    first = np.fft.rfft(source, size, axis=0)
    second = np.fft.rfft(pattern[::-1], size, axis=0)
    dot = np.fft.irfft(np.sum(first * second, axis=1), size)[count - 1:len(source)]
    energy = np.r_[0, np.cumsum(np.sum(source * source, axis=1), dtype=np.float64)]
    denominator = np.sqrt(np.maximum(0, energy[count:] - energy[:-count]) * np.sum(pattern * pattern))
    return np.divide(dot, denominator, out=np.zeros_like(dot), where=denominator > 1e-5)


def align(source: np.ndarray, source_features: np.ndarray, reference: np.ndarray) -> tuple[int | None, dict]:
    reference_features = features(reference)
    if len(reference_features) < 3 * ANCHOR:
        return None, {"status": "reference_too_short"}
    last = len(reference_features) - ANCHOR
    anchors = [0, last // 2, last]
    placements = len(source_features) - len(reference_features) + 1
    # Permit one feature hop of rounding at either end of the source.
    if placements < -1:
        return None, {"status": "reference_longer_than_source"}
    padded = np.pad(source_features, ((1, 1), (0, 0)))
    scores = np.array([
        correlation(padded, reference_features[anchor:anchor + ANCHOR])[anchor:anchor + placements + 2]
        for anchor in anchors
    ])
    weakest = scores.min(axis=0)
    best = int(weakest.argmax())
    score = float(weakest[best])
    remaining = weakest.copy()
    radius = RATE // HOP
    remaining[max(0, best - radius):best + radius + 1] = -1
    runner_up = float(remaining.max())
    evidence = {"score": round(score, 4), "runner_up": round(runner_up, 4),
                "anchor_scores": [round(float(value), 4) for value in scores[:, best]]}
    if score < .30:
        return None, {**evidence, "status": "no_consistent_match"}
    # Fine-match three PCM snippets near the spectral alignment. Consistency
    # guards against mapping cuts through an edited or retimed performance.
    offset, fine = refine_alignment(source, reference, anchors, (best - 1) * HOP)
    evidence.update(fine)
    if offset is None:
        return None, {**evidence, "status": "unverified_alignment"}
    # A reference can land between coarse hops. In that case demand strong
    # sample-level agreement at all three anchors and a clear lead over alternatives.
    if score < .45 and (min(fine["waveform_scores"]) < .80 or score - runner_up < .12):
        return None, {**evidence, "status": "unverified_alignment"}

    # Repeated copies can land at different positions inside the spectral hop.
    # Check competitive peaks at sample resolution before selecting one copy.
    for _ in range(8):
        alternative = int(remaining.argmax())
        if remaining[alternative] < max(.20, score * .60):
            break
        duplicate, _ = refine_alignment(source, reference, anchors, (alternative - 1) * HOP)
        if duplicate is not None or score - remaining[alternative] < .07:
            return None, {**evidence, "status": "ambiguous_match"}
        remaining[max(0, alternative - radius):alternative + radius + 1] = -1
    return offset, {**evidence, "status": "matched"}


def refine_alignment(
    source: np.ndarray, reference: np.ndarray, anchors: list[int], expected: int,
) -> tuple[int | None, dict]:
    offsets, fine_scores = [], []
    for anchor in anchors:
        position = anchor * HOP + RATE
        low = max(0, position + expected - 2 * HOP)
        high = position + expected + RATE + 2 * HOP
        snippet = reference[position:position + RATE].astype(np.float32)[:, None] / 32768
        nearby = source[low:high].astype(np.float32)[:, None] / 32768
        refined = np.abs(correlation(nearby, snippet))
        if not refined.size:
            return None, {}
        shift = int(refined.argmax())
        offsets.append(low + shift - position)
        fine_scores.append(float(refined[shift]))
    spread = (max(offsets) - min(offsets)) / RATE
    scores = {"waveform_scores": [round(value, 4) for value in fine_scores], "alignment_spread_seconds": spread}
    offset = sorted(offsets)[1] if min(fine_scores) >= .38 and spread <= .012 else None
    return offset, scores


def merge_performance_references(index: FrameIndex, broadcast: dict, references: dict) -> dict:
    """Attach aligned references to broadcast stages without hiding other detections."""
    candidates = [dict(item) for item in broadcast["candidates"]]
    pending = references["candidates"]

    def span(item: dict) -> tuple[int, int] | None:
        start, end = item.get("suggested_start_frame"), item.get("suggested_end_frame")
        return (start, end) if type(start) is int and type(end) is int and 0 <= start < end <= len(index.pts) else None

    def intersection(left: tuple[int, int], right: tuple[int, int]) -> int:
        return max(0, min(left[1], right[1]) - max(left[0], right[0]))

    def within_stage(ref_range: tuple[int, int], item: dict) -> bool:
        bounds = span(item)
        card = item.get("title_card")
        if card and not index.seconds(ref_range[0]) <= sum(card) / 2 < index.seconds(ref_range[1]):
            return False
        if bounds is None:
            return bool(card)
        common = intersection(ref_range, bounds)
        return common / (ref_range[1] - ref_range[0] + bounds[1] - bounds[0] - common) >= .7

    def conflict(ref_range: tuple[int, int], item: dict) -> bool:
        bounds = span(item)
        if bounds is not None:
            return bool(intersection(ref_range, bounds))
        # An incomplete candidate can still provide a useful anchor.
        card = item.get("title_card")
        anchor = sum(card) / 2 if card else item.get("anchor_seconds", item.get("winner_overlay_seconds"))
        if anchor is not None:
            return index.seconds(ref_range[0]) <= anchor < index.seconds(ref_range[1])
        for field in ("suggested_start_frame", "suggested_end_frame"):
            frame = item.get(field)
            if type(frame) is int and ref_range[0] < frame < ref_range[1]:
                return True
        return False

    results = {item["id"]: dict(item) for item in references["reference_matches"]}
    for reference in pending:
        identifier = reference["id"]
        report = results[identifier]
        bounds = span(reference)
        if bounds is None:
            raise MediaError(f"Invalid aligned range for {identifier}.")
        competing = [item["id"] for item in pending if item is not reference and conflict(bounds, item)]
        if competing:
            report.update(integration="conflict", conflicting_clip_ids=competing)
            continue

        stages = [item for item in candidates if item["kind"] == "stage" and within_stage(bounds, item)]
        if len(stages) > 1:
            report.update(integration="conflict", conflicting_clip_ids=[item["id"] for item in stages])
            continue
        stage = stages[0] if stages else None
        overlaps = [item for item in candidates if item is not stage and conflict(bounds, item)]
        if stage is None:
            if overlaps:
                report.update(integration="conflict", conflicting_clip_ids=[item["id"] for item in overlaps])
                continue
            candidates.append({**reference, "performance_reference_id": identifier})
            report.update(integration="added_stage", stage_id=identifier)
            continue

        existing = span(stage)
        linked = [item for item in candidates if item.get("related_stage_id") == stage["id"]]
        detached = [item for item in linked if existing and bounds[0] != existing[0]
                    and item.get("suggested_end_frame") == existing[0] and item not in overlaps]
        overlaps.extend(detached)
        # Preserve linked or occupied boundaries, and keep the broadcast range when a
        # reference appears to be a substantially shorter excerpt of that performance.
        large_shift = existing and any(abs(index.seconds(a) - index.seconds(b)) > 15
                                       for a, b in zip(bounds, existing))
        if overlaps and existing is None:
            report.update(integration="conflict", conflicting_clip_ids=[item["id"] for item in overlaps])
            continue
        kept = existing if overlaps or large_shift else bounds
        stage.update({key: reference[key] for key in ("artist", "title") if reference.get(key)})
        if reference.get("title"):
            stage.pop("filename_label", None)
            for item in linked:
                if item["kind"] == "vcr":
                    item.update(title=stage["title"], filename_label=f"{stage['title']} (Comeback VCR)")
                    if stage.get("artist"):
                        item["artist"] = stage["artist"]
        stage.update(performance_reference_id=identifier, suggested_start_frame=kept[0], suggested_end_frame=kept[1])
        chapters = reference.get("chapters", [])
        accepted = [{**chapter, "parent_id": stage["id"]} for chapter in chapters
                    if kept[0] <= chapter["start_frame"] < chapter["end_frame"] <= kept[1]]
        if accepted:
            stage["chapters"] = accepted
        report.update(integration="enriched_stage" if kept == existing else "updated_stage", stage_id=stage["id"])
        if overlaps:
            report["conflicting_clip_ids"] = [item["id"] for item in overlaps]
        if large_shift:
            report["range_status"] = "reference_and_broadcast_bounds_differ"
        if len(accepted) != len(chapters):
            accepted_ids = {chapter["id"] for chapter in accepted}
            report["omitted_chapter_ids"] = [chapter["id"] for chapter in chapters if chapter["id"] not in accepted_ids]

    kinds = set(broadcast.get("supported_kinds", ())) | set(references["supported_kinds"])
    return {**broadcast, "candidates": candidates, "reference_matches": list(results.values()),
            "supported_kinds": sorted(kinds | {item["kind"] for item in candidates})}


def analyze_performances(
    source: Path, index: FrameIndex, references: Path, progress: Progress | None,
) -> dict:
    if not index.audio:
        raise MediaError("Performance reference matching requires an audio track.")
    specs = json.loads(references.read_text(encoding="utf-8-sig"))
    if not isinstance(specs, list) or not specs:
        raise MediaError("Performance references must be a nonempty JSON array.")
    emit(progress, "audio_reference", "started", total_references=len(specs))
    origin = float(index.pts[0] * index.time_base)
    samples = read_audio(source, stream=index.audio[0]["index"], origin=origin)
    if source_identity(source) != index.media:
        raise MediaError("Source changed during audio analysis.")
    source_features = features(samples)
    candidates, evidence = [], []
    kinds = {"stage"}
    for number, spec in enumerate(specs, 1):
        if not isinstance(spec, dict) or not isinstance(spec.get("audio"), str) or not spec["audio"].strip():
            raise MediaError("Each performance reference needs a local audio path.")
        if any(field in spec and not isinstance(spec[field], str) for field in ("artist", "title")):
            raise MediaError("Reference artist and title must be text.")
        path = references.parent / spec["audio"]
        query = read_audio(path)
        audio_duration = len(query) / RATE
        duration = spec.get("duration_seconds", audio_duration)
        if (type(duration) not in (int, float) or not math.isfinite(duration)
                or abs(duration - audio_duration) > .1):
            raise MediaError("Reference picture duration must be within 0.1 seconds of its audio duration.")
        identifier = f"reference-{number:02d}"
        chapters = spec.get("chapters", [])
        if not isinstance(chapters, list):
            raise MediaError("Reference chapters must be a JSON array.")
        last = 0.0
        for chapter in chapters:
            if not isinstance(chapter, dict):
                raise MediaError("Each reference chapter must be an object.")
            start, end = chapter.get("start_seconds"), chapter.get("end_seconds")
            kind = chapter.get("kind", "song")
            if (type(start) not in (float, int) or type(end) not in (float, int)
                    or not math.isfinite(start) or not math.isfinite(end)
                    or not last <= start < end <= duration
                    or not isinstance(kind, str) or not kind.strip()
                    or not isinstance(chapter.get("title", ""), str)):
                raise MediaError("Reference chapters need ordered, non-overlapping ranges inside the reference.")
            last = end
            kinds.add(kind)
        sample, stats = align(samples, source_features, query)
        if sample is not None:
            offset = sample / RATE
            first = index.frame_at(offset)
            stop = index.frame_at(offset + duration)
            # Only allow sub-frame rounding at the source endpoints.
            frame_seconds = index.seconds(1)
            if offset < -frame_seconds / 2 or offset + duration > index.duration + frame_seconds / 2 or first >= stop:
                stats["status"] = "outside_source"
            else:
                stats["offset_seconds"] = offset
                mapped = []
                for n, chapter in enumerate(chapters, 1):
                    start = index.frame_at(offset + chapter["start_seconds"])
                    end = index.frame_at(offset + chapter["end_seconds"])
                    if not first <= start < end <= stop:
                        raise MediaError(f"Chapter {n} of {identifier} has no usable source frame range.")
                    mapped.append({
                        "id": f"{identifier}-chapter-{n:02d}", "kind": chapter.get("kind", "song"),
                        "artist": spec.get("artist"), "title": chapter.get("title"),
                        "parent_id": identifier, **index.span(start, end),
                    })
                candidates.append({
                    "id": identifier, "kind": "stage", "artist": spec.get("artist"), "title": spec.get("title"),
                    "suggested_start_frame": first, "suggested_end_frame": stop, "chapters": mapped,
                    "anchor_seconds": index.seconds(first),
                })
        result = {"id": identifier, "audio": str(path.resolve()), **stats}
        evidence.append(result)
        emit(progress, "audio_reference", "running", reference=result, processed_references=number,
             total_references=len(specs))
    emit(progress, "audio_reference", "finished", candidates=len(candidates))
    return {
        "schema": "autocut.reference-detections.v1", "source": index.media, "duration": index.duration,
        "frame_count": len(index.pts), "candidates": candidates, "reference_matches": evidence,
        "supported_kinds": sorted(kinds),
    }
