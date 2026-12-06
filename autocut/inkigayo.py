"""Audio-led detection for the SBS Inkigayo broadcast layout."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .audio import classify_sound, resolve_audio_backend
from .inkigayo_studio import MIN_MATCHES, StudioMatcher, studio_speech_ranges
from .media import FrameIndex, MediaError, write_json
from .music_bank import normalize_text, prepare_proxy, ranked_changes, sustained_spans
from .ocr import OCR
from .progress import Progress, emit
from .vision import CARD_THRESHOLD, StageCardModel


def song_graphic(image: Image.Image) -> bool:
    red, green, blue = np.asarray(image.crop((240, 280, 400, 328)), dtype=np.int16).transpose(2, 0, 1)
    purple = (red < 67) & (green < 44) & (blue > 29) & (blue < 123) & (blue - green > 19)
    rows = purple.mean(axis=1)
    rim = (red > 115) & (blue > 135) & (blue - green > 34)
    return bool(rows[3:8].max() > .85 and rows[40:44].max() > .85
                and (rows > .72).sum() >= 18 and rim[43:46].mean(axis=1).max() > .58)


def results_board(image: Image.Image) -> bool:
    pixels = np.asarray(image.crop((179, 167, 592, 287)))
    white = (pixels > [205, 190, 197]).all(axis=2)
    return all(white[:, left:right].mean() > .62 for left, right in ((0, 126), (142, 270), (287, 413)))


def winner_graphic(image: Image.Image) -> bool:
    red, green, blue = np.asarray(image.crop((250, 256, 494, 301)), dtype=np.int16).transpose(2, 0, 1)
    return bool(((red > 165) & (green > 125) & (blue < 150) & (red - blue > 65)).mean() > .48)


STAGE_CARD_BOX = (132, 284, 508, 305)


def stage_card_split(image: Image.Image) -> int | None:
    left, top, right, bottom = STAGE_CARD_BOX
    margin = (right - left) // 5
    # Ignore the bright rim and look for the gap between white and pink text.
    pixels = np.asarray(image.crop((left + margin, top + 4, right - margin, bottom - 2)), dtype=np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    white = (green > 145) & (blue - green < 52) & (red - green < 42)
    pink = (red > 105) & (blue > 112) & (green > 44) & (blue - green > 28) & (red - green > 30)
    song = np.flatnonzero(white.sum(axis=0) >= 2)
    if len(song) < 8:
        return None
    artist = np.flatnonzero(pink.sum(axis=0) >= 2)
    artist = artist[artist > song[-1]]
    if len(artist) < 8 or not 5 <= artist[0] - song[-1] <= 24:
        return None
    return left + margin + int((song[-1] + artist[0]) // 2)


def _split_inkigayo_card_lines(lines: list[dict]) -> tuple[str, str]:
    """Split a fallback unsplit Inkigayo stage card into (title, artist) by horizontal/vertical box layout."""
    valid = [
        line for line in lines
        if (line.get("text") or "").strip() and float(line.get("confidence", 1.0)) >= 0.25
    ]
    if not valid:
        return "", ""
    if len(valid) >= 2:
        xs = [float(line.get("x", 0.0)) for line in valid]
        ys = [float(line.get("y", 0.5)) for line in valid]
        if max(xs) - min(xs) >= 0.18:
            by_x = sorted(valid, key=lambda line: float(line.get("x", 0.0)))
            gaps = [float(by_x[i + 1].get("x", 0.0)) - float(by_x[i].get("x", 0.0)) for i in range(len(by_x) - 1)]
            split_idx = int(np.argmax(gaps)) + 1
            title = " ".join(line["text"].strip() for line in by_x[:split_idx]).strip()
            artist = " ".join(line["text"].strip() for line in by_x[split_idx:]).strip()
            if title and artist:
                return title, artist
        elif max(ys) - min(ys) >= 0.22:
            by_y = sorted(valid, key=lambda line: float(line.get("y", 0.5)), reverse=True)
            title = by_y[0]["text"].strip()
            artist = " ".join(line["text"].strip() for line in by_y[1:]).strip()
            if title and artist:
                return title, artist

    joined = " ".join(line["text"].strip() for line in valid).strip()
    for sep in (" - ", " — ", " – ", " | ", " / "):
        if sep in joined:
            left_part, right_part = [p.strip() for p in joined.split(sep, 1)]
            if left_part and right_part:
                return left_part, right_part
    return joined, ""


def read_graphics(work: Path, frames: Path, jobs: list[tuple[int, tuple[int, int, int, int]]],
                  ocr: OCR, *, crop_folder: str = "inkigayo-ocr", scale: float = 4,
                  single_line: bool = False) -> tuple[dict, int, int, str | None]:
    if not jobs:
        return {}, 0, 0, None
    folder = work / crop_folder
    folder.mkdir(exist_ok=True)
    cache_path = folder / "reads.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8-sig")) if cache_path.is_file() else {}
    try:
        engine_hash = ocr.cache_key()
    except OSError as exc:
        return {}, 0, 0, str(exc)
    images = []
    keys, reads = {}, {}
    for number, (second, box) in enumerate(jobs):
        path = folder / f"{number:03d}.png"
        with Image.open(frames / f"{second:06d}.jpg") as image:
            crop = image.crop(box)
            crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS).save(path)
        key = hashlib.sha256(engine_hash + path.read_bytes()).hexdigest()
        keys[number] = key
        if key in cache:
            reads[number] = cache[key]
        else:
            job = {"id": number, "path": str(path)}
            if single_line:
                job["single_line"] = True
            images.append(job)
    cached_reads = len(reads)
    try:
        new_reads = ocr.read(
            images, allow_partial=True, timeout=90,
            prefer_cpu=(os.environ.get("AUTOCUT_OCR_CPU") == "1"),
        )
    except (MediaError, OSError, subprocess.CalledProcessError) as exc:
        return reads, len(images), cached_reads, str(exc)
    if new_reads:
        cache.update({keys[number]: lines for number, lines in new_reads.items()})
        write_json(cache_path, cache)
        reads.update(new_reads)
    return reads, len(images), cached_reads, None


def content_boundary(source: Path, index: FrameIndex, low: float, high: float, target: float) -> dict | None:
    if high - low < .15:
        return None
    edges = ranked_changes(source, index, low, high, count=10)
    if not edges:
        return None
    chosen = max(edges, key=lambda edge: min(edge["score"], 95) + 3 * edge["dissolve_score"]
                 - 5 * abs(edge["seconds"] - target))
    return chosen if chosen["score"] >= 26 or chosen["dissolve_score"] >= 11 else None


def stage_end_target(
    sound: np.ndarray, smoothed: np.ndarray, start: float, limit: float, *, portable: bool = False,
) -> float | None:
    times, _, speech, singing, crowd = sound.T
    recovery_vocals = .22 if portable else .33
    recovery_window = 48 if portable else 38
    for position in np.flatnonzero((times >= start + 45) & (times <= limit) & (smoothed < .43)):
        before = smoothed[max(0, position - 20):position]
        after = smoothed[position:position + 5]
        if not len(before) or not len(after) or before.mean() <= .44 or after.mean() >= .39:
            continue
        # A breakdown or a break in the choreography can look like the song ended.
        following = (times >= times[position] + 8) & (times < min(limit, times[position] + recovery_window))
        recovered = (smoothed[following] > .45) & (singing[following] > recovery_vocals) & (speech[following] < .65)
        host_takes_over = speech[position:position + 5].mean() > .58
        if not host_takes_over and sustained_spans(recovered, 0, 4):
            continue
        nearby = (times >= times[position]) & (times <= min(limit, times[position] + 10))
        applause = times[nearby & (crowd >= .38) & (singing < .23)]
        if len(applause) >= 2:
            return min(limit, float(applause[-1]) + .8)
        return min(limit, float(times[position]) + 2)
    return None


def ending_graphic_departures(frames: Path, first: int, stop: int) -> list[int]:
    """Find when a fixed lower-third graphic disappears across a moving picture."""
    matches, changes = [], []
    previous = None
    for second in range(first, stop + 1):
        path = frames / f"{second:06d}.jpg"
        if not path.is_file():
            break
        with Image.open(path) as image:
            gray = np.asarray(image.convert("L"), dtype=np.float32)
        upper = gray[28:242:5, 34:602:5]
        lower = gray[270:347, 18:492]
        high_pass = lower - cv2.GaussianBlur(lower, (5, 5), 1)
        tiles = np.lib.stride_tricks.sliding_window_view(high_pass, (24, 42))[::14, ::24]
        tiles = tiles.reshape(-1, 24 * 42).copy()
        tiles -= tiles.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(tiles, axis=1, keepdims=True)
        details = tiles / np.maximum(norms, 1)
        textured = norms[:, 0] > 4 * math.sqrt(24 * 42)
        if previous is not None:
            prior_upper, prior_details, prior_textured = previous
            matches.append(((details * prior_details).sum(axis=1) > .78) & textured & prior_textured)
            changes.append(float(np.abs(upper - prior_upper).mean()))
        previous = upper, details, textured

    departures = set()
    for pos in range(2, len(matches) - 1):
        fixed = matches[pos - 2] & matches[pos - 1] & matches[pos]
        if fixed.sum() < 6 or max(changes[pos - 2:pos + 1]) < 16:
            continue
        # The same tiles must disappear as the main picture changes.
        if (fixed & matches[pos + 1]).sum() < 3 and changes[pos + 1] >= 25:
            departures.add(first + pos + 2)
    return sorted(departures)


def refine_stage_ending(
    source: Path, index: FrameIndex, sound: np.ndarray, frames: Path, edge: dict, limit: float,
) -> tuple[dict, int] | None:
    start = edge["seconds"]
    if limit - start < 2:
        return None
    stop = min(limit, start + 20)
    times, _, speech, _, _ = sound.T
    # A new sustained presenter block caps the search. A single shout may be part of the ending.
    for position in np.flatnonzero((times >= start + 1) & (times < stop) & (speech >= .42)):
        if speech[position] >= .72 or (position + 1 < len(speech) and speech[position + 1] >= .42):
            stop = min(stop, float(times[position]))
            break
    for departure in reversed(ending_graphic_departures(frames, max(0, math.floor(start - 5)), math.ceil(stop))):
        if departure < start + 2 or departure - 1 > stop:
            continue
        candidate = content_boundary(source, index, departure - 1.2, min(departure + .15, stop + .025), departure - .5)
        if candidate and start + 2 <= candidate["seconds"] <= limit + .02 and candidate["score"] >= 55:
            return candidate, departure
    return None


def comeback_cue(lines: list[dict]) -> bool:
    return any(line.get("confidence", 1) >= .8 and
               SequenceMatcher(None, normalize_text(line["text"]), "comeback").ratio() >= .875
               for line in lines)


def detect_comeback_intros(
    source: Path, index: FrameIndex, work: Path, frames: Path, stages: list[dict],
    ocr: OCR, matcher: StudioMatcher, progress: Progress | None,
) -> tuple[dict[int, dict], list[dict]]:
    jobs, stage_samples = [], []
    for stage in stages:
        card = stage["title_card"][0]
        samples = []
        for second in range(max(0, card - 4), card - 1):
            if (frames / f"{second:06d}.jpg").is_file():
                samples.append((len(jobs), second))
                jobs.append((second, (18, 183, 600, 345)))
        stage_samples.append(samples)
    emit(progress, "intro_ocr", "started", crops=len(jobs))
    reads, submitted, cached, error = read_graphics(work, frames, jobs, ocr, crop_folder="inkigayo-intro-ocr", scale=1.5)
    flagged_samples = [[second for job, second in samples if comeback_cue(reads.get(job, []))] for samples in stage_samples]
    warnings = [{"phase": "intro_ocr", "detail": error}] if error else []
    extra_jobs = []
    if ocr.backend == "portable" and not error:
        retry = [(number, samples[-1][1]) for number, samples in enumerate(stage_samples)
                 if samples and not flagged_samples[number]]
        extra_jobs = [(second, (104, 261, 534, 324)) for _, second in retry]
        # Large stylized lower thirds sometimes decode directly without a usable text box.
        extra, extra_submitted, extra_cached, extra_error = read_graphics(
            work, frames, extra_jobs, ocr, crop_folder="inkigayo-intro-line-ocr", scale=1, single_line=True,
        )
        submitted += extra_submitted
        cached += extra_cached
        if extra_error:
            warnings.append({"phase": "intro_ocr", "detail": extra_error})
        for job, (number, second) in enumerate(retry):
            if comeback_cue(extra.get(job, [])):
                flagged_samples[number].append(second)
    intros = {}
    for number, (stage, flagged) in enumerate(zip(stages, flagged_samples)):
        if not flagged:
            continue
        card = stage["title_card"][0]
        last = flagged[-1]
        # The preview can use a prior keyframe. Check the original around the final graphic.
        end = content_boundary(source, index, last - .4, card - .3, last + .25)
        if not end or end["score"] < 55:
            continue
        earliest = max(0, card - 16)
        if number:
            earliest = max(earliest, stages[number - 1]["title_card"][1] + 42)
        studio = [second for second in range(earliest, flagged[0] - 1)
                  if matcher.score(second) >= MIN_MATCHES and matcher.score(second - 1) >= MIN_MATCHES]
        if studio:
            low, high, target = max(earliest, studio[-1] - .6), min(end["seconds"] - 2, studio[-1] + 4.5), studio[-1] + 1
            start = content_boundary(source, index, low, high, target)
        else:
            # Without a studio shot to anchor the start, stay close to the intro graphic.
            low, high = max(earliest, flagged[0] - 8.5), min(flagged[0] - .5, end["seconds"] - 2)
            edges = ranked_changes(source, index, low, high, count=5, include_dissolves=False) if high - low >= .15 else []
            start = edges[0] if edges and edges[0]["score"] >= 85 else None
        if not start or start["score"] < 55 or not 2 <= end["seconds"] - start["seconds"] <= 16:
            continue
        intros[number] = {
            "id": f"vcr-{number + 1:02d}", "kind": "vcr", "title": stage["title"],
            "artist": stage.get("artist"), "related_stage_id": stage["id"],
            "filename_label": f"{stage['title'] or stage['id']} (Comeback VCR)",
            "suggested_start_frame": start["frame"], "suggested_end_frame": end["frame"],
            "anchor_seconds": float(last), "comeback_graphic_seconds": flagged,
        }
        stage["suggested_start_frame"] = end["frame"]
        stage["start_evidence"] = "comeback_intro_departure"
    emit(progress, "intro_ocr", "finished", crops=len(jobs) + len(extra_jobs), submitted=submitted, cache_hits=cached,
         intros=list(intros.values()))
    return intros, warnings


def watermark_signature(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32)[23:51, 504:611]
    detail = gray - cv2.GaussianBlur(gray, (5, 5), 1)
    return detail / max(1, np.linalg.norm(detail))


def detect_ad_breaks(
    source: Path, index: FrameIndex, frames: Path, stages: list[dict], mc: list[dict],
) -> list[dict]:
    breaks = []
    for stage, following in zip(stages, stages[1:]):
        end, next_start = stage["suggested_end_frame"], following["suggested_start_frame"]
        if end is None or next_start is None:
            continue
        seed, limit = index.seconds(end), index.seconds(next_start)
        if limit - seed < 30:
            continue
        first = math.floor(seed)
        times = list(range(first - 5, min(math.ceil(limit), first + 14)))
        paths = [frames / f"{second:06d}.jpg" for second in times]
        if not all(path.is_file() for path in paths):
            continue
        signatures = np.stack([watermark_signature(path) for path in paths])
        reference = np.median(signatures[:5], axis=0)
        reference /= max(1e-6, np.linalg.norm(reference))
        scores = np.einsum("ijk,jk->i", signatures, reference)
        if np.count_nonzero(scores[:5] >= .7) < 4:
            continue
        absent = sustained_spans(scores < .36, times[0], 6)
        if not absent or not seed < absent[0][0] <= seed + 10:
            continue
        loss = absent[0][0]
        resume = next((item["suggested_start_frame"] for item in mc
                       if item["suggested_start_frame"] is not None
                       and loss + 12 < index.seconds(item["suggested_start_frame"]) < min(limit, loss + 125)), None)
        if resume is None:
            continue
        presentation = math.ceil(index.seconds(resume))
        checks = range(loss + 6, min(math.ceil(limit), presentation + 13))
        matching = set()
        for second in checks:
            path = frames / f"{second:06d}.jpg"
            if path.is_file() and np.sum(reference * watermark_signature(path)) >= .7:
                matching.add(second)
        if any(second + 1 in matching and second + 2 in matching for second in matching if second < presentation - 3):
            continue
        if sum(second >= presentation - 2 for second in matching) < 3:
            continue
        # The station watermark can be carried into the first commercial for a few seconds.
        edge = content_boundary(source, index, max(seed - .5, loss - 5), loss + .2, loss - 3.5)
        if not edge or edge["score"] < 55:
            continue
        start = edge["frame"]
        breaks.append({
            "id": f"ad-{len(breaks) + 1:02d}", "kind": "ad", "title": f"Ad break {len(breaks) + 1:02d}",
            "suggested_start_frame": start, "suggested_end_frame": resume,
            "anchor_seconds": float(loss), "visual_evidence": "station_watermark_loss_and_studio_return",
        })
        stage["suggested_end_frame"] = start
        stage["end_evidence"] = "ad_break_start"
    return breaks


def encore_audio_transition(
    sound: np.ndarray, banner: float, duration: float, *, minimum_vocals: float = .28,
) -> int | None:
    times, music, speech, singing, _ = sound.T
    for position in np.flatnonzero((times >= banner + 3) & (times <= min(duration - 6, banner + 95))):
        past = speech[max(0, position - 3):position]
        following = slice(position, position + 3)
        soundtrack = music[following] + .5 * singing[following] - .6 * speech[following]
        if (len(past) == 3 and len(soundtrack) == 3 and past.mean() > .55 and speech[position] < .45
                and speech[following].mean() < .28 and soundtrack.mean() > .46
                and np.count_nonzero(singing[following] >= minimum_vocals) >= 2):
            return int(position)
    return None


def detect_encore(
    source: Path, index: FrameIndex, sound: np.ndarray, start: int,
    winner_artist: str | None, winner_song: str | None,
) -> dict:
    times, music, speech, singing, _ = sound.T
    heard = (music + .5 * singing - .6 * speech > .46) & (speech < .45)
    after_start = times >= index.seconds(start)
    recent = after_start & (times >= index.duration - 7)
    end = None
    truncated = False
    # Require a sustained break before treating the programme as having left the performance.
    stopping = after_start & (times >= index.seconds(start) + 9) & ~heard
    for first, stop in sustained_spans(stopping, 0, 3):
        if heard[stop:stop + 4].sum() >= 2:
            continue
        target = float(times[first])
        edge = content_boundary(source, index, target - 2, min(target + 3, index.duration), target)
        if edge:
            end = edge["frame"]
            break
    if end is None and recent.sum() >= 2 and heard[recent].mean() >= .67 and heard[-1]:
        end = len(index.pts)
        truncated = True
    anchors = times[after_start & heard & (singing >= .28)]
    return {
        "id": "encore-01", "kind": "encore", "artist": winner_artist, "title": winner_song,
        "filename_label": f"{winner_song} (Encore)" if winner_song else "Encore",
        "suggested_start_frame": start, "suggested_end_frame": end,
        "anchor_seconds": float(anchors[0]) if len(anchors) else index.seconds(start),
        "source_ends_during_clip": truncated,
    }


def detect_mc(
    source: Path, index: FrameIndex, sound: np.ndarray, frames: Path, candidates: list[dict],
    matcher: StudioMatcher | None = None,
) -> list[dict]:
    # Protect the estimated range of unresolved performances as well as exportable ones.
    occupied = []
    for candidate in candidates:
        start = candidate["suggested_start_frame"]
        end = candidate["suggested_end_frame"]
        if "title_card" in candidate:
            anchor = candidate["title_card"][0]
        else:
            anchor = candidate.get("winner_overlay_seconds", candidate.get("anchor_seconds"))
        if start is None:
            start = index.frame_at(max(0, anchor - 25))
        if end is None:
            end = index.frame_at(min(index.duration, anchor + 480))
        if end > start:
            occupied.append((start, end))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(occupied):
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    matcher = matcher or StudioMatcher(frames)
    spans = studio_speech_ranges(index, sound, merged, matcher)
    results = []
    for number, (first, last, low, high) in enumerate(spans, 1):
        lower, upper = index.seconds(low), index.seconds(high)
        start = low if first - lower <= 2.5 else None
        end = high if upper - last <= 2.5 else None
        if start is None:
            edge = content_boundary(source, index, max(lower, first - 2.8), min(upper, first + .45), first - .35)
            if edge:
                start = edge["frame"]
        if end is None:
            chart = next((t for t in range(last + 1, min(last + 6, int(upper) + 1))
                          if matcher.chart_visible(t)), None)
            target = chart - .35 if chart is not None else last + 1
            edge = content_boundary(source, index, max(lower, last - .5, target - 1.8),
                                    min(upper, target + 2.8), target)
            if edge:
                end = edge["frame"]
        results.append({
            "id": f"mc-{number:02d}", "kind": "mc", "title": f"MC {number:02d}",
            "suggested_start_frame": start, "suggested_end_frame": end,
            "studio_evidence_seconds": [first, last],
        })
    return results


def analyze_inkigayo(
    source: Path, index: FrameIndex, work: Path, *, ocr: OCR | None = None,
    vision: StageCardModel | None = None, progress: Progress | None = None, audio_backend: str = "auto",
) -> dict:
    ocr = ocr or OCR(work)
    selected_audio = resolve_audio_backend(audio_backend)
    portable = selected_audio == "yamnet"
    emit(progress, "audio", "started", backend=selected_audio, percent=16.0)
    sound = classify_sound(source, index, work, backend=selected_audio)
    music, speech, singing, crowd = (sound[:, column] for column in range(1, 5))
    soundtrack = music + .5 * singing - .6 * speech
    times = sound[:, 0]
    smoothed = np.convolve(soundtrack, np.ones(5) / 5, mode="full")[2:2 + len(times)]
    performance = [span for span in sustained_spans(smoothed > .43, 0, 9)
                   if times[span[1] - 1] - times[span[0]] >= 18]
    emit(progress, "audio", "finished", windows=len(sound), backend=selected_audio, percent=32.0,
         music_windows_seconds=[[float(times[first]), float(times[stop - 1])] for first, stop in performance],
         partial_candidates=[{
             "id": f"stage-{i:02d}", "kind": "stage", "title": None, "artist": None,
             "suggested_start_frame": index.frame_at(float(times[first])),
             "suggested_end_frame": min(len(index.pts), max(index.frame_at(float(times[first])) + 1, index.frame_at(float(times[stop - 1])))),
         } for i, (first, stop) in enumerate(performance, 1)])
    emit(progress, "proxy", "started", percent=33.0)
    frames = prepare_proxy(source, index, work, progress=progress, pct_start=33.0, pct_end=64.0)
    emit(progress, "proxy", "finished", percent=64.0)
    # Music gates the title search. Extend on both sides to retain intros and quiet lead-ins.
    eligible = set()
    for first, stop in performance:
        eligible.update(range(max(0, int(times[first]) - 18), int(times[stop - 1]) + 7))
    paths = [frames / f"{second:06d}.jpg" for second in sorted(eligible)]
    paths = [path for path in paths if path.is_file()]
    emit(progress, "title_scan", "started", total_frames=len(paths), audio_gated=True)
    if vision:
        hits = [second for second, score in vision.scan(paths, "inkigayo", progress).items()
                if score >= CARD_THRESHOLD]
    else:
        hits = []
        for path in paths:
            with Image.open(path) as image:
                if song_graphic(image):
                    hits.append(int(path.stem))
    card_spans = [(start, stop) for start, stop in
                  sustained_spans(np.isin(np.arange(int(index.duration) + 1), hits), 0, 2)]
    # A title is only enough for a stage if music resumes or continues after the card.
    cards = []
    for start, stop in card_spans:
        after = (times >= start + 5) & (times <= start + 38)
        if after.any() and np.mean(smoothed[after] > .43) >= .54:
            cards.append((start, stop))
    emit(progress, "title_scan", "finished", processed_frames=len(paths), card_spans_seconds=cards, percent=74.0)
    jobs = []
    stage_jobs = []
    left, top, right, bottom = STAGE_CARD_BOX
    for start, stop in cards:
        mid = (start + stop) // 2
        best_second = mid
        split = None
        for cand_sec in (mid, min(stop, start + 1), max(start, stop - 1)):
            frame_path = frames / f"{cand_sec:06d}.jpg"
            if not frame_path.is_file():
                continue
            with Image.open(frame_path) as image:
                cand_split = stage_card_split(image)
            if cand_split is not None:
                best_second = cand_sec
                split = cand_split
                break
        title_job = len(jobs)
        if split is None:
            jobs.append((best_second, STAGE_CARD_BOX))
            stage_jobs.append((title_job, None))
        else:
            jobs.extend(((best_second, (left, top, split, bottom)), (best_second, (split, top, right, bottom))))
            stage_jobs.append((title_job, title_job + 1))

    winner = None
    last_card = cards[-1][0] if cards else 0
    tail = np.flatnonzero((times >= max(last_card + 45, index.duration - 110)) & (speech >= .44))
    if len(tail):
        tail_start = max(0, int(times[tail[0]]) - 12)
        tail_stop = min(int(index.duration) - 1, int(times[tail[-1]]) + 16)
        boards, banners = [], []
        for second in range(tail_start, tail_stop + 1):
            path = frames / f"{second:06}.jpg"
            if path.is_file():
                with Image.open(path) as image:
                    if results_board(image):
                        boards.append(second)
                    if winner_graphic(image):
                        banners.append(second)
        for second in banners:
            nearby = [board for board in boards if 0 <= second - board <= 18]
            if len(nearby) >= 3:
                winner = nearby[0], second
                jobs.append((second, (251, 251, 507, 300)))
                break

    warnings = []
    emit(progress, "ocr", "started", scope="title_and_winner", backend=ocr.backend, proxy_size=[640, 360],
         crops=[{"seconds": second, "box": box} for second, box in jobs])
    reads, ocr_submitted, ocr_cache_hits, ocr_error = read_graphics(work, frames, jobs, ocr)
    if ocr_error:
        warnings.append({"phase": "ocr", "detail": ocr_error})
    failed_ocr = len(jobs) - len(reads)
    if failed_ocr:
        warnings.append({"phase": "ocr", "missing_results": failed_ocr})
    emit(progress, "ocr", "finished", scope="title_and_winner", submitted=ocr_submitted,
         cache_hits=ocr_cache_hits, missing_results=failed_ocr, percent=80.0,
         reads=[{"seconds": jobs[number][0], "box": jobs[number][1], "lines": lines}
                for number, lines in reads.items()])
    candidates = []
    emit(progress, "boundaries", "started", total_stages=len(cards), percent=81.0)
    contrast = soundtrack - .45 * crowd

    def _find_stage_start(arg: tuple[int, tuple[int, int]]):
        number, (card, card_end) = arg
        near = (times >= card - 12) & (times <= card + 2)
        rises = np.flatnonzero(near & (contrast - np.r_[contrast[0], contrast[:-1]] > .29))
        onset = float(times[rises[-1]]) if len(rises) else card - 4
        window = [max(0.0, card - 9), card - .3]
        edge = content_boundary(source, index, *window, min(card - .6, onset - .7))
        return number, card, card_end, onset, window, edge

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(cards)))) as pool:
        start_results = list(pool.map(_find_stage_start, enumerate(cards)))

    for number, card, card_end, onset, window, edge in start_results:
        title_job, artist_job = stage_jobs[number]
        if artist_job is not None:
            name = " ".join(line["text"] for line in reads.get(title_job, [])).strip()
            artist = " ".join(line["text"] for line in reads.get(artist_job, [])).strip()
        else:
            name, artist = _split_inkigayo_card_lines(reads.get(title_job, []))
        if edge is None:
            warnings.append({"phase": "stage_start", "title_card": [card, card_end], "detail": "No credible nearby cut."})
        candidates.append({
            "id": f"stage-{number + 1:02d}", "kind": "stage", "title": name or None, "artist": artist or None,
            "title_card": [card, card_end], "suggested_start_frame": edge["frame"] if edge else None,
            "suggested_end_frame": None, "audio_onset_seconds": onset,
        })
        emit(progress, "boundaries", "running", clip_id=candidates[-1]["id"], edge="start",
             search_seconds=window, audio_seconds=onset, frame=candidates[-1]["suggested_start_frame"])

    award = encore = None
    if winner:
        board, banner = winner
        labels = sorted(reads.get(len(jobs) - 1, []), key=lambda line: line.get("y", 0), reverse=True)
        min_award_start = (candidates[-1]["title_card"][0] + 45.0) if candidates else 0.0
        lead = np.flatnonzero((times >= max(min_award_start, board - 45)) & (times <= board) & (speech >= (.24 if portable else .45)))
        target = float(times[lead[0]]) - 1 if len(lead) else max(min_award_start, board - 8.0)
        edge = content_boundary(source, index, max(0.0, target - 2.5), target + 2.5, target)
        award_start = edge["frame"] if edge else index.frame_at(max(0.0, target))
        # Require at least +12s past banner so trophy fanfare does not truncate winner acceptance speech.
        transitions = [position for position in range(1, len(times))
                       if banner + 12 <= times[position] <= min(index.duration - 6, banner + 110)
                       and speech[max(0, position - 3):position].mean() > .50
                       and speech[position:position+3].mean() < .28
                       and soundtrack[position:position+3].mean() > .44]
        award_end = None
        if transitions:
            target = float(times[transitions[0]])
            if portable:
                # A mixed speech/music window can straddle the last presenter shot.
                target += 2.25
            edge = content_boundary(source, index, target - 1.5, target + 3, target)
            if edge:
                award_end = edge["frame"]
        winner_name = labels[-1]["text"] if len(labels) >= 2 else (labels[0]["text"] if len(labels) == 1 else None)
        winner_song = labels[0]["text"] if len(labels) >= 2 else None
        related_id = None
        if winner_name or winner_song:
            wn_norm = (winner_name or "").casefold()
            ws_norm = (winner_song or "").casefold()
            for st_cand in candidates:
                sa = (st_cand.get("artist") or "").casefold()
                st_title = (st_cand.get("title") or "").casefold()
                if (wn_norm and sa and (wn_norm in sa or sa in wn_norm)) or (ws_norm and st_title and (ws_norm in st_title or st_title in ws_norm)):
                    related_id = st_cand["id"]
                    break
        singing_transition = encore_audio_transition(sound, banner, index.duration, minimum_vocals=.20 if portable else .28)
        if award_end is not None and singing_transition is not None:
            singing_at = float(times[singing_transition])
            if abs(index.seconds(award_end) - singing_at) <= (5.25 if portable else 3):
                encore = detect_encore(source, index, sound, award_end, winner_name, winner_song)
                encore["related_stage_id"] = related_id
                emit(progress, "boundaries", "running", clip_id=encore["id"], audio_seconds=singing_at,
                     start_frame=award_end, end_frame=encore["suggested_end_frame"],
                     source_ends_during_clip=encore["source_ends_during_clip"])
        if award_end is None:
            tail_speech = np.flatnonzero((times >= banner) & ((speech >= 0.25) | (crowd >= 0.30)))
            if len(tail_speech):
                end_target = min(index.duration, float(times[tail_speech[-1]]) + 2.5)
                edge = content_boundary(source, index, max(float(banner), end_target - 3.0), min(index.duration, end_target + 2.0), end_target)
                award_end = edge["frame"] if edge else index.frame_at(end_target)
            else:
                award_end = len(index.pts)
            if award_start is not None and award_end <= award_start:
                award_end = len(index.pts)
        award = {
            "id": "award-01", "kind": "award", "title": "1위 수상", "artist": winner_name,
            "related_stage_id": related_id,
            "suggested_start_frame": award_start,
            "suggested_end_frame": award_end,
            "winner_overlay_seconds": banner,
        }

    stages = [item for item in candidates if item["kind"] == "stage"]
    matcher = StudioMatcher(frames)
    intros, intro_warnings = detect_comeback_intros(source, index, work, frames, stages, ocr, matcher, progress)
    warnings.extend(intro_warnings)

    def _find_stage_end(arg: tuple[int, dict]):
        number, current = arg
        start = current["title_card"][0]
        following = intros.get(number + 1) or (stages[number + 1] if number + 1 < len(stages) else award)
        if following and following["suggested_start_frame"] is not None:
            limit = index.seconds(following["suggested_start_frame"])
        else:
            limit = min(index.duration, start + 480)
        target = stage_end_target(sound, smoothed, start, limit, portable=portable)
        window = None
        if target is not None:
            window = [max(start + 42, target - 4), min(limit + .02, target + 5)]
            edge = content_boundary(source, index, *window, target)
            if portable and edge is None and target + 5 < limit:
                extended_stop = min(limit + .02, target + 10)
                late = content_boundary(source, index, window[1] - .5, extended_stop, target + 5)
                window[1] = extended_stop
                if late and late["score"] >= 55:
                    edge = late
            if edge:
                refined = refine_stage_ending(source, index, sound, frames, edge, limit)
                if refined:
                    edge, departure = refined
                    current["end_evidence"] = "ending_graphic_departure"
                    current["ending_graphic_disappears_by_second"] = departure
                current["suggested_end_frame"] = min(edge["frame"], index.frame_at(limit))
                current["audio_end_seconds"] = target
        if current["suggested_end_frame"] is None and following and limit - start < 235:
            current["suggested_end_frame"] = following["suggested_start_frame"]
            current["end_evidence"] = "adjacent_boundary"
        return number, current, window, target

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(stages)))) as pool:
        end_results = list(pool.map(_find_stage_end, enumerate(stages)))

    for number, current, window, target in end_results:
        emit(progress, "boundaries", "running", clip_id=current["id"], edge="end",
             percent=round(82.0 + 14.0 * ((number + 1) / max(1, len(stages))), 1),
             search_seconds=window, audio_seconds=target, frame=current["suggested_end_frame"], stages_examined=number + 1,
             total_stages=len(stages), evidence=current.get("end_evidence"),
             ending_graphic_disappears_by_second=current.get("ending_graphic_disappears_by_second"),
             partial_candidates=[{
                 "id": c["id"], "kind": c["kind"], "title": c.get("title"), "artist": c.get("artist"),
                 "suggested_start_frame": c["suggested_start_frame"], "suggested_end_frame": c["suggested_end_frame"],
             } for c in stages if c.get("suggested_start_frame") is not None and c.get("suggested_end_frame") is not None])
    if award:
        candidates.append(award)
    if encore:
        candidates.append(encore)
    candidates.extend(intros.values())
    emit(progress, "mc", "started")
    mc = detect_mc(source, index, sound, frames, candidates, matcher)
    candidates.extend(mc)
    emit(progress, "mc", "finished", candidates=len(mc))
    breaks = detect_ad_breaks(source, index, frames, stages, mc)
    candidates.extend(breaks)
    emit(progress, "ad_breaks", "finished", candidates=len(breaks))
    emit(progress, "boundaries", "finished", candidates=len(candidates), percent=98.0)
    return {
        "schema": "autocut.inkigayo-detections.v1", "source": index.media, "duration": index.duration,
        "frame_count": len(index.pts), "candidates": candidates, "warnings": warnings,
        "audio_windows": len(sound), "audio_backend": selected_audio,
        "ocr_jobs": len(jobs), "ocr_submitted": ocr_submitted,
        "ocr_cache_hits": ocr_cache_hits, "ocr_jobs_without_result": failed_ocr,
        "supported_kinds": ["stage", "award", "encore", "mc", "vcr", "ad"],
    }
