from __future__ import annotations

import json
import os
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image

from .audio import quiet_db, read_envelope, transcribe_window
from .boundary import dissolve_strength
from .media import FrameIndex, MediaError, active_hardware_decoder_label, bounded_input, ffmpeg
from .media import hardware_accel_input_args, source_identity, write_json
from .ocr import OCR
from .progress import Progress, emit
from .program_scene import MIN_INLIERS, MusicBankStudioMatcher
from .vision import CARD_THRESHOLD, StageCardModel


def lower_third_score(image: Image.Image) -> float:
    # KBS Music Bank song card, measured in the 640x360 proxy coordinate space.
    band = np.asarray(image.crop((186, 277, 454, 323)), dtype=np.int16)
    red, green, blue = band[5:42].transpose(2, 0, 1)
    chroma = ((blue - green > 38) & (blue - red > 11)).mean()

    def edge(y: int) -> float:
        distance = np.abs(band[y - 2:y + 3, 14:254] - band[y - 4:y + 1, 14:254]).sum(axis=2)
        return float((distance > 34).mean(axis=1).max())

    return float(chroma * (edge(4) + edge(43)))


def title_detail(image: Image.Image) -> np.ndarray:
    pixels = np.asarray(image.crop((100, 29, 246, 45)).convert("L"), dtype=np.float32)
    padded = np.pad(pixels, 1, mode="edge")
    smooth = (
        4 * pixels + 2 * (padded[1:-1, :-2] + padded[1:-1, 2:]
                          + padded[:-2, 1:-1] + padded[2:, 1:-1])
        + padded[:-2, :-2] + padded[:-2, 2:] + padded[2:, :-2] + padded[2:, 2:]
    ) / 16
    return pixels - smooth


def _run_proxy_ffmpeg(
    args: list[str], total_seconds: float, progress: Progress | None, accel_label: str,
    pct_start: float = 16.0, pct_end: float = 55.0,
) -> None:
    """Run proxy extraction with live FFmpeg -progress streaming so UI stays responsive."""
    from time import monotonic

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin", *args]
    if progress is None:
        subprocess.run(cmd, check=True)
        return
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin", "-progress", "pipe:1", *args]
    last_emit = monotonic()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                raw = line.split("=", 1)[1].strip()
                if raw.isdigit():
                    sec = int(raw) / 1_000_000.0
                    now = monotonic()
                    if now - last_emit >= 0.45:
                        last_emit = now
                        ratio = min(1.0, max(0.0, sec / max(0.1, total_seconds)))
                        pct = pct_start + (pct_end - pct_start) * ratio
                        emit(progress, "proxy", "running", percent=round(pct, 1),
                             processed_seconds=round(sec, 1), total_seconds=round(total_seconds, 1),
                             accel=accel_label)
        stderr = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd, output="", stderr=stderr)


def prepare_proxy(
    source: Path, index: FrameIndex, work: Path, *, progress: Progress | None = None,
    pct_start: float = 16.0, pct_end: float = 55.0,
) -> Path:
    metadata, frames = work / "proxy.json", work / "frames"
    hardware = hardware_scene_scan(index)
    hw_input = hardware_accel_input_args(index.video)
    accel_label = active_hardware_decoder_label(index.video)
    settings = {"source": index.media, "video_stream": index.video["index"], "version": 4 if (hardware or hw_input) else 1}
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8-sig")) == settings:
        if (frames / "000000.jpg").is_file():
            emit(progress, "proxy", "running", percent=round(pct_end, 1), accel=accel_label, cached=True)
            return frames
    frames.mkdir(parents=True, exist_ok=True)
    for file in frames.glob("*.jpg"):
        if re.fullmatch(r"[0-9]{6,}\.jpg", file.name):
            file.unlink()
    args = [
        "-threads", "2", "-i", str(source), "-map", f"0:{index.video['index']}",
        "-vf", "setpts=PTS-STARTPTS,fps=1,scale=640:360", "-q:v", "4",
        "-threads:v", "2", "-start_number", "0", str(frames / "%06d.jpg"),
    ]
    if hardware:
        accelerated = [
            "-skip_frame", "nokey", "-hwaccel", "videotoolbox", "-threads", "2",
            "-hwaccel_output_format", "videotoolbox_vld", "-i", str(source),
            "-map", f"0:{index.video['index']}",
            "-vf", f"setpts=PTS-STARTPTS,fps=1,{hardware_scale(index, 640, 360)}",
            "-q:v", "4", "-threads:v", "2", "-start_number", "0", str(frames / "%06d.jpg"),
        ]
        try:
            _run_proxy_ffmpeg(accelerated, index.duration, progress, accel_label, pct_start, pct_end)
        except subprocess.CalledProcessError:
            for file in frames.glob("*.jpg"):
                if re.fullmatch(r"[0-9]{6,}\.jpg", file.name):
                    file.unlink()
            _run_proxy_ffmpeg(args, index.duration, progress, "CPU", pct_start, pct_end)
    elif hw_input:
        # Use GPU hardware decode (VideoToolbox / D3D11VA / VA-API) with capped 2 threads to avoid pegging CPU.
        accelerated = [
            *hw_input, "-threads", "2", "-i", str(source), "-map", f"0:{index.video['index']}",
            "-vf", "setpts=PTS-STARTPTS,fps=1,scale=640:360", "-q:v", "4",
            "-threads:v", "2", "-start_number", "0", str(frames / "%06d.jpg"),
        ]
        try:
            _run_proxy_ffmpeg(accelerated, index.duration, progress, accel_label, pct_start, pct_end)
        except subprocess.CalledProcessError:
            for file in frames.glob("*.jpg"):
                if re.fullmatch(r"[0-9]{6,}\.jpg", file.name):
                    file.unlink()
            _run_proxy_ffmpeg(args, index.duration, progress, "CPU", pct_start, pct_end)
    else:
        _run_proxy_ffmpeg(args, index.duration, progress, "CPU", pct_start, pct_end)
    if source_identity(source) != index.media:
        raise MediaError("Source changed during the scan.")
    write_json(metadata, settings)
    return frames


def scan_graphics(
    frames: Path, vision: StageCardModel | None = None, progress: Progress | None = None,
) -> tuple[list[tuple[int, int]], dict[int, np.ndarray], dict[int, np.ndarray]]:
    hits = []
    details = {}
    palettes = {}
    paths = sorted(path for path in frames.glob("*.jpg") if path.stem.isdecimal())
    emit(progress, "title_scan", "started", total_frames=len(paths), audio_gated=False)
    model_scores = vision.scan(paths, "music-bank", progress) if vision else None
    for path in paths:
        with Image.open(path) as image:
            second = int(path.stem)
            details[second] = title_detail(image)
            pixels = np.asarray(image.resize((80, 45)))[4:38, 3:77].astype(np.int16) // 64
            bins = pixels @ np.array([16, 4, 1], dtype=np.int16)
            palettes[second] = np.bincount(bins.ravel(), minlength=64) / bins.size
            has_card = (lower_third_score(image) >= 1.3 if model_scores is None
                        else model_scores[second] >= CARD_THRESHOLD)
            if has_card:
                hits.append(second)
    groups = []
    for _, values in groupby(enumerate(hits), key=lambda pair: pair[1] - pair[0]):
        times = [second for _, second in values]
        if len(times) >= 3:
            groups.append((times[0], times[-1] + 1))
    emit(progress, "title_scan", "finished", processed_frames=len(paths), card_spans_seconds=groups)
    return groups, details, palettes


def palette_change(palettes: dict[int, np.ndarray], seconds: float) -> float:
    second = round(seconds)
    before = [palettes[t] for t in range(second - 5, second - 1) if t in palettes]
    after = [palettes[t] for t in range(second + 2, second + 6) if t in palettes]
    if len(before) < 2 or len(after) < 2:
        return 0.0
    overlap = np.sqrt(np.mean(before, axis=0) * np.mean(after, axis=0)).sum()
    return round(max(0.0, 1 - float(overlap)), 4)


def sustained_change(palettes: dict[int, np.ndarray], seconds: float) -> float:
    """Compare a short window before and after the transition, reducing single-shot cuts."""
    center = round(seconds)
    before = [palettes[t] for t in range(center - 6, center - 1) if t in palettes]
    after = [palettes[t] for t in range(center + 2, center + 7) if t in palettes]
    if len(before) < 3 or len(after) < 3:
        return 0.0
    previous = np.mean(before, axis=0)
    following = np.mean(after, axis=0)
    return round(max(0.0, 1 - float(np.sqrt(previous * following).sum())), 4)


def studio_scene_score(palettes: dict[int, np.ndarray], seconds: float) -> float:
    """Detect the repeated white speaker-wall MC set used by this Music Bank layout."""
    center = round(seconds)
    samples = [palettes[t] for t in range(center + 1, center + 5) if t in palettes]
    if len(samples) < 2:
        return 0.0
    average = np.mean(samples, axis=0)
    # The fixed wall is bright and nearly neutral, unlike most stage lighting.
    bright = float(average[48:].sum())
    neutral = float(average[(np.arange(64) % 16 > 10)].sum())
    return round(min(1.0, max(0.0, bright * 1.6 + neutral * 1.2)), 4)


def persistent_title(
    details: dict[int, np.ndarray], card_end: int, search_end: int,
) -> list[int]:
    training = [details[t] for t in range(card_end + 6, min(search_end, card_end + 36)) if t in details]
    if len(training) < 6:
        return []
    template = np.median(training, axis=0)
    mask = abs(template) > 5
    if mask.sum() < 16:
        return []
    vector = template[mask]
    norm = np.linalg.norm(vector)
    times = []
    for time in range(card_end - 2, search_end):
        if time not in details:
            continue
        sample = details[time][mask]
        denominator = norm * np.linalg.norm(sample)
        if denominator and (sample @ vector) / denominator >= 0.55:
            times.append(time)
    stable = []
    for second in times:
        if stable and second - stable[-1] > 12:
            if len(stable) >= 4:
                break
            stable.clear()
        stable.append(second)
    return stable if len(stable) >= 4 else []


def normalize_text(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def song_card_split(image: Image.Image) -> int | None:
    pixels = np.asarray(image)[22:88]
    ink = ((pixels.min(axis=2) > 175).sum(axis=0) > 4).nonzero()[0]
    if len(ink) < 60:
        return None
    gaps = np.diff(ink)
    midpoints = (ink[1:] + ink[:-1]) // 2
    gaps[(midpoints < image.width * .26) | (midpoints > image.width * .74)] = 0
    largest = int(gaps.argmax())
    if gaps[largest] < 38 or np.count_nonzero(gaps >= 0.8 * gaps[largest]) != 1:
        return None
    return int((ink[largest] + ink[largest + 1]) // 2)


def read_song_card(
    frames: Path, work: Path, cards: list[tuple[int, int]], ocr: OCR,
) -> tuple[dict, dict]:
    crops = work / "card-ocr"
    crops.mkdir(exist_ok=True)
    jobs, half_jobs = [], []
    for start, stop in cards:
        for sec in range(start + 1, stop, 2):
            with Image.open(frames / f"{sec:06}.jpg") as image:
                # First line of the title card. The next line contains composer credits.
                crop = image.crop((165, 283, 475, 303))
                crop = crop.resize((1550, 100), Image.Resampling.LANCZOS)
                path = crops / f"{sec:06}.png"
                crop.save(path)
                split = song_card_split(crop)
                if split is not None:
                    for number, (left, right) in enumerate(((0, split), (split, crop.width)), 1):
                        half_path = crops / f"{sec:06}-{number}.png"
                        crop.crop((left, 0, right, crop.height)).save(half_path)
                        half_jobs.append({"id": -(sec * 2 + number), "path": str(half_path.resolve())})
            jobs.append({"id": sec, "path": str(path.resolve())})
    results = ocr.read(jobs + half_jobs)
    return ({key: lines for key, lines in results.items() if key >= 0},
            {-key: lines for key, lines in results.items() if key < 0})


def visible_names(halves: dict, start: int, stop: int, full_title: str) -> dict:
    reads = Counter()
    for second in range(start + 1, stop, 2):
        song, artist = (
            " ".join(line["text"] for line in halves.get(second * 2 + number, []))
            for number in (1, 2)
        )
        if song and artist:
            reads[(song, artist)] += 1
    expected = normalize_text(full_title)
    agreement = {
        pair: SequenceMatcher(None, normalize_text(" ".join(pair)), expected).ratio()
        for pair in reads
    }
    compatible = [pair for pair in reads if not expected or agreement[pair] >= .8]
    if not compatible:
        return {}
    song, artist = max(compatible, key=lambda pair: (reads[pair], agreement[pair]))
    return {"artist": artist, "filename_label": song}


def hardware_scene_scan(index: FrameIndex) -> bool:
    return (
        os.sys.platform == "darwin" and index.video.get("height", 0) >= 1440
        and index.video.get("codec_name") == "hevc"
        and index.video.get("pix_fmt") in {"yuv420p", "yuv420p10le"}
    )


def hardware_scale(index: FrameIndex, width: int, height: int) -> str:
    pixel_format = "p010le" if index.video["pix_fmt"] == "yuv420p10le" else "nv12"
    return f"scale_vt={width}:{height},hwdownload,format={pixel_format},scale={width}:{height}"


def source_frames(
    source: Path, index: FrameIndex, start_seconds: float, stop_seconds: float,
) -> tuple[int, np.ndarray]:
    start = index.frame_at(max(0, start_seconds))
    end = index.frame_at(min(index.duration, stop_seconds))
    if end - start < 2:
        return start, np.empty((0, 54, 96, 3), dtype=np.uint8)
    first, stop = index.timestamp(start), index.timestamp(end)
    prefix = ["ffmpeg", "-v", "error", "-nostdin"]
    trim = f"settb={index.time_base},trim=start_pts={first}:end_pts={stop}"
    mapping = ["-map", f"0:{index.video['index']}", "-an", "-vf"]
    output = ["-fps_mode", "passthrough", "-threads:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    expected_bytes = (end - start) * 96 * 54 * 3
    content = b""
    if hardware_scene_scan(index):
        try:
            content = subprocess.check_output([
                *prefix, "-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld",
                *bounded_input(source, index, start, end, preroll=2.0), *mapping,
                f"{trim},{hardware_scale(index, 96, 54)}", *output,
            ])
        except subprocess.CalledProcessError:
            pass
    if len(content) != expected_bytes:
        hw_args = hardware_accel_input_args(index.video)
        if hw_args:
            try:
                content = subprocess.check_output([
                    *prefix, *hw_args, *bounded_input(source, index, start, end),
                    *mapping, f"{trim},scale=96:54", *output,
                ])
            except subprocess.CalledProcessError:
                content = b""
    if len(content) != expected_bytes:
        content = subprocess.check_output([
            *prefix, *bounded_input(source, index, start, end), *mapping, f"{trim},scale=96:54", *output,
        ])
    if len(content) != expected_bytes:
        raise MediaError("The source seek did not return the indexed scene window.")
    return start, np.frombuffer(content, dtype=np.uint8).reshape(-1, 54, 96, 3)


def scene_changes(
    source: Path, index: FrameIndex, start_seconds: float, stop_seconds: float,
) -> list[tuple[int, float, float]]:
    start, frames = source_frames(source, index, start_seconds, stop_seconds)
    if len(frames) < 2:
        return []
    end = start + len(frames)
    distance = np.abs(np.diff(frames[:, 3:46, 3:93].astype(np.int16), axis=0))
    scores = distance.mean(axis=(1, 2, 3))
    step = (index.seconds(end) - index.seconds(start)) / (end - start)
    blends = dissolve_strength(frames[:, 6:48:2, 6:90:2], max(1, round(0.10 / step)))
    return [
        (start + offset, round(float(score), 3), round(float(blends[offset]), 3))
        for offset, score in enumerate(scores, 1)
    ]


def transition_score(edge: dict, hard_cut_limit: float) -> float:
    return min(edge["score"], hard_cut_limit) + 4.5 * max(0, edge.get("dissolve_score", 0) - 7)


def ranked_changes(
    source: Path, index: FrameIndex, start: float, stop: float, count: int = 6,
    *, include_dissolves: bool = True,
) -> list[dict]:
    found = scene_changes(source, index, start, stop)
    chosen = []

    def rank(item: tuple[int, float, float]) -> float:
        _, hard, blend = item
        if not include_dissolves:
            return hard
        return min(hard, 110) + 4.5 * max(0, blend - 7)

    for position, score, dissolve in sorted(found, key=rank, reverse=True):
        second = index.seconds(position)
        if all(abs(second - item["seconds"]) >= 0.24 for item in chosen):
            chosen.append({
                "frame": position, "seconds": round(second, 6), "score": score,
                "dissolve_score": dissolve,
            })
            if len(chosen) == count:
                break
    return chosen


def choose_start(changes: list[dict], card: int, previous_stage: dict | None) -> dict | None:
    recent = [item for item in changes if 0.45 <= card - item["seconds"] <= 7]
    if not recent:
        return None
    selected = max(
        recent, key=lambda item: transition_score(item, 70) - 3 * abs(card - item["seconds"] - 2.4)
        + 4 * min(3, item.get("audio_quiet_db") or 0) + 60 * item["palette_change"],
    )
    previous_title_end = previous_stage["last_persistent_title_seconds"] if previous_stage else None
    if previous_title_end is not None and 30 <= card - previous_title_end <= 42:
        neighboring_changes = changes + previous_stage["end_transition_candidates"]
        extended = [
            item for item in changes
            if 8 <= item["seconds"] - previous_title_end <= 13 and item["score"] >= 55
            and item["palette_change"] >= max(0.35, selected["palette_change"] + 0.10)
            and not any(
                0 < item["seconds"] - earlier["seconds"] <= 4 and earlier["score"] > item["score"]
                for earlier in neighboring_changes
            )
        ]
        if extended:
            return max(extended, key=lambda item: transition_score(item, 70) + 60 * item["palette_change"])
    return selected


def choose_end(endings: list[dict], last_title: int) -> dict:
    def rank(edge: dict) -> float:
        return (
            transition_score(edge, 95) - 1.8 * abs(edge["seconds"] - last_title - 11)
            + 1.5 * (edge["audio_quiet_db"] or 0) + 50 * edge["palette_change"]
            + 80 * edge["sustained_change"] + 150 * edge["studio_match_score"]
        )

    selected = max(endings, key=rank)
    if selected["dissolve_score"] >= 12 and selected["studio_match_score"] >= 0.9:
        earlier_arrivals = [
            edge for edge in endings
            if 0 < selected["seconds"] - edge["seconds"] <= 1.0
            and edge["studio_match_score"] >= 0.9
        ]
        if earlier_arrivals:
            selected = min(earlier_arrivals, key=lambda edge: edge["seconds"])
    return selected


def confirm_tail_arrival(
    source: Path, index: FrameIndex, studio: MusicBankStudioMatcher, edge: dict,
) -> bool:
    """Use source frames when the proxy has no room to observe the studio after a cut."""
    first = index.frame_at(max(0, edge["seconds"] - 0.65))
    anchor = edge["frame"]
    stop = len(index.pts)
    command = [
        "ffmpeg", "-v", "error", "-nostdin", *bounded_input(source, index, first, stop),
        "-map", f"0:{index.video['index']}", "-an",
        "-vf", f"settb={index.time_base},trim=start_pts={index.timestamp(first)}:"
        f"end_pts={index.timestamp(stop)},scale=640:360,format=gray",
        "-fps_mode", "passthrough", "-threads:v", "1", "-f", "rawvideo", "-",
    ]
    raw = subprocess.check_output(command)
    if len(raw) != (stop - first) * 640 * 360:
        raise MediaError("The source seek did not return the indexed tail window.")
    images = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 360, 640)
    prior = images[:anchor - first]
    following = images[anchor - first + 1:]
    if len(following) < 3 or len(prior) < 6:
        return False
    earlier = prior[np.linspace(0, len(prior) // 2, 3, dtype=int)]
    later = following[np.linspace(len(following) // 2, len(following) - 1, 3, dtype=int)]
    return (
        all(studio.image_score(image) >= MIN_INLIERS for image in later)
        and all(studio.image_score(image) < MIN_INLIERS for image in earlier)
    )


def identify_ending(
    frames: Path, work: Path, last_card: int, duration: float, title: str | None,
    ocr: OCR,
) -> tuple[int, str] | None:
    if duration - last_card < 25:
        return None
    crops = work / "encore-ocr"
    crops.mkdir(exist_ok=True)
    jobs = []
    for sec in range(max(last_card + 20, int(duration) - 240), int(duration), 2):
        frame = frames / f"{sec:06}.jpg"
        if not frame.exists():
            continue
        with Image.open(frame) as image:
            crop = image.crop((489, 38, 621, 86)).resize((660, 240), Image.Resampling.LANCZOS)
            path = crops / f"{sec:06}.png"
            crop.save(path)
        jobs.append({"id": sec, "path": str(path.resolve())})
    hits = []
    expected = normalize_text(title or "")
    for sec, lines in sorted(ocr.read(jobs).items()):
        texts = [line["text"] for line in lines]
        if len(texts) < 2:
            continue
        pair = normalize_text(" ".join(texts[:2]))
        if (expected and pair == expected) or any(re.search(r"1\s*위", value) for value in texts):
            hits.append((sec, " / ".join(texts)))
    for first, second, third in zip(hits, hits[1:], hits[2:]):
        if third[0] - first[0] <= 6 and second[0] - first[0] <= 4:
            return first
    return None


def scoreboard_visible(pixels: np.ndarray) -> bool:
    boxes = ((226, 237, 414, 253), (48, 220, 180, 240), (455, 220, 585, 240), (224, 294, 414, 314))
    return all((pixels[y:bottom, x:right].min(axis=2) > 200).mean() > 0.55
               for x, y, right, bottom in boxes)


def winner_banner_visible(pixels: np.ndarray) -> bool:
    red, green, blue = pixels[230:256, 242:303].astype(np.int16).transpose(2, 0, 1)
    return float(((red - green > 55) & (blue - green > 40)).mean()) > 0.50


def award_shots(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = pixels.shape[-3:-1]
    luma = pixels.mean(axis=-1)
    top = luma[..., height // 25:height // 3, width // 18:-width // 16]
    center = luma[..., height * 35 // 100:height * 60 // 100, width // 14:-width // 14]
    dark = (top < 60).mean(axis=(-2, -1))
    bright = (top > 170).mean(axis=(-2, -1))
    wide = (dark > .37) & (bright < .24) & ((center > 170).mean(axis=(-2, -1)) > .51)
    presenter = (dark < .19) & (bright > .68) & ((center > 170).mean(axis=(-2, -1)) > .22)
    return wide, presenter


def sustained_spans(flags: list[bool] | np.ndarray, start: int, minimum: int) -> list[tuple[int, int]]:
    spans = []
    for visible, entries in groupby(enumerate(flags, start), key=lambda item: item[1]):
        positions = [position for position, _ in entries]
        if visible and len(positions) >= minimum:
            spans.append((positions[0], positions[-1] + 1))
    return spans


def match_award_artist(
    proxies: list[np.ndarray], first: int, board: tuple[int, int], reveal: tuple[int, int],
    encore_title: str, work: Path, ocr: OCR,
) -> str | None:
    jobs = []
    crops = work / "award-ocr"
    crops.mkdir(exist_ok=True)
    regions = ((42, 238, 188, 293), (448, 238, 597, 293))
    seconds = range(board[0] + 1, board[1], max(1, (board[1] - board[0]) // 3))
    sides: list[int] = []

    def queue(second: int, region: tuple[int, int, int, int]) -> None:
        x, y, right, bottom = region
        path = crops / f"{len(jobs):03d}.png"
        image = Image.fromarray(proxies[second - first][y:bottom, x:right])
        image.resize((image.width * 3, image.height * 3), Image.Resampling.LANCZOS).save(path)
        jobs.append({"id": len(jobs), "path": str(path.resolve())})

    for second in seconds:
        for side, region in enumerate(regions):
            sides.append(side)
            queue(second, region)
    for second in range(*reveal):
        queue(second, (163, 241, 490, 314))
    results = ocr.read(jobs)
    encore = normalize_text(encore_title)
    banner_words = [
        normalize_text(line["text"])
        for number in range(len(sides), len(jobs)) for line in results.get(number, [])
    ]
    options = [Counter(), Counter()]
    for number, side in enumerate(sides):
        lines = results.get(number, [])
        # The song is above the artist. Older external OCR helpers may omit coordinates.
        texts = [line["text"] for line in sorted(lines, key=lambda line: -line.get("y", 0))]
        if len(texts) == 2:
            options[side][tuple(texts)] += 1
    winners = []
    for reads in options:
        if not reads:
            continue
        (song, artist), votes = reads.most_common(1)[0]
        song_key, artist_key = normalize_text(song), normalize_text(artist)
        if min(len(song_key), len(artist_key)) < 2:
            continue
        agrees = song_key + artist_key in encore or artist_key + song_key in encore
        banner_match = any(SequenceMatcher(None, song_key, line).ratio() >= .82 for line in banner_words)
        if votes >= 2 and (agrees or (banner_match and song_key in encore)):
            winners.append(artist)
    return winners[0] if len(winners) == 1 else None


def identify_award(
    source: Path, index: FrameIndex, frames: Path, work: Path, final_stage: dict,
    encore: dict, ocr: OCR, speech_model: Path | None,
) -> dict | None:
    encore_frame = encore["suggested_start_frame"]
    if encore_frame is None or final_stage["suggested_end_frame"] is None:
        return None
    encore_start = index.seconds(encore_frame)
    first = max(int(index.seconds(final_stage["suggested_end_frame"])), int(encore_start) - 150)
    proxies = []
    for second in range(first, int(encore_start) + 1):
        with Image.open(frames / f"{second:06}.jpg") as image:
            proxies.append(np.asarray(image))
    boards = sustained_spans([scoreboard_visible(frame) for frame in proxies], first, 4)
    sequences = []
    for board in boards:
        window = proxies[board[1] - first:board[1] - first + 9]
        reveals = sustained_spans([winner_banner_visible(frame) for frame in window], board[1], 2)
        sequences.extend((board, reveal) for reveal in reveals if reveal[0] - board[1] <= 3)
    if len(sequences) != 1:
        return None
    board, reveal = sequences[0]
    candidate = {
        "id": "award-01", "kind": "award", "state": "needs_review", "filename_label": "1위 수상",
        "scoreboard_proxy_seconds": board, "winner_banner_proxy_seconds": reveal,
        "suggested_start_frame": None, "suggested_end_frame": None,
    }
    artist = match_award_artist(proxies, first, board, reveal, encore["title"], work, ocr)
    if not artist:
        return {**candidate, "detection_issue": "unconfirmed_winner"}
    candidate["artist"] = artist
    candidate["title"] = f"{artist} - 1위 수상"

    # Use the presenters and the wide shot before the tally, then the return
    # to the presenters after the speech. Find both transitions on source frames.
    lead_start = max(first, board[0] - 55)
    if lead_start < board[0]:
        wide, presenter = award_shots(np.stack(proxies[lead_start - first:board[0] - first]))
        preceding = sustained_spans(presenter, lead_start, 3)
        openings = sustained_spans(wide, lead_start, 2)
        presenter_start = preceding[-1][0] if preceding else None
        opening = next((span for span in reversed(openings)
                        if presenter_start is not None and 0 <= presenter_start - span[1] <= 3), None)
        if opening:
            frame, decoded = source_frames(source, index, opening[0] - 1.25, opening[0] + 1.25)
            wide, _ = award_shots(decoded)
            active = sustained_spans(wide, frame, 5)
            if active:
                candidate["suggested_start_frame"] = active[0][0]
                candidate["start_boundary_evidence"] = "stage_wide_shot_before_award_presenters"
    if speech_model and index.audio and presenter_start is not None:
        first_frame = index.frame_at(max(0, presenter_start - 1))
        stop_frame = index.frame_at(board[0])
        commands = transcribe_window(source, index, first_frame, stop_frame, speech_model)
        for item in commands:
            text = normalize_text(item["text"])
            if not re.search(r"(?:순위|1위|일위)(?:를)?발표", text):
                continue
            offset = item["offsets"]["from"] / 1000
            second = index.seconds(first_frame) + offset
            if presenter_start <= second < board[0] - 1:
                candidate["suggested_start_frame"] = index.frame_at(max(presenter_start, second - .2))
                candidate["start_boundary_evidence"] = "presenter_announces_rankings"
                candidate["start_speech_evidence"] = {"seconds": round(second, 3), "text": item["text"].strip()}
                break

    tail_start = max(reveal[1], int(encore_start) - 32)
    if tail_start >= encore_start:
        return candidate
    _, presenter = award_shots(np.stack(proxies[tail_start - first:]))
    returns = sustained_spans(presenter, tail_start, 4)
    if returns and encore_start - returns[-1][1] <= 3:
        second = returns[-1][0]
        edges = ranked_changes(source, index, second - 1.2, second + 1.2, include_dissolves=False)
        if edges and edges[0]["score"] >= 40:
            candidate["suggested_end_frame"] = edges[0]["frame"]
            candidate["end_boundary_evidence"] = "return_to_closing_presenters"
    return candidate


def analyze_music_bank(
    source: Path, index: FrameIndex, work: Path, *, ocr: OCR | None = None,
    speech_model: Path | None = None, vision: StageCardModel | None = None, progress: Progress | None = None,
) -> dict:
    ocr = ocr or OCR(work)
    emit(progress, "proxy", "started", percent=16.0, accel=active_hardware_decoder_label(index.video))
    frames = prepare_proxy(source, index, work, progress=progress, pct_start=16.0, pct_end=52.0)
    emit(progress, "proxy", "finished", percent=52.0)
    cards, title_graphics, palettes = scan_graphics(frames, vision, progress)
    emit(progress, "ocr", "started", scope="title", percent=66.0)
    reads, halves = read_song_card(frames, work, cards, ocr)
    emit(progress, "ocr", "finished", scope="title", title_reads=len(reads), half_reads=len(halves), percent=72.0)
    emit(progress, "audio", "started", percent=73.0)
    envelope = read_envelope(source, index, work) if cards else np.array([])
    emit(progress, "audio", "finished", windows=len(envelope), percent=78.0)
    studio = MusicBankStudioMatcher()
    candidates = []
    emit(progress, "boundaries", "started", total_stages=len(cards), percent=79.0)

    def _gather_stage_edges(arg: tuple[int, tuple[int, int]]):
        number, (start, stop) = arg
        texts = Counter(
            " ".join(line["text"] for line in reads.get(sec, []))
            for sec in range(start + 1, stop, 2) if reads.get(sec)
        )
        title = texts.most_common(1)[0][0] if texts else None
        search_first = max(0, start - 26)
        search_last = start - 0.4
        near_first = max(search_first, start - 7)
        changes = ranked_changes(source, index, near_first, search_last, count=12)
        changes.extend(ranked_changes(source, index, search_first, near_first, count=12))
        for edge in changes:
            edge["audio_quiet_db"] = quiet_db(envelope, edge["seconds"])
            edge["palette_change"] = palette_change(palettes, edge["seconds"])
            edge["sustained_change"] = sustained_change(palettes, edge["seconds"])
            edge["studio_scene_score"] = studio_scene_score(palettes, edge["seconds"])
        next_title = cards[number][0] if number < len(cards) else round(index.duration)
        persistent = persistent_title(title_graphics, stop, min(next_title, start + 720))
        last_title = persistent[-1] if persistent else None
        end_search = [last_title + 2, min(next_title, index.duration, last_title + 27)] if last_title else None
        endings = ranked_changes(source, index, *end_search, count=16) if end_search else []
        for edge in endings:
            edge["audio_quiet_db"] = quiet_db(envelope, edge["seconds"])
            edge["palette_change"] = palette_change(palettes, edge["seconds"])
            edge["sustained_change"] = sustained_change(palettes, edge["seconds"])
            edge["studio_scene_score"] = studio_scene_score(palettes, edge["seconds"])
            edge["studio_match_score"] = studio.arrival_score(frames, edge["seconds"])
        return number, start, stop, texts, title, search_first, search_last, changes, last_title, end_search, endings

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(cards)))) as pool:
        gathered = list(pool.map(_gather_stage_edges, enumerate(cards, 1)))

    for number, start, stop, texts, title, search_first, search_last, changes, last_title, end_search, endings in gathered:
        chosen_start = choose_start(changes, start, candidates[-1] if candidates else None)
        chosen_end = choose_end(endings, last_title) if endings else None
        near_source_end = number == len(cards) and bool(
            end_search and index.duration - end_search[1] < 1
        )
        if near_source_end:
            tail_edge = max(
                (
                    edge for edge in endings
                    if index.duration - edge["seconds"] <= 0.75 and edge["dissolve_score"] >= 12
                ),
                key=lambda edge: edge["dissolve_score"], default=None,
            )
            if tail_edge and confirm_tail_arrival(source, index, studio, tail_edge):
                tail_edge["studio_match_score"] = 1.0
                tail_edge["studio_confirmed_from_source_frames"] = True
                chosen_end = tail_edge
        candidates.append({
            "id": f"stage-{number:02d}", "kind": "stage", "state": "needs_review",
            "title_card": [start, stop], "title": title,
            **visible_names(halves, start, stop, title or ""),
            "ocr_alternatives": [item[0] for item in texts.most_common(4)],
            "start_search_seconds": [search_first, search_last],
            "start_transition_candidates": changes,
            "last_persistent_title_seconds": last_title,
            "end_search_seconds": end_search,
            "end_transition_candidates": endings,
            "suggested_start_frame": chosen_start["frame"] if chosen_start else None,
            "suggested_end_frame": chosen_end["frame"] if chosen_end else None,
            "end_search_near_source_end": near_source_end,
        })
        emit(progress, "boundaries", "running", clip_id=candidates[-1]["id"],
             percent=round(79.0 + 18.0 * (number / max(1, len(cards))), 1),
             start_search_seconds=[search_first, search_last], end_search_seconds=end_search,
             stages_examined=number, total_stages=len(cards),
             partial_candidates=[{
                 "id": c["id"], "kind": c["kind"], "title": c.get("title"), "artist": c.get("artist"),
                 "suggested_start_frame": c["suggested_start_frame"], "suggested_end_frame": c["suggested_end_frame"],
             } for c in candidates if c.get("suggested_start_frame") is not None and c.get("suggested_end_frame") is not None])
    for stage, following in zip(candidates, candidates[1:]):
        window = stage["end_search_seconds"]
        next_start = following["suggested_start_frame"]
        if not window or next_start is None or stage["suggested_end_frame"] is None:
            continue
        search_stop = index.seconds(next_start) - 2
        if not 3 <= search_stop - window[1] <= 25:
            continue
        edges = stage["end_transition_candidates"]
        selected = next(edge for edge in edges if edge["frame"] == stage["suggested_end_frame"])
        if selected["sustained_change"] >= .30 or selected["studio_match_score"] >= .9 or selected["dissolve_score"] >= 12:
            continue
        # Look across the previous window boundary to include transitions
        # whose first changed frame lands just beyond it.
        later = ranked_changes(source, index, window[1] - 0.5, search_stop, count=12)
        for edge in later:
            second = edge["seconds"]
            edge["audio_quiet_db"] = quiet_db(envelope, second)
            edge["palette_change"] = palette_change(palettes, second)
            edge["sustained_change"] = sustained_change(palettes, second)
            edge["studio_scene_score"] = studio_scene_score(palettes, second)
            edge["studio_match_score"] = studio.arrival_score(frames, second)
        credible = [
            edge for edge in later
            if edge["seconds"] >= window[1] and edge["score"] >= 50
            and edge["sustained_change"] >= max(.32, selected["sustained_change"] + .08)
        ]
        if credible:
            late = max(credible, key=lambda edge: edge["sustained_change"])
            stage["suggested_end_frame"] = late["frame"]
            stage["end_boundary_evidence"] = "sustained_change_before_next_stage"
        existing_frames = {edge["frame"] for edge in edges}
        edges.extend(edge for edge in later if edge["frame"] not in existing_frames)
        window[1] = search_stop
    encore = identify_ending(
        frames, work, cards[-1][0], index.duration, candidates[-1]["title"], ocr,
    ) if cards else None
    if encore:
        second, title = encore
        starts = ranked_changes(source, index, second - 2, second + 3, include_dissolves=False)
        end = min(index.duration, second + 70)
        endings = ranked_changes(
            source, index, max(second + 8, end - 22), end, include_dissolves=False,
        )
        encore_names = [text.strip() for text in title.split(" / ")]
        ending = {
            "id": "encore-01", "kind": "encore", "state": "needs_review",
            "winner_overlay_seconds": second, "title": title,
            "start_transition_candidates": starts, "end_transition_candidates": endings,
            "suggested_start_frame": starts[0]["frame"] if starts else None,
            "suggested_end_frame": endings[0]["frame"] if endings else None,
        }
        if len(encore_names) == 2:
            ending.update(artist=encore_names[1], filename_label=f"{encore_names[0]} (Encore)")
        award = identify_award(source, index, frames, work, candidates[-1], ending, ocr, speech_model)
        if award:
            candidates.append(award)
        candidates.append(ending)
    emit(progress, "boundaries", "finished", candidates=len(candidates))
    return {
        "schema": "autocut.music-bank-detections.v1", "source": index.media,
        "duration": index.duration, "frame_count": len(index.pts), "candidates": candidates,
        "supported_kinds": ["stage", "award", "encore"],
        "ocr_enabled": True,
        "audio_evidence_enabled": bool(envelope.size),
    }
