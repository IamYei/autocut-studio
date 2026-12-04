"""Program-agnostic multi-modal show detector with fast GPU keyframe scan and title OCR.

Supports weekly Korean/Japanese/global music shows (MBC Show! Music Core, M Countdown,
Show Champion, The Show, KBS Music Bank, SBS Inkigayo), year-end gayo festivals,
award ceremonies, concerts, and generic multi-segment recordings.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .audio import classify_sound, read_envelope, resolve_audio_backend
from .media import FrameIndex, MediaError, active_hardware_decoder_label, bounded_input
from .media import hardware_accel_input_args
from .ocr import OCR
from .progress import Progress, emit
from .scene_model import FastSceneClassifier, load_scene_classifier

PROGRAM_PRESETS: dict[str, dict[str, Any]] = {
    "auto": {
        "label": "Auto Detect",
        "supported_kinds": ["stage", "mc", "interview", "award", "encore", "vcr", "ad", "other"],
        "min_stage_seconds": 35.0,
        "min_mc_seconds": 12.0,
    },
    "inkigayo": {
        "label": "SBS Inkigayo",
        "supported_kinds": ["stage", "mc", "award", "encore", "vcr", "ad"],
        "min_stage_seconds": 45.0,
        "min_mc_seconds": 12.0,
    },
    "music-bank": {
        "label": "KBS2 Music Bank",
        "supported_kinds": ["stage", "award", "encore"],
        "min_stage_seconds": 45.0,
        "min_mc_seconds": 12.0,
    },
    "weekly-music": {
        "label": "Weekly Music Show (Universal)",
        "supported_kinds": ["stage", "mc", "interview", "award", "encore", "vcr", "ad"],
        "min_stage_seconds": 40.0,
        "min_mc_seconds": 12.0,
    },
    "gayo-festival": {
        "label": "Year-End Gayo Festival",
        "supported_kinds": ["stage", "mc", "vcr", "ad", "encore", "other"],
        "min_stage_seconds": 45.0,
        "min_mc_seconds": 15.0,
    },
    "award-show": {
        "label": "Award Ceremony (MAMA / MMA / GDA)",
        "supported_kinds": ["stage", "award", "mc", "vcr", "red_carpet", "encore", "ad"],
        "min_stage_seconds": 40.0,
        "min_mc_seconds": 15.0,
    },
    "concert-festival": {
        "label": "Concert / Music Festival",
        "supported_kinds": ["stage", "mc", "vcr", "encore", "other"],
        "min_stage_seconds": 30.0,
        "min_mc_seconds": 10.0,
    },
    "generic": {
        "label": "Generic Multi-Segment Video",
        "supported_kinds": ["stage", "mc", "interview", "vcr", "ad", "other"],
        "min_stage_seconds": 8.0,
        "min_mc_seconds": 4.0,
    },
}

# Broadcast watermarks, ratings, voting banners & channel bugs to ignore in OCR title cards
_OCR_NOISE_EXACT = {
    "mbc", "uhd", "live", "sbs", "kbs", "kbs2", "mnet", "jtbc", "tvn", "ubc", "hd", "4k", "8k",
    "show", "all", "12", "15", "19", "쇼", "음악중심", "쇼음악중심", "인기가요", "뮤직뱅크", "엠카운트다운",
    "더쇼", "쇼챔피언", "생방송", "본방송", "실시간", "문자투표", "앱투표", "투표", "순위", "후보",
    "1위", "mc", "vcr", "comeback", "hot debut", "good bye", "encore",
}
_OCR_NOISE_PATTERNS = re.compile(
    r"(?:생방송\s*앱\s*투표|실시간\s*앱\s*투표|문자\s*투표|ubc\s*sbs|mbc\s*uhd|kbs\s*2?tv|^\d[\d:.,/% ]*$)",
    re.IGNORECASE,
)
_LEADING_SHOW_PREFIX = re.compile(
    r"^(?:(?:쇼!?\s*)?음\s*중|쇼!?\s*음악중심|인기가요|뮤직뱅크|엠카운트다운|쇼챔피언|더쇼|SHOW!?\s*)\s*",
    re.IGNORECASE,
)
_LEADING_OCR_GARBAGE = re.compile(r"^(?:유[⑥6]|E[o0]주|[①-⑳◉◎○●]+\s*)+")


def _clean_ocr_text(raw: str) -> str:
    text = " ".join((raw or "").strip().split())
    if not text:
        return ""
    text = _LEADING_OCR_GARBAGE.sub("", text).strip()
    text = _LEADING_SHOW_PREFIX.sub("", text).strip()
    text = text.strip("•·|/-—–[]()<>◉◎○● ")
    return text


def _is_broadcast_noise(text: str) -> bool:
    if not text or len(text) < 2:
        return True
    compact = re.sub(r"[\W_]+", "", text).casefold()
    if not compact or compact in _OCR_NOISE_EXACT:
        return True
    if _OCR_NOISE_PATTERNS.search(text):
        return True
    if compact.isdigit():
        return True
    # Pure repetition / OCR logo glyph noise like "TIII3E", "lll11", "AAAA"
    if len(set(compact)) <= 2 and len(compact) >= 3:
        return True
    if re.search(r"([a-z0-9])\1\1", compact) and any(ch.isdigit() for ch in compact):
        return True
    return False


def _merge_intervals(intervals: list[tuple[float, float]], max_gap: float) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _split_long_music_span(
    span: tuple[float, float],
    scores: np.ndarray,
    *,
    min_stage_seconds: float,
    max_single_stage: float = 270.0,
) -> list[tuple[float, float]]:
    """Split over-long music blocks (>4.5 min) into distinct songs using applause/speech dips."""
    start, end = span
    if end - start <= max_single_stage or scores.size == 0:
        return [span]

    times = scores[:, 0]
    music = np.maximum(scores[:, 1], scores[:, 3])
    speech = scores[:, 2]
    applause = scores[:, 4]

    # Smooth over ~2.5s window and look for valleys where music drops or applause/speech rises
    boundary_score = music - 0.65 * speech - 0.55 * applause
    mask = (times >= start + min_stage_seconds) & (times <= end - min_stage_seconds)
    cand_idxs = np.flatnonzero(mask)
    if cand_idxs.size == 0:
        return [span]

    splits: list[float] = []
    # Pick lowest valley within chunks separated by >= min_stage_seconds * 1.4 (~55-90s+)
    min_sep = max(95.0, min_stage_seconds * 2.0)
    sorted_idxs = sorted(cand_idxs, key=lambda idx: float(boundary_score[idx]))
    for idx in sorted_idxs:
        t = float(times[idx])
        if float(boundary_score[idx]) > 0.35 and end - start < 480.0:
            break
        if any(abs(t - prev) < min_sep for prev in splits):
            continue
        if (t - start) < min_stage_seconds or (end - t) < min_stage_seconds:
            continue
        splits.append(t)

    if not splits:
        return [span]
    splits.sort()
    pts = [start, *splits, end]
    out = [(a, b) for a, b in zip(pts, pts[1:]) if b - a >= min_stage_seconds]
    return out or [span]


def _audio_windows_from_scores(
    scores: np.ndarray,
    *,
    min_stage_seconds: float,
    min_mc_seconds: float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]]]:
    """Segment timeline into music, speech, and applause intervals from classifier rows."""
    if scores.size == 0:
        return [], [], []
    times = scores[:, 0]
    music = np.maximum(scores[:, 1], scores[:, 3])
    speech = scores[:, 2]
    applause = scores[:, 4]

    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
    music_spans: list[tuple[float, float]] = []
    speech_spans: list[tuple[float, float]] = []
    applause_spans: list[tuple[float, float]] = []

    for mask, target, merge_gap, min_dur in (
        ((music >= 0.40) & (music >= speech - 0.08) & (speech < 0.48), music_spans, 3.0, min_stage_seconds),
        ((speech >= 0.40) & (music < 0.32), speech_spans, 3.5, min_mc_seconds),
        ((applause >= 0.35), applause_spans, 2.5, 1.5),
    ):
        raw: list[tuple[float, float]] = []
        run_start: float | None = None
        for idx, flag in enumerate(mask):
            if flag and run_start is None:
                run_start = max(0.0, float(times[idx]) - dt / 2.0)
            elif not flag and run_start is not None:
                raw.append((run_start, float(times[idx - 1]) + dt / 2.0))
                run_start = None
        if run_start is not None:
            raw.append((run_start, float(times[-1]) + dt / 2.0))
        for s, e in _merge_intervals(raw, merge_gap):
            if e - s >= min_dur:
                target.append((s, e))

    # Split back-to-back stages that did not dip long enough to trigger merge_gap
    split_music: list[tuple[float, float]] = []
    for sp in music_spans:
        split_music.extend(_split_long_music_span(sp, scores, min_stage_seconds=min_stage_seconds))
    music_spans = split_music

    return music_spans, speech_spans, applause_spans


def _audio_windows_from_rms(
    rms: np.ndarray,
    duration: float,
    *,
    min_stage_seconds: float,
) -> list[tuple[float, float]]:
    """Fast fallback segmentation when audio classifier models are unavailable or clip is short."""
    if rms.size == 0 or duration <= 0:
        return []
    threshold = max(float(np.percentile(rms, 35)) * 1.15, float(np.median(rms)) * 0.45, 50.0)
    active = rms >= threshold
    raw: list[tuple[float, float]] = []
    start_idx: int | None = None
    for idx, flag in enumerate(active):
        if flag and start_idx is None:
            start_idx = idx
        elif not flag and start_idx is not None:
            raw.append((start_idx * 0.1, idx * 0.1))
            start_idx = None
    if start_idx is not None:
        raw.append((start_idx * 0.1, min(duration, len(rms) * 0.1)))
    merged = _merge_intervals(raw, max_gap=2.0)
    min_len = min(min_stage_seconds, max(2.0, duration * 0.25))
    return [(s, e) for s, e in merged if e - s >= min_len]


def _extract_keyframes_stream(
    source: Path,
    index: FrameIndex,
    workspace: Path,
    *,
    width: int = 960,
    progress: Progress | None = None,
    pct_start: float = 42.0,
    pct_end: float = 64.0,
) -> dict[int, Path]:
    """Single-pass hardware-accelerated keyframe sampler (10x faster than N separate ffmpeg seeks)."""
    kf_dir = workspace / "universal-keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, float(index.duration))
    step_sec = 4 if duration >= 1200 else (2 if duration >= 180 else 1)

    meta_marker = kf_dir / ".done.txt"
    existing = sorted(kf_dir.glob("kf_*.jpg"))
    if meta_marker.is_file() and existing and meta_marker.read_text(encoding="utf-8") == f"{step_sec}:{int(duration)}":
        out_map = {int(p.stem.split("_")[1]) * step_sec: p for p in existing if "_" in p.stem}
        emit(progress, "proxy", "running", percent=pct_end, keyframes_decoded=len(out_map),
             preview_frame_path=str(existing[-1]), accel=active_hardware_decoder_label(index.video))
        return out_map

    for old in existing:
        old.unlink(missing_ok=True)

    hw_args = hardware_accel_input_args(index.video)
    accel_label = active_hardware_decoder_label(index.video)
    vidx = index.video["index"]
    pattern = str(kf_dir / "kf_%06d.jpg")

    def run_stream(extra_in: list[str], use_nokey: bool) -> None:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-progress", "pipe:1",
            *extra_in, *(["-skip_frame", "nokey"] if use_nokey else []),
            "-threads", "2", "-i", str(source),
            "-map", f"0:{vidx}", "-an", "-sn",
            "-vf", f"setpts=PTS-STARTPTS,fps=1/{step_sec},scale=w='min({width},iw)':h=-2",
            "-q:v", "4", "-threads:v", "2", "-start_number", "0", "-y", pattern,
        ]
        last_emit = monotonic()
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                    raw = line.split("=", 1)[1].strip()
                    if raw.isdigit():
                        sec = int(raw) / 1_000_000.0
                        now = monotonic()
                        if progress is not None and now - last_emit >= 0.45:
                            last_emit = now
                            ratio = min(1.0, max(0.0, sec / duration))
                            pct = pct_start + (pct_end - pct_start) * ratio
                            kfs = sorted(kf_dir.glob("kf_*.jpg"))
                            emit(
                                progress, "proxy", "running", percent=round(pct, 1),
                                keyframes_decoded=len(kfs),
                                preview_frame_path=str(kfs[-1]) if kfs else None,
                                accel=accel_label,
                            )
            stderr = proc.stderr.read() if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd, output="", stderr=stderr)

    try:
        run_stream(hw_args, use_nokey=True)
    except subprocess.CalledProcessError:
        for old in kf_dir.glob("kf_*.jpg"):
            old.unlink(missing_ok=True)
        accel_label = "CPU"
        run_stream([], use_nokey=True)

    frames = sorted(kf_dir.glob("kf_*.jpg"))
    if not frames:
        # Very short or intra-free clip fallback: sample without -skip_frame nokey
        run_stream(hw_args, use_nokey=False)
        frames = sorted(kf_dir.glob("kf_*.jpg"))

    out_map = {int(p.stem.split("_")[1]) * step_sec: p for p in frames if "_" in p.stem}
    if out_map:
        meta_marker.write_text(f"{step_sec}:{int(duration)}", encoding="utf-8")
        emit(progress, "proxy", "running", percent=pct_end, keyframes_decoded=len(out_map),
             preview_frame_path=str(frames[-1]), accel=accel_label)
    return out_map


def _lower_third_edge_score(path: Path) -> float:
    """Fast heuristic for lower-third OR top-left broadcast title card graphics."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return 0.0
    h, w = img.shape
    lower_roi = img[int(h * 0.66):int(h * 0.94), int(w * 0.06):int(w * 0.94)]
    top_left_roi = img[int(h * 0.02):int(h * 0.25), int(w * 0.02):int(w * 0.46)]
    e_low = float(np.mean(cv2.Canny(lower_roi, 70, 170) > 0)) if lower_roi.size else 0.0
    e_tl = float(np.mean(cv2.Canny(top_left_roi, 70, 170) > 0)) if top_left_roi.size else 0.0
    return max(e_low, e_tl)


def _extract_title_crops(
    frames_by_sec: dict[int, Path],
    candidate_secs: list[int],
    workspace: Path,
) -> tuple[list[dict], dict[int, str]]:
    """Create 2x upscaled top-left (Music Core/Mnet) and lower-third (Inkigayo/Music Bank) OCR crops."""
    crop_dir = workspace / "universal-ocr-crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict] = []
    job_to_region: dict[int, str] = {}
    job_id = 0

    for sec in candidate_secs:
        img_path = frames_by_sec.get(sec)
        if img_path is None or not img_path.is_file():
            continue
        with Image.open(img_path) as img:
            w, h = img.size
            if w < 120 or h < 80:
                continue
            regions = (
                ("top_left", (0, 0, int(w * 0.48), int(h * 0.26))),
                ("lower_third", (int(w * 0.04), int(h * 0.66), int(w * 0.96), int(h * 0.94))),
            )
            for region_name, box in regions:
                crop = img.crop(box)
                up = crop.resize((max(64, crop.width * 2), max(32, crop.height * 2)), Image.Resampling.LANCZOS)
                out_crop = crop_dir / f"s{sec:06d}_{region_name}.png"
                up.save(out_crop)
                jobs.append({"id": job_id, "sec": sec, "region": region_name, "path": str(out_crop)})
                job_to_region[job_id] = f"{sec}:{region_name}"
                job_id += 1
    return jobs, job_to_region


def _parse_ocr_title_artist(lines: list[dict]) -> tuple[str | None, str | None]:
    """Parse artist and song title from K-pop top-left badges or lower-third cards, filtering channel noise."""
    cleaned: list[tuple[str, float, float]] = []
    for line in lines:
        raw = line.get("text") or ""
        conf = float(line.get("confidence", 1.0))
        if conf < 0.22:
            continue
        text = _clean_ocr_text(raw)
        if _is_broadcast_noise(text):
            continue
        cleaned.append((text, float(line.get("y", 0.5)), conf))

    if not cleaned:
        return None, None

    # Sort top-to-bottom (higher y in Vision normalized coords = higher on screen; normalize fallback)
    cleaned.sort(key=lambda item: (-item[1], -item[2]))
    texts: list[str] = []
    seen = set()
    for text, _, _ in cleaned:
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            texts.append(text)

    first = texts[0]
    for sep in (" - ", " — ", " – ", " | ", " / "):
        if sep in first:
            left, right = [part.strip() for part in first.split(sep, 1)]
            if left and right and not _is_broadcast_noise(left) and not _is_broadcast_noise(right):
                return left, right

    if len(texts) >= 2:
        top_line, second_line = texts[0], texts[1]
        # Top-left Music Core / lower-third title badges typically stack Song Title above Artist
        return second_line, top_line
    return None, first


def _refine_visual_boundary(
    source: Path,
    index: FrameIndex,
    approx_second: float,
    *,
    window: float = 1.8,
) -> tuple[int, str]:
    """Refine a coarse audio boundary to the strongest nearby visual cut frame."""
    center_frame = index.frame_at(max(0.0, min(index.duration, approx_second)))
    start_f = index.frame_at(max(0.0, approx_second - window))
    end_f = min(len(index.pts), index.frame_at(min(index.duration, approx_second + window)) + 1)
    if end_f - start_f <= 2:
        return center_frame, "audio_anchor"

    hw_args = hardware_accel_input_args(index.video)
    base_cmd = [
        "ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
        *hw_args, "-threads", "2",
        *bounded_input(source, index, start_f, end_f, preroll=1.5),
        "-map", f"0:{index.video['index']}", "-an",
        "-vf", f"settb={index.time_base},trim=start_pts={index.timestamp(start_f)}:end_pts={index.timestamp(end_f)},scale=96:54,format=gray",
        "-fps_mode", "passthrough", "-threads:v", "1", "-f", "rawvideo", "-",
    ]
    try:
        raw = subprocess.check_output(base_cmd)
    except subprocess.CalledProcessError:
        try:
            fallback_cmd = [
                "ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-threads", "2",
                *bounded_input(source, index, start_f, end_f, preroll=1.5),
                "-map", f"0:{index.video['index']}", "-an",
                "-vf", f"settb={index.time_base},trim=start_pts={index.timestamp(start_f)}:end_pts={index.timestamp(end_f)},scale=96:54,format=gray",
                "-fps_mode", "passthrough", "-threads:v", "1", "-f", "rawvideo", "-",
            ]
            raw = subprocess.check_output(fallback_cmd)
        except subprocess.CalledProcessError:
            return center_frame, "audio_anchor"

    frame_bytes = 96 * 54
    n_frames = len(raw) // frame_bytes
    if n_frames < 3:
        return center_frame, "audio_anchor"
    arr = np.frombuffer(raw[:n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, frame_bytes).astype(np.float32)
    diffs = np.mean(np.abs(np.diff(arr, axis=0)), axis=1)
    means = np.mean(arr, axis=1)
    black_idxs = np.flatnonzero(means < 14.0)
    if black_idxs.size > 0:
        best_local = int(black_idxs[len(black_idxs) // 2])
        return min(len(index.pts), start_f + best_local), "black_transition"
    peak = int(np.argmax(diffs))
    if float(diffs[peak]) >= 18.0:
        return min(len(index.pts), start_f + peak + 1), "visual_shot_cut"
    return center_frame, "audio_anchor"


def analyze_universal(
    source: Path,
    index: FrameIndex,
    workspace: Path,
    *,
    preset: str = "weekly-music",
    ocr: OCR | None = None,
    vision_backend: str = "auto",
    audio_backend: str = "auto",
    progress: Progress | None = None,
) -> dict:
    """Analyze any K-pop broadcast, festival, award show, or generic recording with GPU keyframes & OCR."""
    if preset not in PROGRAM_PRESETS:
        raise MediaError(f"Unknown program preset: {preset!r}")
    cfg = PROGRAM_PRESETS[preset]
    min_stage = float(cfg["min_stage_seconds"])
    min_mc = float(cfg["min_mc_seconds"])
    warnings: list[str] = []

    # 1. Audio pass (Apple SoundAnalysis / YAMNet / RMS)
    music_spans: list[tuple[float, float]] = []
    speech_spans: list[tuple[float, float]] = []
    applause_spans: list[tuple[float, float]] = []
    resolved_audio = "rms-fallback"
    accel_label = active_hardware_decoder_label(index.video)

    if index.audio:
        try:
            resolved_audio = resolve_audio_backend(audio_backend)
            emit(progress, "audio", "started", backend=resolved_audio, preset=preset, percent=16.0, accel=accel_label)
            scores = classify_sound(source, index, workspace, backend=resolved_audio)
            music_spans, speech_spans, applause_spans = _audio_windows_from_scores(
                scores, min_stage_seconds=min_stage, min_mc_seconds=min_mc,
            )
            preview_cands = [
                {
                    "id": f"stage-{i:02d}", "kind": "stage", "title": None, "artist": None,
                    "suggested_start_frame": index.frame_at(s),
                    "suggested_end_frame": min(len(index.pts), max(index.frame_at(s) + 1, index.frame_at(e))),
                }
                for i, (s, e) in enumerate(music_spans, 1)
            ]
            emit(
                progress, "audio", "finished", backend=resolved_audio, percent=40.0, accel=accel_label,
                music_windows_seconds=[[round(s, 2), round(e, 2)] for s, e in music_spans],
                speech_windows_seconds=[[round(s, 2), round(e, 2)] for s, e in speech_spans],
                partial_candidates=preview_cands,
            )
        except Exception as exc:
            warnings.append(f"Audio classifier fallback ({exc}); using RMS energy envelope.")
            rms = read_envelope(source, index, workspace)
            music_spans = _audio_windows_from_rms(rms, index.duration, min_stage_seconds=min_stage)
            preview_cands = [
                {
                    "id": f"stage-{i:02d}", "kind": "stage", "title": None, "artist": None,
                    "suggested_start_frame": index.frame_at(s),
                    "suggested_end_frame": min(len(index.pts), max(index.frame_at(s) + 1, index.frame_at(e))),
                }
                for i, (s, e) in enumerate(music_spans, 1)
            ]
            emit(
                progress, "audio", "finished", backend="rms-fallback", percent=40.0, accel=accel_label,
                music_windows_seconds=[[round(s, 2), round(e, 2)] for s, e in music_spans],
                partial_candidates=preview_cands,
            )
    else:
        warnings.append("Source has no audio track; falling back to single visual range.")
        if index.duration > 0:
            music_spans = [(0.0, index.duration)]

    # 2. Single-pass GPU keyframe extraction across source (fast + live preview frames)
    emit(progress, "proxy", "started", percent=42.0, accel=accel_label)
    kf_map = _extract_keyframes_stream(
        source, index, workspace, progress=progress, pct_start=42.0, pct_end=64.0,
    )
    sorted_kf_secs = sorted(kf_map.keys())
    extracted: dict[int, Path] = {}
    sample_targets: list[float] = []
    for s, e in music_spans:
        dur = e - s
        for offset in (min(5.0, dur * 0.08), min(12.0, dur * 0.16), min(22.0, dur * 0.28), min(38.0, dur * 0.45), dur * 0.65):
            sample_targets.append(s + offset)
    for s, e in speech_spans:
        sample_targets.append((s + e) / 2.0)

    if sorted_kf_secs:
        for t in sample_targets:
            nearest = min(sorted_kf_secs, key=lambda k: abs(k - t))
            extracted[nearest] = kf_map[nearest]

    emit(progress, "title_scan", "started", percent=65.0, total_frames=len(extracted),
         keyframes_decoded=len(kf_map), accel=accel_label)

    scene_model: FastSceneClassifier | None = load_scene_classifier(vision_backend)
    scene_predictions: dict[str, dict] = {}
    if scene_model is not None and extracted:
        preds = scene_model.predict_images(list(extracted.values()))
        scene_predictions = {item["path"]: item for item in preds}
        accel_label = f"{accel_label} · {scene_model.info.get('selected_backend', 'cpu').upper()}"

    # Pick strongest title-card keyframes per stage and submit Top-Left + Lower-Third crops to OCR
    stage_sample_secs: dict[str, list[int]] = {}
    all_ocr_secs: set[int] = set()
    title_hits = []
    for idx, (s, e) in enumerate(music_spans, 1):
        cid = f"stage-{idx:02d}"
        window_secs = sorted(
            sec for sec in kf_map
            if (s <= sec <= min(e, s + 55.0)) or (abs(sec - (s + (e - s) * 0.15)) <= 12.0)
        )
        if not window_secs and sorted_kf_secs:
            window_secs = [min(sorted_kf_secs, key=lambda k: abs(k - (s + min(12.0, (e - s) * 0.25))))]
        ranked = sorted(
            window_secs,
            key=lambda sec: _lower_third_edge_score(kf_map[sec]) + (
                0.25 if scene_predictions.get(str(kf_map[sec]), {}).get("label") == "title_card" else 0.0
            ),
            reverse=True,
        )[:3]
        stage_sample_secs[cid] = ranked
        all_ocr_secs.update(ranked)
        if ranked:
            title_hits.append({"seconds": ranked[0], "score": round(_lower_third_edge_score(kf_map[ranked[0]]), 4), "clip_id": cid})

    emit(progress, "title_scan", "finished", percent=70.0, accel=accel_label,
         processed_frames=len(extracted), keyframes_decoded=len(kf_map), hits=title_hits)

    # Run batched integer-keyed OCR on Top-Left + Lower-Third crops
    ocr_by_sec_region: dict[tuple[int, str], list[dict]] = {}
    total_ocr_lines = 0
    if ocr is not None and all_ocr_secs:
        ocr_jobs, _ = _extract_title_crops(kf_map, sorted(all_ocr_secs), workspace)
        emit(progress, "ocr", "started", submitted=len(ocr_jobs), percent=71.0)
        try:
            raw_ocr = ocr.read(ocr_jobs, allow_partial=True, timeout=60)
            for job in ocr_jobs:
                lines = raw_ocr.get(job["id"], [])
                if lines:
                    ocr_by_sec_region[(job["sec"], job["region"])] = lines
                    total_ocr_lines += len(lines)
            latest_line = ""
            for lines in reversed(list(ocr_by_sec_region.values())):
                for ln in lines:
                    txt = _clean_ocr_text(ln.get("text", ""))
                    if not _is_broadcast_noise(txt):
                        latest_line = txt
                        break
                if latest_line:
                    break
            emit(progress, "ocr", "finished", submitted=len(ocr_jobs), reads=len(raw_ocr),
                 ocr_lines_read=total_ocr_lines, latest_ocr_text=latest_line, percent=80.0)
        except Exception as exc:
            warnings.append(f"OCR partial skip: {exc}")
            emit(progress, "ocr", "finished", submitted=len(ocr_jobs), reads=0, percent=80.0)

    # Resolve best consensus (artist, title) for each stage across sampled keyframes & both regions
    stage_identities: dict[str, tuple[str | None, str | None, list[dict]]] = {}
    for cid, secs in stage_sample_secs.items():
        votes: Counter[tuple[str | None, str | None]] = Counter()
        collected_lines: list[dict] = []
        for sec in secs:
            for region_name in ("top_left", "lower_third"):
                lines = ocr_by_sec_region.get((sec, region_name), [])
                if not lines:
                    continue
                collected_lines.extend(lines)
                artist, title = _parse_ocr_title_artist(lines)
                if title or artist:
                    votes[(artist, title)] += 2 if (artist and title) else 1
        if votes:
            best_artist, best_title = votes.most_common(1)[0][0]
            stage_identities[cid] = (best_artist, best_title, collected_lines)
        else:
            stage_identities[cid] = (None, None, [])

    # 3. Refine boundaries to exact source frames & stream real titled segments live
    candidates: list[dict] = []
    frame_count = len(index.pts)
    total_stages = max(1, len(music_spans))
    emit(progress, "boundaries", "started", count=len(music_spans) + len(speech_spans), percent=81.0)

    def refine_pair(pair: tuple[int, tuple[float, float]]) -> tuple[int, tuple[float, float], int, str, int, str]:
        idx_num, (s_val, e_val) = pair
        sf, sev = _refine_visual_boundary(source, index, s_val, window=min(1.8, (e_val - s_val) * 0.15))
        ef, eev = _refine_visual_boundary(source, index, e_val, window=min(1.8, (e_val - s_val) * 0.15))
        return idx_num, (s_val, e_val), sf, sev, ef, eev

    with ThreadPoolExecutor(max_workers=2) as pool:
        refined_list = list(pool.map(refine_pair, enumerate(music_spans, 1)))

    for idx, (s, e), start_f, start_ev, end_f, end_ev in refined_list:
        cid = f"stage-{idx:02d}"
        if end_f <= start_f:
            start_f = index.frame_at(s)
            end_f = min(frame_count, max(start_f + 1, index.frame_at(e)))

        artist, title, ocr_lines = stage_identities.get(cid, (None, None, []))
        source_ends = (index.duration - index.seconds(end_f)) <= 1.5
        kind = "stage"
        if (
            preset in {"weekly-music", "award-show"}
            and idx == len(music_spans)
            and len(music_spans) >= 2
            and any(abs(s - sp_e) <= 8.0 and (sp_e - sp_s) >= 25.0 for sp_s, sp_e in speech_spans)
            and s >= index.duration * 0.78
        ):
            kind = "encore"
            cid = "encore-01"

        candidates.append({
            "id": cid,
            "kind": kind,
            "artist": artist,
            "title": title,
            "suggested_start_frame": start_f,
            "suggested_end_frame": end_f,
            "start_seconds": round(index.seconds(start_f), 3),
            "end_seconds": round(index.seconds(end_f), 3),
            "source_ends_during_clip": source_ends,
            "evidence": {
                "audio_seconds": [round(s, 2), round(e, 2)],
                "start_evidence": start_ev,
                "end_evidence": end_ev,
                "ocr_lines": ocr_lines[:8],
            },
        })
        pct = 81.0 + 16.0 * (idx / total_stages)
        preview_sec = stage_sample_secs.get(f"stage-{idx:02d}", [None])[0]
        emit(progress, "boundaries", "running", percent=round(pct, 1),
             stages_examined=idx, total_stages=total_stages, clip_id=cid,
             ocr_lines_read=total_ocr_lines, keyframes_decoded=len(kf_map),
             latest_ocr_text=f"{artist} - {title}" if (artist and title) else (title or artist or ""),
             preview_frame_path=str(kf_map[preview_sec]) if preview_sec in kf_map else None,
             partial_candidates=[{
                 "id": c["id"], "kind": c["kind"], "title": c.get("title"), "artist": c.get("artist"),
                 "suggested_start_frame": c["suggested_start_frame"], "suggested_end_frame": c["suggested_end_frame"],
             } for c in candidates])

    # Add non-overlapping MC / Award speech blocks
    mc_idx = 0
    award_idx = 0
    for s, e in speech_spans:
        start_f = index.frame_at(s)
        end_f = min(frame_count, max(start_f + 1, index.frame_at(e)))
        if any(not (end_f <= c["suggested_start_frame"] or start_f >= c["suggested_end_frame"]) for c in candidates):
            continue
        mid_path = min(kf_map.items(), key=lambda kv: abs(kv[0] - (s + e) / 2.0))[1] if kf_map else None
        pred = scene_predictions.get(str(mid_path)) if mid_path else None
        is_award = (
            preset in {"weekly-music", "award-show"}
            and (
                (pred and pred["label"] == "award_board" and pred["confidence"] >= 0.6)
                or (s >= index.duration * 0.72 and (e - s) >= 35.0 and any(ap_s >= s and ap_s <= e for ap_s, _ in applause_spans))
            )
        )
        if is_award:
            award_idx += 1
            cid = f"award-{award_idx:02d}"
            kind = "award"
            label = "Award / Ranking Announcement"
        else:
            mc_idx += 1
            cid = f"mc-{mc_idx:02d}"
            kind = "mc"
            label = f"MC / Talk {mc_idx:02d}"
        candidates.append({
            "id": cid,
            "kind": kind,
            "title": label,
            "suggested_start_frame": start_f,
            "suggested_end_frame": end_f,
            "start_seconds": round(index.seconds(start_f), 3),
            "end_seconds": round(index.seconds(end_f), 3),
            "evidence": {
                "audio_seconds": [round(s, 2), round(e, 2)],
                "scene_prediction": pred,
            },
        })

    candidates.sort(key=lambda item: item["suggested_start_frame"])
    emit(progress, "boundaries", "finished", count=len(candidates), percent=98.0,
         keyframes_decoded=len(kf_map), ocr_lines_read=total_ocr_lines)

    return {
        "schema": "autocut.universal-detections.v1",
        "detector": f"universal:{preset}",
        "program_preset": preset,
        "source": index.media,
        "frame_count": frame_count,
        "duration_seconds": round(index.duration, 3),
        "supported_kinds": list(cfg["supported_kinds"]),
        "audio_backend": resolved_audio,
        "scene_model": scene_model.info if scene_model else None,
        "candidates": candidates,
        "warnings": warnings,
    }
