"""Program-agnostic multi-modal show detector with archetype presets.

Supports weekly music shows, year-end gayo festivals, award ceremonies,
concerts/music festivals, and generic long-form recordings without locking
detection to a single broadcaster's hardcoded coordinates.
"""

from __future__ import annotations

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .audio import classify_sound, read_envelope, resolve_audio_backend
from .media import FrameIndex, MediaError, active_hardware_decoder_label, bounded_input, ffmpeg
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
        ((music >= 0.35) & (music >= speech - 0.12), music_spans, 6.0, min_stage_seconds),
        ((speech >= 0.40) & (music < 0.30), speech_spans, 4.0, min_mc_seconds),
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


def _extract_candidate_frames(
    source: Path,
    index: FrameIndex,
    workspace: Path,
    seconds_list: list[float],
    *,
    width: int = 480,
    progress: Progress | None = None,
) -> dict[int, Path]:
    """Fast hardware-assisted sparse proxy extraction at requested integer seconds."""
    frames_dir = workspace / "universal-frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    extracted: dict[int, Path] = {}
    unique_secs = sorted({max(0, min(int(round(s)), max(0, int(index.duration) - 1))) for s in seconds_list})
    if not unique_secs:
        return extracted
    hw_args = hardware_accel_input_args(index.video)
    interlaced = index.video.get("field_order") in {"tt", "bb", "tb", "bt"}
    vidx = index.video["index"]
    total = len(unique_secs)

    def fetch_one(sec: int) -> tuple[int, Path | None]:
        out = frames_dir / f"{sec:06d}.jpg"
        if not out.is_file():
            filters = [f"scale=w='min({width},iw)':h=-2"]
            if interlaced:
                filters.insert(0, "yadif=mode=send_frame")
            seek = max(0.0, float(sec))
            try:
                ffmpeg(
                    *hw_args, "-threads", "2", "-ss", f"{seek:.3f}", "-i", str(source),
                    "-map", f"0:{vidx}", "-an", "-sn", "-frames:v", "1",
                    "-vf", ",".join(filters), "-q:v", "4", "-y", str(out),
                )
            except subprocess.CalledProcessError:
                try:
                    ffmpeg(
                        "-threads", "2", "-ss", f"{seek:.3f}", "-i", str(source),
                        "-map", f"0:{vidx}", "-an", "-sn", "-frames:v", "1",
                        "-vf", ",".join(filters), "-q:v", "4", "-y", str(out),
                    )
                except subprocess.CalledProcessError:
                    return sec, None
        return sec, (out if out.is_file() else None)

    done = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for sec, out in pool.map(fetch_one, unique_secs):
            done += 1
            if out is not None:
                extracted[sec] = out
            if progress is not None and (done % 4 == 0 or done == total):
                pct = 45.0 + 20.0 * (done / total)
                emit(progress, "title_scan", "running", percent=round(pct, 1),
                     processed_frames=done, total_frames=total)
    return extracted


def _lower_third_edge_score(path: Path) -> float:
    """Fast heuristic for lower-third title card / award graphic presence."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return 0.0
    h, w = img.shape
    roi = img[int(h * 0.68):int(h * 0.96), int(w * 0.06):int(w * 0.94)]
    edges = cv2.Canny(roi, 70, 170)
    return float(np.mean(edges > 0))


def _parse_ocr_title_artist(lines: list[dict]) -> tuple[str | None, str | None]:
    """Parse artist and song title from generic K-pop lower-third OCR lines."""
    clean = [
        line["text"].strip()
        for line in sorted(lines, key=lambda item: (-float(item.get("y", 0.5)), float(item.get("x", 0.0))))
        if line.get("text") and len(line["text"].strip()) >= 2 and float(line.get("confidence", 1.0)) >= 0.55
    ]
    if not clean:
        return None, None
    first = clean[0]
    for sep in (" - ", " — ", " – ", " | "):
        if sep in first:
            left, right = [part.strip() for part in first.split(sep, 1)]
            if left and right:
                return left, right
    if len(clean) >= 2:
        return clean[1], clean[0]
    return None, clean[0]


def _refine_visual_boundary(
    source: Path,
    index: FrameIndex,
    approx_second: float,
    *,
    window: float = 3.0,
) -> tuple[int, str]:
    """Refine a coarse audio boundary to the strongest nearby visual cut frame."""
    center_frame = index.frame_at(max(0.0, min(index.duration, approx_second)))
    start_f = index.frame_at(max(0.0, approx_second - window))
    end_f = min(len(index.pts), index.frame_at(min(index.duration, approx_second + window)) + 1)
    if end_f - start_f <= 2:
        return center_frame, "audio_anchor"

    # Fast hardware-assisted low-res grayscale stream for exact visual shot-cut detection.
    hw_args = hardware_accel_input_args(index.video)
    base_cmd = [
        "ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
        *hw_args, "-threads", "2",
        *bounded_input(source, index, start_f, end_f, preroll=2.0),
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
                *bounded_input(source, index, start_f, end_f, preroll=2.0),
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
    # Also detect black frames (mean luminance < 14).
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
    """Analyze any K-pop broadcast, festival, award show, or generic recording."""
    if preset not in PROGRAM_PRESETS:
        raise MediaError(f"Unknown program preset: {preset!r}")
    cfg = PROGRAM_PRESETS[preset]
    min_stage = float(cfg["min_stage_seconds"])
    min_mc = float(cfg["min_mc_seconds"])
    warnings: list[str] = []

    # 1. Audio pass (fast YAMNet / SoundAnalysis or RMS fallback)
    music_spans: list[tuple[float, float]] = []
    speech_spans: list[tuple[float, float]] = []
    applause_spans: list[tuple[float, float]] = []
    resolved_audio = "rms-fallback"

    accel_label = active_hardware_decoder_label(index.video)
    if index.audio:
        try:
            resolved_audio = resolve_audio_backend(audio_backend)
            emit(progress, "audio", "started", backend=resolved_audio, preset=preset, percent=18.0, accel=accel_label)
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
                progress, "audio", "finished", backend=resolved_audio, percent=44.0, accel=accel_label,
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
                progress, "audio", "finished", backend="rms-fallback", percent=44.0, accel=accel_label,
                music_windows_seconds=[[round(s, 2), round(e, 2)] for s, e in music_spans],
                partial_candidates=preview_cands,
            )
    else:
        warnings.append("Source has no audio track; falling back to single visual range.")
        if index.duration > 0:
            music_spans = [(0.0, index.duration)]

    # 2. Sparse visual sampling around candidate openings & midpoints
    sample_seconds: list[float] = []
    for s, e in music_spans:
        dur = e - s
        for offset in (min(4.0, dur * 0.1), min(10.0, dur * 0.2), min(18.0, dur * 0.35), dur * 0.5):
            sample_seconds.append(s + offset)
    for s, e in speech_spans:
        sample_seconds.append((s + e) / 2.0)

    emit(progress, "title_scan", "started", percent=45.0, total_frames=len(sample_seconds), accel=accel_label)
    extracted = _extract_candidate_frames(source, index, workspace, sample_seconds, progress=progress)
    scene_model: FastSceneClassifier | None = load_scene_classifier(vision_backend)
    scene_predictions: dict[str, dict] = {}
    if scene_model is not None and extracted:
        preds = scene_model.predict_images(list(extracted.values()))
        scene_predictions = {item["path"]: item for item in preds}
        accel_label = f"{accel_label} · {scene_model.info.get('selected_backend', 'cpu').upper()}"

    sampled_sorted = sorted(extracted.keys())
    title_hits = []
    ocr_jobs: list[dict] = []
    stage_ocr_map: dict[str, int] = {}

    # Pick strongest lower-third title frame per music candidate
    for idx, (s, e) in enumerate(music_spans, 1):
        cid = f"stage-{idx:02d}"
        best_sec = None
        best_score = -1.0
        for sec, img_path in extracted.items():
            if s <= sec <= min(e, s + 30.0):
                edge = _lower_third_edge_score(img_path)
                ml_boost = 0.0
                pred = scene_predictions.get(str(img_path))
                if pred and pred["label"] == "title_card":
                    ml_boost = pred["confidence"] * 0.25
                score = edge + ml_boost
                if score > best_score:
                    best_score = score
                    best_sec = sec
        if best_sec is not None:
            title_hits.append({"seconds": best_sec, "score": round(best_score, 4), "clip_id": cid})
            if ocr is not None and best_score >= 0.05:
                stage_ocr_map[cid] = best_sec
                ocr_jobs.append({"id": cid, "path": str(extracted[best_sec])})

    emit(
        progress, "title_scan", "finished", percent=66.0, accel=accel_label,
        processed_frames=len(sampled_sorted),
        sampled_seconds=sampled_sorted,
        hits=title_hits,
    )

    ocr_results: dict[str, list[dict]] = {}
    if ocr is not None and ocr_jobs:
        emit(progress, "ocr", "started", submitted=len(ocr_jobs), percent=68.0)
        try:
            ocr_results = ocr.read(ocr_jobs, allow_partial=True)
        except Exception as exc:
            warnings.append(f"OCR partial skip: {exc}")
        emit(progress, "ocr", "finished", submitted=len(ocr_jobs), reads=len(ocr_results), percent=76.0)

    # 3. Refine boundaries to exact source frames & build structured candidates
    candidates: list[dict] = []
    frame_count = len(index.pts)
    total_stages = max(1, len(music_spans))
    emit(progress, "boundaries", "started", count=len(music_spans) + len(speech_spans), percent=77.0)

    for idx, (s, e) in enumerate(music_spans, 1):
        cid = f"stage-{idx:02d}"
        start_f, start_ev = _refine_visual_boundary(source, index, s, window=min(3.0, (e - s) * 0.2))
        end_f, end_ev = _refine_visual_boundary(source, index, e, window=min(3.0, (e - s) * 0.2))
        if end_f <= start_f:
            start_f = index.frame_at(s)
            end_f = min(frame_count, max(start_f + 1, index.frame_at(e)))

        artist, title = _parse_ocr_title_artist(ocr_results.get(cid, []))
        source_ends = (index.duration - index.seconds(end_f)) <= 1.5
        kind = "stage"
        # Heuristic: final short/late stage right after a long speech/award block in weekly/award shows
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
                "ocr_second": stage_ocr_map.get(f"stage-{idx:02d}"),
                "ocr_lines": ocr_results.get(f"stage-{idx:02d}", []),
            },
        })
        pct = 77.0 + 18.0 * (idx / total_stages)
        emit(progress, "boundaries", "running", percent=round(pct, 1),
             stages_examined=idx, total_stages=total_stages, clip_id=cid,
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
        mid_sec = int(round((s + e) / 2.0))
        mid_path = extracted.get(mid_sec)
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
    emit(progress, "boundaries", "finished", count=len(candidates), percent=98.0)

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
