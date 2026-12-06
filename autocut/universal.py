"""Program-agnostic multi-modal broadcast detector with X-Ray visual-cliff alignment and logo-trimmed OCR.

Supports weekly K-pop music shows (MBC Show! Music Core, SBS Inkigayo, KBS2 Music Bank,
M Countdown, Show Champion, The Show), year-end gayo festivals, award ceremonies,
concerts, and generic recordings without hardcoding a single show's layout.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from time import monotonic
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .audio import classify_sound, read_envelope, resolve_audio_backend
from .boundary import detect_dissolve_peak, detect_scene_checked_blackout
from .faces import SFACE_MATCH_THRESHOLD, FaceModel, resolve_face_models
from .media import FrameIndex, MediaError, active_hardware_decoder_label, bounded_input
from .media import hardware_accel_input_args, write_json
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
        "supported_kinds": ["stage", "award", "encore", "mc", "vcr", "ad"],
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


@lru_cache(maxsize=1)
def _load_show_configs() -> dict[str, dict[str, Any]]:
    shows_dir = Path(__file__).resolve().parents[1] / "programs" / "shows"
    configs: dict[str, dict[str, Any]] = {}
    if shows_dir.is_dir():
        for path in sorted(shows_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict) and data.get("id"):
                    configs[str(data["id"])] = data
            except (OSError, ValueError):
                continue
    return configs


def resolve_preset_config(preset: str, source_name: str = "") -> dict[str, Any]:
    cfg = dict(PROGRAM_PRESETS.get(preset) or PROGRAM_PRESETS["weekly-music"])
    shows = _load_show_configs()
    if preset in shows:
        cfg.update(shows[preset])
    elif preset in {"auto", "weekly-music"} and source_name:
        lowered = source_name.casefold()
        for show_cfg in shows.values():
            if any(str(alias).casefold() in lowered for alias in show_cfg.get("aliases", [])):
                merged = dict(cfg)
                merged["show_profile"] = show_cfg
                merged["supported_kinds"] = list(show_cfg.get("supported_kinds") or cfg["supported_kinds"])
                if "ocr_regions" in show_cfg:
                    merged["ocr_regions"] = show_cfg["ocr_regions"]
                return merged
    return cfg

_OCR_NOISE_EXACT = {
    "mbc", "uhd", "live", "sbs", "kbs", "kbs2", "mnet", "jtbc", "tvn", "ubc", "hd", "4k", "8k",
    "show", "all", "12", "15", "19", "쇼", "음악중심", "쇼음악중심", "인기가요", "뮤직뱅크", "엠카운트다운",
    "더쇼", "쇼챔피언", "생방송", "본방송", "실시간", "문자투표", "앱투표", "투표", "순위", "후보",
    "1위", "mc", "vcr", "comeback", "hotdebut", "goodbye", "encore",
    "eoiu", "eotu", "eoeu", "si03", "siq3", "ue03", "ox", "oz", "ozks", "zas", "oㅈ",
    "musie", "music", "stac", "od", "you", "ht", "att", "batt", "cne", "stcu", "voh",
    "연출", "자막", "행정", "전기효과", "미술", "미술지원", "소도구", "조명", "음향", "촬영", "편집", "제작", "기획",
}
_OCR_NOISE_PATTERNS = re.compile(
    r"(?:생방송\s*앱\s*투표|실시간\s*앱\s*투표|문자\s*투표|ubc\s*sbs|mbc\s*uhd|kbs\s*2?tv|"
    r"간접.?가상광고|잠시\s*후\s*계속|다음\s*시간에|\d+월\s*\d+일\s*\(.?\)\s*방송|"
    r"작사\s*[•·|l]|작곡\s*[•·|l]|편곡\s*[•·|l]|미술지원|소도구|특수효과|카메라|"
    r"유료\s*\d+원|#\d{3,5}|^\d[\d:.,/% ]*$)",
    re.IGNORECASE,
)
_LEADING_SHOW_PREFIX = re.compile(
    r"^(?:(?:(?:쇼!?\s*)?음\s*중|쇼!?\s*음악중심|인기가요|뮤직뱅크|엠카운트다운|쇼챔피언|더쇼|SHOW!?\s*)\s*)+",
    re.IGNORECASE,
)
_LEADING_OCR_GARBAGE = re.compile(r"^(?:유[⑥6]|E[o0]주|[①-⑳◉◎○●@©®]+\s*|O[ㅈ즈xXzZ]\s+|@Z[sS]?\s+|®\s*Z\s+)+")
_VOTING_TICKER_PATTERN = re.compile(
    r"(?:생방송\s*앱\s*투표|실시간\s*앱\s*투표|문자\s*투표|1위\s*후보|투표\s*현황|앱\s*투표)",
    re.IGNORECASE,
)


def _clean_ocr_text(raw: str) -> str:
    text = " ".join((raw or "").strip().split())
    if not text:
        return ""
    text = _LEADING_OCR_GARBAGE.sub("", text).strip()
    text = _LEADING_SHOW_PREFIX.sub("", text).strip()
    # Strip edge punctuation, but NEVER eat closing ')' if '(' exists inside!
    text = text.strip("•·|/-—–<>◉◎○●\"'= ")
    while text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    if text.count("(") > text.count(")"):
        text = text + ")"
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
    if len(set(compact)) <= 2 and len(compact) >= 3:
        return True
    if re.search(r"([a-z0-9])\1\1", compact) and any(ch.isdigit() for ch in compact):
        return True
    if re.fullmatch(r"[oO0eE@xXzZsS]{2,5}", compact):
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
    singing = scores[:, 3]
    music = np.maximum(scores[:, 1], singing)
    speech = scores[:, 2]
    applause = scores[:, 4]

    boundary_score = music - 0.65 * speech - 0.55 * applause
    mask = (times >= start + min_stage_seconds) & (times <= end - min_stage_seconds)
    cand_idxs = np.flatnonzero(mask)
    if cand_idxs.size == 0:
        return [span]

    splits: list[float] = []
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
    singing = scores[:, 3]
    music = np.maximum(scores[:, 1], singing)
    speech = scores[:, 2]
    applause = scores[:, 4]

    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
    music_spans: list[tuple[float, float]] = []
    speech_spans: list[tuple[float, float]] = []
    applause_spans: list[tuple[float, float]] = []

    for mask, target, merge_gap, min_dur in (
        ((music >= 0.40) & (music >= speech - 0.08) & (speech < 0.48), music_spans, 3.0, min_stage_seconds),
        ((speech >= 0.28) & (speech >= music * 0.55) & (singing < 0.45), speech_spans, 4.0, min_mc_seconds),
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
    pct_start: float = 36.0,
    pct_end: float = 58.0,
) -> dict[int, Path]:
    """Single-pass hardware-scaled keyframe sampler across the source."""
    kf_dir = workspace / "universal-keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, float(index.duration))
    step_sec = 2 if duration >= 180 else 1

    meta_marker = kf_dir / ".done.txt"
    existing = sorted(kf_dir.glob("kf_*.jpg"))
    if meta_marker.is_file() and existing and meta_marker.read_text(encoding="utf-8") == f"{step_sec}:{int(duration)}":
        out_map = {int(p.stem.split("_")[1]) * step_sec: p for p in existing if "_" in p.stem}
        emit(progress, "proxy", "running", percent=pct_end, keyframes_decoded=len(out_map),
             preview_frame_path=str(existing[-1]), accel=active_hardware_decoder_label(index.video))
        return out_map

    for old in existing:
        old.unlink(missing_ok=True)

    video = index.video
    codec_name = str(video.get("codec_name") or "").lower()
    pix_fmt = str(video.get("pix_fmt") or "").lower()
    vidx = video["index"]
    pattern = str(kf_dir / "kf_%06d.jpg")
    accel_label = active_hardware_decoder_label(video)

    vt_scale_ok = (
        sys.platform == "darwin"
        and codec_name in {"h264", "hevc", "mpeg2video"}
        and pix_fmt in {"yuv420p", "yuv420p10le"}
    )

    def run_stream(extra_in: list[str], vf_expr: str, use_nokey: bool) -> None:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-progress", "pipe:1",
            *extra_in, *(["-skip_frame", "nokey"] if use_nokey else []),
            "-threads", "2", "-i", str(source),
            "-map", f"0:{vidx}", "-an", "-sn",
            "-vf", vf_expr, "-q:v", "4", "-threads:v", "2", "-start_number", "0", "-y", pattern,
        ]
        last_emit = monotonic()
        dec_count = 0
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                if line.startswith("frame="):
                    val = line.split("=", 1)[1].strip()
                    if val.isdigit():
                        dec_count = int(val)
                elif line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                    raw = line.split("=", 1)[1].strip()
                    if raw.isdigit():
                        sec = int(raw) / 1_000_000.0
                        now = monotonic()
                        if progress is not None and now - last_emit >= 0.45:
                            last_emit = now
                            ratio = min(1.0, max(0.0, sec / duration))
                            pct = pct_start + (pct_end - pct_start) * ratio
                            preview_p = kf_dir / f"kf_{max(0, dec_count - 1):06d}.jpg"
                            emit(
                                progress, "proxy", "running", percent=round(pct, 1),
                                keyframes_decoded=dec_count,
                                preview_frame_path=str(preview_p) if preview_p.is_file() else None,
                                accel=accel_label,
                            )
            stderr = proc.stderr.read() if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd, output="", stderr=stderr)

    sw_vf = f"setpts=PTS-STARTPTS,fps=1/{step_sec}:round=near,scale=w='min({width},iw)':h=-2"
    hw_args = hardware_accel_input_args(video)
    succeeded = False

    if vt_scale_ok:
        dl_fmt = "p010le" if pix_fmt == "yuv420p10le" else "nv12"
        src_w = int(video.get("width") or 1920)
        src_h = int(video.get("height") or 1080)
        scale_h = max(64, (round(min(width, src_w) * src_h / max(1, src_w)) // 2) * 2)
        scale_w = max(64, (min(width, src_w) // 2) * 2)
        vt_vf = f"setpts=PTS-STARTPTS,fps=1/{step_sec}:round=near,scale_vt={scale_w}:{scale_h},hwdownload,format={dl_fmt}"
        try:
            run_stream(["-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"], vt_vf, use_nokey=True)
            succeeded = True
        except subprocess.CalledProcessError:
            for old in kf_dir.glob("kf_*.jpg"):
                old.unlink(missing_ok=True)

    if not succeeded and hw_args:
        try:
            run_stream(hw_args, sw_vf, use_nokey=True)
            succeeded = True
        except subprocess.CalledProcessError:
            for old in kf_dir.glob("kf_*.jpg"):
                old.unlink(missing_ok=True)

    if not succeeded:
        accel_label = "CPU"
        run_stream([], sw_vf, use_nokey=True)

    frames = sorted(kf_dir.glob("kf_*.jpg"))
    if not frames:
        run_stream(hw_args, sw_vf, use_nokey=False)
        frames = sorted(kf_dir.glob("kf_*.jpg"))

    out_map = {int(p.stem.split("_")[1]) * step_sec: p for p in frames if "_" in p.stem}
    if out_map:
        meta_marker.write_text(f"{step_sec}:{int(duration)}", encoding="utf-8")
        emit(progress, "proxy", "running", percent=pct_end, keyframes_decoded=len(out_map),
             preview_frame_path=str(frames[-1]), accel=accel_label)
    return out_map


def _compute_visual_features(kf_map: dict[int, Path]) -> tuple[list[int], np.ndarray]:
    """Compute a compact 192-dim L2-normalized spatial HSV+Lab descriptor for every keyframe."""
    secs = sorted(kf_map.keys())
    feats = np.zeros((len(secs), 192), dtype=np.float32)

    def encode_one(item: tuple[int, int]) -> tuple[int, np.ndarray]:
        row_idx, sec = item
        img = cv2.imread(str(kf_map[sec]))
        if img is None or img.size == 0:
            return row_idx, np.zeros(192, dtype=np.float32)
        small = cv2.resize(img, (96, 54), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab).astype(np.float32)
        # 3x3 spatial grid means of HSV (27 dims) + Lab (27 dims) + 3x3 luminance std (9 dims) = 63 dims
        spatial: list[float] = []
        for gy in range(3):
            y0, y1 = gy * 18, (gy + 1) * 18
            for gx in range(3):
                x0, x1 = gx * 32, (gx + 1) * 32
                patch_hsv = hsv[y0:y1, x0:x1]
                patch_lab = lab[y0:y1, x0:x1]
                spatial.extend((patch_hsv.mean(axis=(0, 1)) / np.array([180.0, 255.0, 255.0])).tolist())
                spatial.extend((patch_lab.mean(axis=(0, 1)) / 255.0).tolist())
                spatial.append(float(patch_lab[:, :, 0].std() / 128.0))
        # Coarse 2D hue-saturation + luminance histogram = 129 dims (total 192 dims)
        hist_h = cv2.calcHist([hsv], [0], None, [48], [0, 180]).ravel()
        hist_h /= max(1.0, float(hist_h.sum()))
        hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256]).ravel()
        hist_s /= max(1.0, float(hist_s.sum()))
        hist_v = cv2.calcHist([hsv], [2], None, [32], [0, 256]).ravel()
        hist_v /= max(1.0, float(hist_v.sum()))
        edges = cv2.Canny(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 60, 160)
        edge_grid = [
            float(edges[gy * 18:(gy + 1) * 18, gx * 32:(gx + 1) * 32].mean() / 255.0)
            for gy in range(3) for gx in range(3)
        ]
        # Pad/slice to 192 dims cleanly
        vec = np.zeros(192, dtype=np.float32)
        raw = np.array([*spatial, *hist_h.tolist(), *hist_s.tolist(), *hist_v.tolist(), *edge_grid], dtype=np.float32)
        n = min(192, raw.size)
        vec[:n] = raw[:n]
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        return row_idx, vec

    with ThreadPoolExecutor(max_workers=4) as pool:
        for row_idx, vec in pool.map(encode_one, enumerate(secs)):
            feats[row_idx] = vec
    return secs, feats


def _parse_ocr_title_artist(lines: list[dict], *, reject_voting_context: bool = False) -> tuple[str | None, str | None]:
    """Parse artist and song title from K-pop top-left badges or lower-third cards, filtering voting/channel noise."""
    if reject_voting_context:
        joined_raw = " ".join((line.get("text") or "") for line in lines)
        if _VOTING_TICKER_PATTERN.search(joined_raw):
            return None, None

    cleaned: list[tuple[str, float, float]] = []
    for line in lines:
        raw = line.get("text") or ""
        conf = float(line.get("confidence", 1.0))
        if conf < 0.28:
            continue
        text = _clean_ocr_text(raw)
        if _is_broadcast_noise(text):
            continue
        cleaned.append((text, float(line.get("y", 0.5)), conf))

    if not cleaned:
        return None, None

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
        return texts[1], texts[0]
    return None, first


def _scan_title_cards(
    kf_map: dict[int, Path],
    workspace: Path,
    ocr: OCR | None,
    *,
    duration: float,
    progress: Progress | None = None,
    scores: np.ndarray | None = None,
    kf_feats: np.ndarray | None = None,
    ocr_regions: dict[str, list[float]] | None = None,
) -> dict[int, tuple[str | None, str | None, list[dict]]]:
    """Scan logo-trimmed top-left & lower-third title cards across keyframes with Sobel/scene gating & SHA256 cache."""
    if ocr is None or not kf_map:
        return {}

    secs_arr = sorted(kf_map.keys())
    sampled_secs = secs_arr
    crop_dir = workspace / "universal-ocr-crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    cache_path = workspace / "ocr-cache.json"
    ocr_cache: dict[str, list[dict]] = {}
    if cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                ocr_cache = loaded
        except (OSError, ValueError):
            ocr_cache = {}

    tl_box = (ocr_regions or {}).get("top_left", [0.025, 0.22, 0.115, 0.45])
    lt_box = (ocr_regions or {}).get("lower_third", [0.68, 0.92, 0.06, 0.72])
    scene_deltas = np.zeros(len(sampled_secs), dtype=np.float32)
    if kf_feats is not None and len(kf_feats) == len(sampled_secs) and len(kf_feats) > 1:
        scene_deltas[1:] = 1.0 - np.sum(kf_feats[1:] * kf_feats[:-1], axis=1)

    jobs: list[dict] = []
    job_meta: list[tuple[int, int, str, str]] = []  # (job_id, sec, region, sha256)
    alias_to_prev: dict[tuple[int, str], int] = {}
    cached_hits: list[tuple[int, str, list[dict]]] = []
    prev_sig: dict[str, tuple[int, np.ndarray]] = {}
    job_id = 0

    for idx_s, sec in enumerate(sampled_secs):
        img = cv2.imread(str(kf_map[sec]))
        if img is None or img.size == 0:
            continue
        h, w = img.shape[:2]
        if w < 120 or h < 80:
            continue

        # Gate quiet/unchanged frames when full audio+scene evidence is present
        scene_changed = scene_deltas[idx_s] >= 0.06 or idx_s == 0
        audio_active = True
        if scores is not None and scores.size > 0 and idx_s % 3 != 0:
            stimes = scores[:, 0]
            near = (stimes >= sec - 3.0) & (stimes <= sec + 3.0)
            if near.any():
                audio_active = float(np.maximum(scores[near, 1], np.maximum(scores[near, 2], scores[near, 3])).max()) >= 0.20
        if not audio_active and not scene_changed:
            continue

        regions = (
            ("top_left", img[int(h * tl_box[0]):int(h * tl_box[1]), int(w * tl_box[2]):int(w * tl_box[3])]),
            ("lower_third", img[int(h * lt_box[0]):int(h * lt_box[1]), int(w * lt_box[2]):int(w * lt_box[3])]),
        )
        for region_name, crop_bgr in regions:
            if crop_bgr.size == 0:
                continue
            gray_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            sig = cv2.resize(gray_crop, (48, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
            # Only submit when crop has meaningful text contrast and horizontal Sobel edge density
            if float(sig.std()) < 16.0:
                continue
            gx = cv2.Sobel(sig, cv2.CV_32F, 1, 0, ksize=3)
            if float(np.mean(np.abs(gx))) < 9.0:
                continue
            prev = prev_sig.get(region_name)
            if prev is not None and (sec - prev[0]) <= 16:
                diff = float(np.mean(np.abs(sig - prev[1])))
                if diff < 5.5:
                    alias_to_prev[(sec, region_name)] = prev[0]
                    continue
            prev_sig[region_name] = (sec, sig)
            up = cv2.resize(crop_bgr, (crop_bgr.shape[1] * 2, crop_bgr.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
            digest = hashlib.sha256(np.ascontiguousarray(up).tobytes()).hexdigest()[:24]
            if digest in ocr_cache:
                cached_hits.append((sec, region_name, ocr_cache[digest]))
                continue
            out_crop = crop_dir / f"s{sec:06d}_{region_name}.png"
            cv2.imwrite(str(out_crop), up)
            jobs.append({"id": job_id, "path": str(out_crop)})
            job_meta.append((job_id, sec, region_name, digest))
            job_id += 1

    emit(progress, "ocr", "started", submitted=len(jobs), cached=len(cached_hits), percent=62.0)
    raw_ocr: dict = {}
    if jobs:
        adaptive_timeout = max(90, min(300, int(round(max(1, len(jobs)) * 0.45)) + 30))
        try:
            raw_ocr = ocr.read(jobs, allow_partial=True, timeout=adaptive_timeout)
        except Exception:
            raw_ocr = {}

    per_sec_regions: dict[int, dict[str, list[dict]]] = {}
    total_lines = 0
    latest_text = ""
    cache_dirty = False
    for sec, region_name, lines in cached_hits:
        if lines:
            per_sec_regions.setdefault(sec, {})[region_name] = lines
            total_lines += len(lines)
    for jid, sec, region_name, digest in job_meta:
        lines = raw_ocr.get(jid, [])
        if lines or jid in raw_ocr:
            ocr_cache[digest] = lines
            cache_dirty = True
        if lines:
            per_sec_regions.setdefault(sec, {})[region_name] = lines
            total_lines += len(lines)
    if cache_dirty:
        try:
            write_json(cache_path, ocr_cache)
        except OSError:
            pass

    # Propagate per-region cached alias crops accurately without overwriting other regions
    for (sec, region_name), src_sec in alias_to_prev.items():
        src_lines = per_sec_regions.get(src_sec, {}).get(region_name)
        if src_lines and region_name not in per_sec_regions.get(sec, {}):
            per_sec_regions.setdefault(sec, {})[region_name] = src_lines

    parsed_by_sec: dict[int, tuple[str | None, str | None, list[dict]]] = {}
    for sec in sorted(per_sec_regions.keys()):
        reg_map = per_sec_regions[sec]
        best_pair: tuple[str | None, str | None] = (None, None)
        best_lines: list[dict] = []
        best_score = -1
        for region_name in ("top_left", "lower_third"):
            lines = reg_map.get(region_name, [])
            if not lines:
                continue
            art, tit = _parse_ocr_title_artist(lines, reject_voting_context=(region_name == "lower_third"))
            score = (2 if (art and tit) else (1 if (art or tit) else 0)) + (1 if region_name == "top_left" else 0)
            if score > best_score and (art or tit):
                best_score = score
                best_pair = (art, tit)
                best_lines = lines
        if best_pair[0] or best_pair[1]:
            parsed_by_sec[sec] = (best_pair[0], best_pair[1], best_lines)
            art, tit = best_pair
            latest_text = f"{art} - {tit}" if (art and tit) else (tit or art or "")

    emit(progress, "ocr", "finished", submitted=len(jobs), reads=len(raw_ocr),
         ocr_lines_read=total_lines, latest_ocr_text=latest_text, percent=76.0)
    return parsed_by_sec


def _norm_key(text: str | None) -> str:
    return re.sub(r"[\W_]+", "", (text or "").casefold())


def _same_song_or_artist(a: tuple[str | None, str | None], b: tuple[str | None, str | None]) -> bool:
    art_a, tit_a = _norm_key(a[0]), _norm_key(a[1])
    art_b, tit_b = _norm_key(b[0]), _norm_key(b[1])
    if art_a and art_a == tit_a:
        tit_a = ""
    if art_b and art_b == tit_b:
        tit_b = ""

    def sim(x: str, y: str) -> float:
        return SequenceMatcher(None, x, y).ratio() if (x and y) else 0.0

    # Any single-field or cross-field exact/strong match (e.g. "Beep Beep" slate into "LNGSHOT - Beep Beep")
    single_a = bool(art_a) ^ bool(tit_a)
    single_b = bool(art_b) ^ bool(tit_b)
    if single_a or single_b:
        tokens_a = [x for x in (art_a, tit_a) if x]
        tokens_b = [x for x in (art_b, tit_b) if x]
        if any(sim(xa, xb) >= 0.78 for xa in tokens_a for xb in tokens_b):
            return True

    if tit_a and tit_b and sim(tit_a, tit_b) >= 0.70:
        if not art_a or not art_b or sim(art_a, art_b) >= 0.45:
            return True
    if art_a and art_b and len(art_a) >= 2 and sim(art_a, art_b) >= 0.72:
        if not tit_a or not tit_b or sim(tit_a, tit_b) >= 0.45:
            return True
    if tit_a and art_b and sim(tit_a, art_b) >= 0.78:
        if not art_a or not tit_b or sim(art_a, tit_b) >= 0.55:
            return True
    if art_a and tit_b and sim(art_a, tit_b) >= 0.78:
        if not tit_a or not art_b or sim(tit_a, art_b) >= 0.55:
            return True
    return False


def _choose_clean_label(candidates: list[str | None]) -> str | None:
    vals = [c.strip() for c in candidates if c and not _is_broadcast_noise(c)]
    if not vals:
        return None
    counts = Counter(vals)
    return max(
        counts.keys(),
        key=lambda v: (counts[v], sum(ch.isalpha() for ch in v) - 2 * sum(ch.isdigit() for ch in v), -len(v)),
    )


def _group_ocr_stage_runs(
    parsed_by_sec: dict[int, tuple[str | None, str | None, list[dict]]],
    music_spans: list[tuple[float, float]],
    *,
    min_stage_seconds: float,
    max_gap: float = 95.0,
) -> list[dict[str, Any]]:
    """Merge repeating/interleaved title-card hits into unified stage anchors and fuse audio-only stages."""
    groups: list[dict[str, Any]] = []
    for sec in sorted(parsed_by_sec.keys()):
        art, tit, lines = parsed_by_sec[sec]
        matched_group: dict[str, Any] | None = None
        for g in reversed(groups):
            if sec - g["card_last"] > max_gap:
                break
            g_pair = (_choose_clean_label(g["artists"]), _choose_clean_label(g["titles"]))
            if _same_song_or_artist(g_pair, (art, tit)):
                matched_group = g
                break
        if matched_group is not None:
            matched_group["card_last"] = sec
            if art:
                matched_group["artists"].append(art)
            if tit:
                matched_group["titles"].append(tit)
            matched_group["lines"].extend(lines)
            matched_group["hits"] += 1
            continue
        groups.append({
            "card_first": sec,
            "card_last": sec,
            "artists": [art] if art else [],
            "titles": [tit] if tit else [],
            "lines": list(lines),
            "hits": 1,
            "anchor_type": "ocr",
        })

    raw_anchors: list[dict[str, Any]] = []
    for g in groups:
        art = _choose_clean_label(g["artists"])
        tit = _choose_clean_label(g["titles"])
        if not art and not tit:
            continue
        card_dur = g["card_last"] - g["card_first"]
        overlaps_music = any(
            min(e, g["card_last"] + 25.0) - max(s, g["card_first"] - 25.0) >= min(25.0, min_stage_seconds * 0.6)
            for s, e in music_spans
        )
        if g["hits"] < 2 and card_dur < 8 and not (art and tit and overlaps_music):
            continue
        raw_anchors.append({
            "card_first": float(g["card_first"]),
            "card_last": float(g["card_last"]),
            "artist": None if (_norm_key(art) == _norm_key(tit) and art) else art,
            "title": tit,
            "ocr_lines": g["lines"][:12],
            "hits": g["hits"],
            "anchor_type": "ocr",
        })

    anchors: list[dict[str, Any]] = []
    for a in sorted(raw_anchors, key=lambda x: x["card_first"]):
        if anchors:
            prev = anchors[-1]
            inside_prev = a["card_first"] >= prev["card_first"] and a["card_last"] <= prev["card_last"] + 24.0
            near_prev = a["card_first"] - prev["card_last"] <= 35.0
            if inside_prev and a["hits"] <= prev["hits"]:
                continue
            if near_prev and _same_song_or_artist((prev["artist"], prev["title"]), (a["artist"], a["title"])):
                prev["card_last"] = max(prev["card_last"], a["card_last"])
                prev["hits"] += a["hits"]
                if not prev["artist"] and a["artist"]:
                    prev["artist"] = a["artist"]
                if not prev["title"] and a["title"]:
                    prev["title"] = a["title"]
                # If previous intro slate had fewer hits than the full-stage body card, adopt the cleaner body labels
                if a["hits"] > prev["hits"] - a["hits"]:
                    if a["artist"]:
                        prev["artist"] = a["artist"]
                    if a["title"]:
                        prev["title"] = a["title"]
                continue
            if a["hits"] == 1 and (a["card_last"] - a["card_first"] < 12.0) and (a["card_first"] - prev["card_last"] < 45.0):
                continue
        # Retroactively absorb a leading 1-hit slate into a matching full body card right after it
        if anchors and (anchors[-1]["hits"] <= 2 and (anchors[-1]["card_last"] - anchors[-1]["card_first"]) <= 12.0) and (a["card_first"] - anchors[-1]["card_last"] <= 35.0):
            if _same_song_or_artist((anchors[-1]["artist"], anchors[-1]["title"]), (a["artist"], a["title"])):
                a["card_first"] = min(anchors[-1]["card_first"], a["card_first"])
                a["hits"] += anchors[-1]["hits"]
                anchors[-1] = a
                continue
        anchors.append(a)

    for s, e in music_spans:
        dur = e - s
        if dur < min_stage_seconds:
            continue
        overlap = sum(
            max(0.0, min(e, max(a["card_last"] + 25.0, a["card_first"] + 130.0)) - max(s, a["card_first"] - 15.0))
            for a in anchors
        )
        if overlap < dur * 0.25:
            anchors.append({
                "card_first": float(s),
                "card_last": float(e),
                "artist": None,
                "title": None,
                "ocr_lines": [],
                "hits": 0,
                "anchor_type": "audio",
            })

    anchors.sort(key=lambda a: a["card_first"])
    return anchors


def _cosine_sim(matrix: np.ndarray, proto: np.ndarray) -> np.ndarray:
    pnorm = float(np.linalg.norm(proto))
    if pnorm < 1e-6 or matrix.size == 0:
        return np.zeros(len(matrix), dtype=np.float32)
    unit = np.nan_to_num(proto / pnorm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    mat = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    return np.sum(mat * unit, axis=1).astype(np.float32)


def _locate_xray_stage_edges(
    anchors: list[dict[str, Any]],
    kf_secs: list[int],
    kf_feats: np.ndarray,
    scores: np.ndarray | None,
    duration: float,
) -> list[dict[str, Any]]:
    """Use per-stage visual similarity plateaus ('X-Ray Pictures curve') + audio contrast to find sharp stage cliffs."""
    if not anchors or not kf_secs:
        return [
            {
                **a,
                "approx_start": float(a["card_first"]),
                "approx_end": float(a["card_last"]),
                "start_note": "Audio/title boundary",
                "end_note": "Audio/title boundary",
                "xray_curve": [],
            }
            for a in anchors
        ]

    secs_arr = np.asarray(kf_secs, dtype=np.float32)
    # Build global non-stage / studio prototype from keyframes where speech dominates
    studio_indices: list[int] = []
    if scores is not None and scores.size > 0:
        stimes = scores[:, 0]
        speech = scores[:, 2]
        music = np.maximum(scores[:, 1], scores[:, 3])
        for i, sec in enumerate(kf_secs):
            near = (stimes >= sec - 3.0) & (stimes <= sec + 3.0)
            if near.any() and float(speech[near].mean()) >= 0.45 and float(music[near].mean()) < 0.25:
                studio_indices.append(i)
    if len(studio_indices) < 4:
        # Fallback: keyframes outside all stage anchors
        outside = [
            i for i, sec in enumerate(kf_secs)
            if not any(a["card_first"] - 10.0 <= sec <= a["card_last"] + 25.0 for a in anchors)
        ]
        studio_indices = outside if outside else list(range(len(kf_secs)))
    studio_proto = kf_feats[studio_indices].mean(axis=0)

    # Pre-interpolate audio music & speech arrays aligned to kf_secs
    kf_music = np.full(len(kf_secs), 0.5, dtype=np.float32)
    kf_speech = np.zeros(len(kf_secs), dtype=np.float32)
    if scores is not None and scores.size > 0:
        stimes = scores[:, 0]
        smusic = np.maximum(scores[:, 1], scores[:, 3])
        sspeech = scores[:, 2]
        kf_music = np.interp(secs_arr, stimes, smusic).astype(np.float32)
        kf_speech = np.interp(secs_arr, stimes, sspeech).astype(np.float32)

    resolved: list[dict[str, Any]] = []
    prev_end_limit = 0.0

    for idx, anchor in enumerate(anchors):
        cf = float(anchor["card_first"])
        cl = float(anchor["card_last"])
        next_cf = float(anchors[idx + 1]["card_first"]) if idx + 1 < len(anchors) else duration

        # Interior frames of this stage build the stage's unique visual prototype
        proto_hi = min(cl + 10.0, cf + 150.0, next_cf - 5.0)
        in_mask = (secs_arr >= cf) & (secs_arr <= max(cf + 4.0, proto_hi))
        in_idxs = np.flatnonzero(in_mask)
        if in_idxs.size == 0:
            nearest = int(np.argmin(np.abs(secs_arr - cf)))
            in_idxs = np.array([nearest], dtype=np.int64)

        raw_proto = np.median(kf_feats[in_idxs], axis=0)
        if in_idxs.size >= 5:
            # Trim 25% furthest outlier frames (e.g. wide crowd shots)
            sims = _cosine_sim(kf_feats[in_idxs], raw_proto)
            keep_k = max(3, int(round(in_idxs.size * 0.75)))
            top_local = np.argsort(sims)[-keep_k:]
            stage_proto = kf_feats[in_idxs[top_local]].mean(axis=0)
        else:
            stage_proto = raw_proto

        # Compute full window similarity curve around this stage
        win_lo = max(prev_end_limit, cf - 38.0)
        win_hi = min(next_cf - 1.0, max(cl + 85.0, cf + 290.0), duration)
        w_idxs = np.flatnonzero((secs_arr >= win_lo) & (secs_arr <= win_hi))
        if w_idxs.size < 4:
            resolved.append({
                **anchor,
                "approx_start": cf,
                "approx_end": min(duration, max(cf + 30.0, cl)),
                "start_note": "Title card anchor",
                "end_note": "Title card end",
                "xray_curve": [],
            })
            prev_end_limit = min(duration, max(cf + 30.0, cl))
            continue

        sim_stage = _cosine_sim(kf_feats[w_idxs], stage_proto)
        sim_studio = _cosine_sim(kf_feats[w_idxs], studio_proto)
        raw_like = (sim_stage - 0.50 * sim_studio) + 0.14 * (kf_music[w_idxs] - kf_speech[w_idxs])
        # Normalize likeness cleanly into [0, 1]
        lo_p = float(np.percentile(raw_like, 10))
        hi_p = float(np.percentile(raw_like, 90))
        span_p = max(0.25, hi_p - lo_p)
        likeness = np.clip((raw_like - lo_p) / span_p, 0.0, 1.0)
        w_secs = secs_arr[w_idxs]

        # 1) Find Start Cliff inside [max(prev_end_limit, cf - 28s), cf + 2s]
        start_cands = np.flatnonzero((w_secs >= max(prev_end_limit, cf - 28.0)) & (w_secs <= cf + 2.0))
        best_start_sec = max(prev_end_limit, cf - 4.0)
        best_start_jump = 0.0
        for pos in start_cands:
            if pos < 1 or pos + 2 >= len(likeness):
                continue
            before_mean = float(np.mean(likeness[max(0, pos - 3):pos]))
            after_mean = float(np.mean(likeness[pos:min(len(likeness), pos + 3)]))
            jump = after_mean - before_mean
            music_rise = max(0.0, float(kf_music[w_idxs[pos]]) - float(kf_music[w_idxs[max(0, pos - 1)]]))
            speech_drop = max(0.0, float(kf_speech[w_idxs[max(0, pos - 1)]]) - float(kf_speech[w_idxs[pos]]))
            # Small proximity preference for starts 1..16s before card appearance
            dist_penalty = 0.008 * max(0.0, (cf - float(w_secs[pos])) - 18.0)
            score = jump + 0.25 * music_rise + 0.15 * speech_drop - dist_penalty
            if score > best_start_jump:
                best_start_jump = score
                best_start_sec = float(w_secs[pos])

        if best_start_jump < 0.12:
            # Fallback to earliest sustained music rise near cf if camera stayed on set
            best_start_sec = max(prev_end_limit, cf - 5.0)
            start_note = f"Title card + audio onset ({cf:.1f}s)"
        else:
            start_note = f"Visual stage jump +{best_start_jump:.2f} before card"

        # 2) Find End Cliff inside [max(best_start_sec + 42s, cl - 4s), min(next_cf - 1.0s, best_start_sec + 280s)]
        end_lo = max(best_start_sec + 42.0, cl - 4.0)
        end_hi = min(next_cf - 1.0, best_start_sec + 280.0, duration)
        end_cands = np.flatnonzero((w_secs >= end_lo) & (w_secs <= end_hi))
        best_end_sec = min(end_hi, max(end_lo + 4.0, cl + 16.0))
        best_end_drop = 0.0
        for pos in end_cands:
            if pos < 2 or pos + 1 >= len(likeness):
                continue
            before_lvl = float(np.mean(likeness[max(0, pos - 3):pos]))
            after_lvl = float(np.mean(likeness[pos:min(len(likeness), pos + 3)]))
            drop = before_lvl - after_lvl
            if before_lvl < 0.34:
                continue
            speech_after = float(kf_speech[w_idxs[min(len(w_idxs) - 1, pos + 1)]])
            music_drop = max(0.0, float(kf_music[w_idxs[pos - 1]]) - float(kf_music[w_idxs[min(len(w_idxs) - 1, pos + 1)]]))
            edge_score = drop + 0.40 * max(0.0, speech_after - 0.25) + 0.35 * music_drop
            if edge_score > best_end_drop:
                best_end_drop = edge_score
                best_end_sec = float(w_secs[pos])

        if best_end_drop < 0.14:
            best_end_sec = min(end_hi, max(best_start_sec + 55.0, cl + 20.0))
            end_note = f"Post-card stage tail ({best_end_sec:.1f}s)"
        else:
            end_note = f"Visual stage drop -{best_end_drop:.2f} after card"

        if best_end_sec <= best_start_sec + 8.0:
            best_end_sec = min(duration, best_start_sec + 45.0)

        prev_end_limit = best_end_sec
        resolved.append({
            **anchor,
            "approx_start": round(best_start_sec, 2),
            "approx_end": round(best_end_sec, 2),
            "start_note": start_note,
            "end_note": end_note,
            "xray_curve": [[round(float(t), 1), round(float(v), 3)] for t, v in zip(w_secs[::2], likeness[::2])],
        })
    return resolved


@lru_cache(maxsize=2)
def _load_runtime_face_model(models_dir_str: str | None) -> FaceModel | None:
    if not models_dir_str:
        return None
    try:
        return FaceModel(Path(models_dir_str))
    except Exception:
        return None


def _face_match_threshold(vectors: list[np.ndarray], fallback: float = 0.70) -> float:
    return SFACE_MATCH_THRESHOLD if (vectors and vectors[0].size == 128) else fallback


@lru_cache(maxsize=2)
def _load_face_cascade() -> cv2.CascadeClassifier | None:
    for fname in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        xml = Path(cv2.data.haarcascades) / fname
        if xml.is_file():
            clf = cv2.CascadeClassifier(str(xml))
            if not clf.empty():
                return clf
    return None


def _extract_frame_faces(img_bgr: np.ndarray) -> list[np.ndarray]:
    """Detect faces & extract 128-dim SFace embeddings when ONNX models exist, else 160-dim Haar descriptors."""
    if img_bgr is None or img_bgr.size == 0:
        return []
    h, w = img_bgr.shape[:2]
    if h < 64 or w < 64:
        return []
    models_dir = resolve_face_models()
    model = _load_runtime_face_model(str(models_dir) if models_dir else None)
    if model is not None:
        try:
            detected = model.detect(img_bgr, min_size=24)
            if detected:
                top_faces = sorted(detected, key=lambda f: float(f[2] * f[3]), reverse=True)[:5]
                return [model.embed(img_bgr, face)[0] for face in top_faces]
        except Exception:
            pass
    clf = _load_face_cascade()
    if clf is None:
        return []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    boxes = clf.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(max(28, w // 28), max(28, w // 28)))
    if len(boxes) == 0:
        return []

    descs: list[np.ndarray] = []
    # Keep up to 4 largest faces per frame
    sorted_boxes = sorted(boxes, key=lambda b: int(b[2]) * int(b[3]), reverse=True)[:4]
    for x, y, bw, bh in sorted_boxes:
        x0 = max(0, int(x - 0.25 * bw))
        y0 = max(0, int(y - 0.15 * bh))
        x1 = min(w, int(x + 1.25 * bw))
        y1 = min(h, int(y + 1.65 * bh))
        patch = img_bgr[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        p_small = cv2.resize(patch, (24, 32), interpolation=cv2.INTER_AREA)
        f_small = cv2.resize(img_bgr[int(y):int(y + bh), int(x):int(x + bw)], (24, 24), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(p_small, cv2.COLOR_BGR2HSV).astype(np.float32)
        lab = cv2.cvtColor(f_small, cv2.COLOR_BGR2Lab).astype(np.float32)
        # 3x3 spatial means on upper-body/hair (HSV 27) + 3x3 on face (Lab 27) + histograms (96) + edge (10)
        parts: list[float] = []
        for gy in range(3):
            for gx in range(3):
                cell_p = hsv[gy * 10:(gy + 1) * 10, gx * 8:(gx + 1) * 8]
                cell_f = lab[gy * 8:(gy + 1) * 8, gx * 8:(gx + 1) * 8]
                parts.extend((cell_p.mean(axis=(0, 1)) / np.array([180.0, 255.0, 255.0])).tolist())
                parts.extend((cell_f.mean(axis=(0, 1)) / 255.0).tolist())
        hist_h = cv2.calcHist([hsv], [0], None, [32], [0, 180]).ravel()
        hist_h /= max(1.0, float(hist_h.sum()))
        hist_a = cv2.calcHist([lab], [1], None, [32], [0, 256]).ravel()
        hist_a /= max(1.0, float(hist_a.sum()))
        hist_b = cv2.calcHist([lab], [2], None, [32], [0, 256]).ravel()
        hist_b /= max(1.0, float(hist_b.sum()))
        gx_f = cv2.Sobel(cv2.cvtColor(f_small, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0, ksize=3)
        gy_f = cv2.Sobel(cv2.cvtColor(f_small, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx_f * gx_f + gy_f * gy_f)
        edge_grid = [float(mag[gy * 8:(gy + 1) * 8, gx * 8:(gx + 1) * 8].mean() / 128.0) for gy in range(3) for gx in range(3)]
        edge_grid.append(float(mag.std() / 128.0))
        raw = np.array([*parts, *hist_h.tolist(), *hist_a.tolist(), *hist_b.tolist(), *edge_grid], dtype=np.float32)
        vec = np.zeros(160, dtype=np.float32)
        vec[:min(160, raw.size)] = raw[:160]
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
            descs.append(vec)
    return descs


def _best_face_similarity(frame_faces: list[np.ndarray], gallery: list[np.ndarray]) -> float:
    if not frame_faces or not gallery:
        return 0.0
    best = 0.0
    for fvec in frame_faces:
        compat = [g for g in gallery if g.shape == fvec.shape]
        if not compat:
            continue
        mat_g = np.vstack(compat)
        with np.errstate(all="ignore"):
            sims = np.einsum("ij,j->i", mat_g.astype(np.float32, copy=False), fvec.astype(np.float32, copy=False))
        top = float(np.max(sims))
        if np.isfinite(top) and top > best:
            best = top
    return best


def _extend_stage_edges_with_faces(
    xray_stages: list[dict[str, Any]],
    kf_map: dict[int, Path],
    kf_secs: list[int],
    kf_feats: np.ndarray,
    scores: np.ndarray | None,
    speech_spans: list[tuple[float, float]],
    duration: float,
) -> tuple[dict[int, list[np.ndarray]], list[np.ndarray], dict[int, list[np.ndarray]]]:
    """Use per-stage face+appearance galleries to extend boundaries over opening photo & ending fairy."""
    face_cache: dict[int, list[np.ndarray]] = {}
    if not xray_stages or not kf_map:
        return face_cache, [], {}

    def faces_at(sec: int) -> list[np.ndarray]:
        if sec not in face_cache:
            path = kf_map.get(sec)
            if path is None:
                face_cache[sec] = []
            else:
                img = cv2.imread(str(path))
                face_cache[sec] = _extract_frame_faces(img) if img is not None else []
        return face_cache[sec]

    def audio_at(sec: float) -> tuple[float, float]:
        if scores is None or scores.size == 0:
            return 0.5, 0.0
        stimes = scores[:, 0]
        near = (stimes >= sec - 2.0) & (stimes <= sec + 2.0)
        if not near.any():
            return 0.5, 0.0
        m = float(np.maximum(scores[near, 1], scores[near, 3]).mean())
        sp = float(scores[near, 2].mean())
        return m, sp

    # Build MC face gallery from pure speech spans
    mc_gallery: list[np.ndarray] = []
    for sp_s, sp_e in speech_spans[:8]:
        sp_secs = [s for s in kf_secs if sp_s + 2.0 <= s <= sp_e - 2.0]
        for s in sp_secs[::max(1, len(sp_secs) // 3)]:
            mc_gallery.extend(faces_at(s))
            if len(mc_gallery) >= 16:
                break

    # Build interior stage face galleries (up to 28 embeddings across ~24 keyframes)
    stage_galleries: dict[int, list[np.ndarray]] = {}
    for idx, st in enumerate(xray_stages):
        lo = st["approx_start"] + 4.0
        hi = st["approx_end"] - 2.0
        in_secs = [s for s in kf_secs if lo <= s <= hi]
        gal: list[np.ndarray] = []
        if in_secs:
            step = max(1, len(in_secs) // 24)
            for s in in_secs[::step]:
                gal.extend(faces_at(s))
                if len(gal) >= 28:
                    break
        stage_galleries[idx] = gal

    secs_arr = np.asarray(kf_secs, dtype=np.float32)

    for idx, st in enumerate(xray_stages):
        gal = stage_galleries.get(idx, [])
        face_thr = _face_match_threshold(gal, 0.70)
        face_thr_hi = min(0.88, face_thr + 0.02)
        prev_limit = xray_stages[idx - 1]["approx_end"] if idx > 0 else 0.0
        next_limit = xray_stages[idx + 1]["approx_start"] if idx + 1 < len(xray_stages) else duration

        # Compute stage prototype similarity curve for fallback visual closeup check
        proto_idxs = np.flatnonzero((secs_arr >= st["card_first"]) & (secs_arr <= min(st["approx_end"], st["card_last"] + 12.0)))
        stage_proto = np.mean(kf_feats[proto_idxs], axis=0) if proto_idxs.size > 0 else None

        # 1) Backward Opening Photo / Closeup scan [max(prev_limit, approx_start - 16s), approx_start)
        if gal or stage_proto is not None:
            cand_back = [s for s in reversed(kf_secs) if max(prev_limit, st["approx_start"] - 16.0) <= s < st["approx_start"]]
            extended_start = st["approx_start"]
            face_matched_start = False
            for s in cand_back:
                m_lvl, sp_lvl = audio_at(float(s))
                if sp_lvl >= 0.48 and m_lvl < 0.25:
                    break
                f_list = faces_at(s)
                if not f_list:
                    if (extended_start - float(s)) <= 4.0 and (m_lvl >= 0.25 or stage_proto is not None):
                        continue
                    break
                sim_f = _best_face_similarity(f_list, gal) if gal else 0.0
                sim_mc = _best_face_similarity(f_list, mc_gallery) if mc_gallery else 0.0
                if sim_f >= face_thr_hi and sim_f >= sim_mc + 0.04:
                    extended_start = float(s)
                    face_matched_start = True
                elif stage_proto is not None and sp_lvl < 0.32 and (st["approx_start"] - s) <= 6.0:
                    pos = int(np.searchsorted(secs_arr, s))
                    if pos < len(kf_feats) and float(_cosine_sim(kf_feats[pos:pos + 1], stage_proto)[0]) >= 0.80:
                        extended_start = float(s)
                    else:
                        break
                elif (extended_start - float(s)) <= 4.0 and m_lvl >= 0.35:
                    continue
                else:
                    break
            if extended_start < st["approx_start"]:
                st["approx_start"] = max(prev_limit, round(extended_start, 2))
                if face_matched_start:
                    st["start_note"] = f"Opening face match ({st['approx_start']:.1f}s)"

        # 2) Forward Ending Fairy scan (approx_end, min(next_limit, approx_end + 18s)]
        if gal:
            next_gal = stage_galleries.get(idx + 1, [])
            cand_fwd = [s for s in kf_secs if st["approx_end"] < s <= min(next_limit, st["approx_end"] + 18.0)]
            extended_end = st["approx_end"]
            face_matched_end = False
            for s in cand_fwd:
                m_lvl, sp_lvl = audio_at(float(s))
                if sp_lvl >= 0.50 and m_lvl < 0.22:
                    break
                f_list = faces_at(s)
                if not f_list:
                    # Tolerate up to a 4s blank/camera sweep into ending fairy pose even during fade-out
                    if (float(s) - extended_end) <= 4.0 and (m_lvl >= 0.25 or sp_lvl < 0.30):
                        continue
                    break
                sim_f = _best_face_similarity(f_list, gal)
                sim_mc = _best_face_similarity(f_list, mc_gallery)
                sim_next = _best_face_similarity(f_list, next_gal)
                next_thr = _face_match_threshold(next_gal, 0.74) + 0.04
                if next_gal and sim_next >= next_thr and sim_next > sim_f + 0.05:
                    break
                if sim_f >= face_thr and sim_f >= sim_mc + 0.04:
                    extended_end = min(next_limit, float(s) + 2.0)
                    face_matched_end = True
                elif (float(s) - extended_end) <= 4.0 and m_lvl >= 0.30:
                    continue
                else:
                    break
            if extended_end > st["approx_end"] and face_matched_end:
                st["approx_end"] = round(min(next_limit, extended_end), 2)
                st["end_note"] = f"Ending fairy face match ({st['approx_end']:.1f}s)"

    return face_cache, mc_gallery, stage_galleries


_AWARD_KEYWORDS = re.compile(r"(?:1위|후보|수상|트로피|총점|소감|음원|음반|WINNER|TROPHY)", re.IGNORECASE)
_VCR_KEYWORDS = re.compile(r"(?:COMEBACK|HOT\s*DEBUT|NEXT|VCR|TEASER|PROLOGUE)", re.IGNORECASE)
_INTERVIEW_KEYWORDS = re.compile(r"(?:인터뷰|INTERVIEW|WAITING\s*ROOM|대기실)", re.IGNORECASE)
_AD_KEYWORDS = re.compile(r"(?:광고|제공|협찬|잠시\s*후)", re.IGNORECASE)


def _compute_corner_watermark_scores(
    kf_map: dict[int, Path],
    kf_secs: list[int],
) -> dict[int, float]:
    """Estimate broadcast corner-bug watermark presence [0..1] per keyframe second."""
    if len(kf_secs) < 8:
        return {}
    sample_secs = kf_secs[::max(1, len(kf_secs) // 24)]
    tl_crops: list[np.ndarray] = []
    tr_crops: list[np.ndarray] = []
    for sec in sample_secs:
        img = cv2.imread(str(kf_map[sec]), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape[0] < 60 or img.shape[1] < 100:
            continue
        h, w = img.shape[:2]
        tl = cv2.resize(img[int(h * 0.02):int(h * 0.14), int(w * 0.02):int(w * 0.18)], (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        tr = cv2.resize(img[int(h * 0.02):int(h * 0.14), int(w * 0.82):int(w * 0.98)], (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        tl_crops.append(tl - float(tl.mean()))
        tr_crops.append(tr - float(tr.mean()))
    if len(tl_crops) < 4:
        return {}
    tl_tpl = np.median(np.stack(tl_crops), axis=0)
    tr_tpl = np.median(np.stack(tr_crops), axis=0)
    tl_norm = float(np.linalg.norm(tl_tpl))
    tr_norm = float(np.linalg.norm(tr_tpl))
    if tl_norm < 12.0 and tr_norm < 12.0:
        return {}

    scores_out: dict[int, float] = {}
    for sec in kf_secs:
        img = cv2.imread(str(kf_map[sec]), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape[0] < 60 or img.shape[1] < 100:
            continue
        h, w = img.shape[:2]
        best = 0.0
        if tl_norm >= 12.0:
            tl = cv2.resize(img[int(h * 0.02):int(h * 0.14), int(w * 0.02):int(w * 0.18)], (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
            tl -= float(tl.mean())
            n = float(np.linalg.norm(tl))
            if n > 1e-3:
                best = max(best, float(np.sum(tl * tl_tpl) / (n * tl_norm)))
        if tr_norm >= 12.0:
            tr = cv2.resize(img[int(h * 0.02):int(h * 0.14), int(w * 0.82):int(w * 0.98)], (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
            tr -= float(tr.mean())
            n = float(np.linalg.norm(tr))
            if n > 1e-3:
                best = max(best, float(np.sum(tr * tr_tpl) / (n * tr_norm)))
        scores_out[sec] = round(max(0.0, min(1.0, best)), 3)
    return scores_out


def _classify_inter_stage_gaps(
    source: Path,
    index: FrameIndex,
    stage_candidates: list[dict[str, Any]],
    scores: np.ndarray | None,
    kf_map: dict[int, Path],
    parsed_by_sec: dict[int, tuple[str | None, str | None, list[dict]]],
    scene_predictions: dict[str, dict],
    face_cache: dict[int, list[np.ndarray]],
    stage_galleries: dict[int, list[np.ndarray]],
    mc_gallery: list[np.ndarray],
    applause_spans: list[tuple[float, float]],
    *,
    preset: str,
    watermark_scores: dict[int, float] | None = None,
    supported_kinds: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Classify gaps between/before/after stages into complete award, encore, VCR, interview, MC, or ad."""
    frame_count = len(index.pts)
    duration = float(index.duration)
    sorted_stages = sorted(stage_candidates, key=lambda c: c["suggested_start_frame"])

    # Collect raw uncovered gaps >= 6.0s
    raw_gaps: list[tuple[int, int, dict | None, dict | None]] = []
    cursor = 0
    prev_stage: dict | None = None
    for idx_s, st in enumerate(sorted_stages):
        sf = int(st["suggested_start_frame"])
        ef = int(st["suggested_end_frame"])
        if sf > cursor and (index.seconds(sf) - index.seconds(cursor)) >= 6.0:
            raw_gaps.append((cursor, sf, prev_stage, st))
        cursor = max(cursor, ef)
        prev_stage = st
    if frame_count > cursor and (duration - index.seconds(cursor)) >= 6.0:
        raw_gaps.append((cursor, frame_count, prev_stage, None))

    if not raw_gaps:
        return []

    def faces_for_sec(sec: int) -> list[np.ndarray]:
        if sec not in face_cache and sec in kf_map:
            img = cv2.imread(str(kf_map[sec]))
            face_cache[sec] = _extract_frame_faces(img) if img is not None else []
        return face_cache.get(sec, [])

    def gap_audio_stats(s_sec: float, e_sec: float) -> tuple[float, float, float, float]:
        if scores is None or scores.size == 0:
            return 0.2, 0.2, 0.0, 0.0
        stimes = scores[:, 0]
        mask = (stimes >= s_sec) & (stimes <= e_sec)
        if not mask.any():
            return 0.2, 0.2, 0.0, 0.0
        music = np.maximum(scores[mask, 1], scores[mask, 3])
        speech = scores[mask, 2]
        singing = scores[mask, 3]
        return float(music.mean()), float(speech.mean()), float(speech.max()), float(singing.mean())

    def gap_ocr_text(s_sec: float, e_sec: float) -> str:
        chunks = []
        for sec, (art, tit, lines) in parsed_by_sec.items():
            if s_sec - 1.0 <= sec <= e_sec + 1.0:
                if art:
                    chunks.append(art)
                if tit:
                    chunks.append(tit)
                for l in lines:
                    if l.get("text"):
                        chunks.append(str(l["text"]))
        return " ".join(chunks)

    def match_stage_by_face(s_sec: float, e_sec: float, preferred_idx: int | None = None) -> tuple[int | None, float]:
        sample_secs = [sec for sec in sorted(kf_map.keys()) if s_sec <= sec <= e_sec]
        if not sample_secs:
            return None, 0.0
        sample_secs = sample_secs[::max(1, len(sample_secs) // 5)]
        gap_faces: list[np.ndarray] = []
        for sec in sample_secs:
            gap_faces.extend(faces_for_sec(sec))
        if not gap_faces:
            return None, 0.0
        best_idx = None
        best_sim = 0.0
        for s_i, gal in stage_galleries.items():
            if not gal:
                continue
            sim = _best_face_similarity(gap_faces, gal)
            if preferred_idx is not None and s_i == preferred_idx:
                sim += 0.03
            if sim > best_sim:
                best_sim = sim
                best_idx = s_i
        return best_idx, best_sim

    out: list[dict[str, Any]] = []
    mc_idx = 0
    int_idx = 0
    vcr_idx = 0
    ad_idx = 0
    award_created = False
    allowed_kinds = set(supported_kinds or PROGRAM_PRESETS.get(preset, PROGRAM_PRESETS["weekly-music"])["supported_kinds"])

    def watermark_missing(s_sec: float, e_sec: float) -> bool:
        if not watermark_scores:
            return False
        pts = [watermark_scores[sec] for sec in sorted(watermark_scores) if s_sec <= sec <= e_sec]
        if len(pts) < 4:
            return False
        # Require >= 12s uninterrupted low-watermark or low median correlation
        return (e_sec - s_sec) >= 12.0 and float(np.median(pts)) < 0.35

    def sub_classify_long_gap(
        g_sf: int, g_ef: int, prev_st: dict | None, next_st: dict | None,
    ) -> list[tuple[int, int, str]]:
        """State machine splitting multi-segment gaps (>=24s) into homogeneous runs (>=6s)."""
        s_sec = index.seconds(g_sf)
        e_sec = index.seconds(g_ef)
        if e_sec - s_sec < 24.0:
            return []
        bin_w = 4.0
        bins: list[tuple[float, float, str]] = []
        t = s_sec
        while t < e_sec - 2.0:
            b_end = min(e_sec, t + bin_w)
            bm, bsp, bmax_sp, bsing = gap_audio_stats(t, b_end)
            bt = gap_ocr_text(t, b_end)
            mid_k = min(kf_map.items(), key=lambda kv: abs(kv[0] - (t + b_end) * 0.5))[1] if kf_map else None
            bpred = scene_predictions.get(str(mid_k)) if mid_k else None
            wm_pts = [watermark_scores[sec] for sec in sorted(watermark_scores or {}) if t <= sec <= b_end]
            wm_low = bool(wm_pts) and float(np.median(wm_pts)) < 0.35

            label = "skip"
            if wm_low or _AD_KEYWORDS.search(bt) or (bsp < 0.14 and bm < 0.28):
                label = "ad"
            elif (bpred and bpred.get("label") == "award_board" and bpred.get("confidence", 0) >= 0.55) or _AWARD_KEYWORDS.search(bt):
                label = "award"
            elif next_st is None and prev_st is not None and bsing >= 0.18 and bm >= 0.40 and t >= duration * 0.72:
                label = "encore"
            elif _VCR_KEYWORDS.search(bt) or (next_st is not None and bm >= 0.42 and bsp < 0.22):
                label = "vcr"
            elif (bpred and bpred.get("label") in {"mc", "interview"}) or bsp >= 0.20 or bmax_sp >= 0.34:
                label = "interview" if (_INTERVIEW_KEYWORDS.search(bt) or (bpred and bpred.get("label") == "interview")) else "mc"
            bins.append((t, b_end, label))
            t = b_end

        if not bins:
            return []
        merged_runs: list[list[Any]] = [[bins[0][0], bins[0][1], bins[0][2]]]
        for bs, be, lbl in bins[1:]:
            if lbl == merged_runs[-1][2]:
                merged_runs[-1][1] = be
            else:
                merged_runs.append([bs, be, lbl])
        valid = [(rs, re_, rlbl) for rs, re_, rlbl in merged_runs if rlbl != "skip" and (re_ - rs) >= 6.0]
        if len(valid) <= 1:
            return []
        # Require ad runs to last >= 12s to reject brief graphic wipes
        filtered: list[tuple[int, int, str]] = []
        for rs, re_, rlbl in valid:
            if rlbl == "ad" and (re_ - rs) < 12.0:
                continue
            rf0 = g_sf if abs(rs - s_sec) < 0.2 else index.frame_at(rs)
            rf1 = g_ef if abs(re_ - e_sec) < 0.2 else index.frame_at(re_)
            if filtered:
                rf0 = max(rf0, filtered[-1][1])
            if rf1 > rf0:
                filtered.append((rf0, rf1, rlbl))
        return filtered if len(filtered) >= 2 else []

    expanded_gaps: list[tuple[int, int, dict | None, dict | None, str | None]] = []
    for g_sf, g_ef, prev_st, next_st in raw_gaps:
        split_runs = sub_classify_long_gap(g_sf, g_ef, prev_st, next_st)
        if split_runs:
            for rs_f, re_f, forced_lbl in split_runs:
                expanded_gaps.append((rs_f, re_f, prev_st, next_st, forced_lbl))
        else:
            expanded_gaps.append((g_sf, g_ef, prev_st, next_st, None))

    for g_sf, g_ef, prev_st, next_st, forced_kind in expanded_gaps:
        s_sec = index.seconds(g_sf)
        e_sec = index.seconds(g_ef)
        g_dur = e_sec - s_sec
        mean_m, mean_sp, max_sp, mean_sing = gap_audio_stats(s_sec, e_sec)
        ocr_blob = gap_ocr_text(s_sec, e_sec)
        mid_path = min(kf_map.items(), key=lambda kv: abs(kv[0] - (s_sec + e_sec) / 2.0))[1] if kf_map else None
        pred = scene_predictions.get(str(mid_path)) if mid_path else None
        has_applause = any(ap_s <= e_sec and ap_e >= s_sec for ap_s, ap_e in applause_spans)

        next_stage_idx = sorted_stages.index(next_st) if next_st in sorted_stages else None
        matched_idx, face_sim = match_stage_by_face(s_sec, e_sec, preferred_idx=next_stage_idx)
        face_thr = _face_match_threshold(stage_galleries.get(matched_idx, []) if matched_idx is not None else [], 0.70)

        # Refine slight boundary snap within gap without overlapping neighboring stages
        start_f = g_sf
        end_f = g_ef

        # 0) Corner watermark missing >= 12s -> commercial/ad break
        if forced_kind == "ad" or (forced_kind is None and watermark_missing(s_sec, e_sec) and g_dur >= 12.0):
            if "ad" in allowed_kinds:
                ad_idx += 1
                out.append({
                    "id": f"ad-{ad_idx:02d}",
                    "kind": "ad",
                    "title": f"Ad / Break {ad_idx:02d}",
                    "suggested_start_frame": start_f,
                    "suggested_end_frame": end_f,
                    "start_seconds": round(s_sec, 3),
                    "end_seconds": round(e_sec, 3),
                    "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)], "watermark_drop": True},
                })
            continue

        # 1) Encore: trailing music/singing block (>=18s) after award or in final 28% with strong singing
        if (
            (forced_kind == "encore" or (
                prev_st is not None
                and next_st is None
                and g_dur >= 18.0
                and (award_created or (s_sec >= duration * 0.72 and mean_m >= 0.36 and mean_sing >= 0.16))
            ))
            and "encore" in allowed_kinds
        ):
            winner_st = sorted_stages[matched_idx] if (matched_idx is not None and face_sim >= face_thr) else None
            if winner_st is None and out and out[-1]["kind"] == "award":
                rel_id = out[-1].get("related_stage_id")
                winner_st = next((st for st in sorted_stages if st["id"] == rel_id), None)
            out.append({
                "id": "encore-01",
                "kind": "encore",
                "artist": winner_st.get("artist") if winner_st else None,
                "title": winner_st.get("title") if winner_st else "Encore Stage",
                "related_stage_id": winner_st.get("id") if winner_st else None,
                "suggested_start_frame": start_f,
                "suggested_end_frame": end_f,
                "start_seconds": round(s_sec, 3),
                "end_seconds": round(e_sec, 3),
                "source_ends_during_clip": (duration - e_sec) <= 1.5,
                "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)], "face_sim": round(face_sim, 3)},
            })
            continue

        # 2) Complete Award / 1st Place Announcement (keeps nominee score board + speech together!)
        is_award = (
            "award" in allowed_kinds
            and not award_created
            and (
                forced_kind == "award"
                or (pred and pred["label"] == "award_board" and pred["confidence"] >= 0.55)
                or (_AWARD_KEYWORDS.search(ocr_blob) is not None and g_dur >= 10.0)
                or (s_sec >= duration * 0.65 and g_dur >= 22.0 and (mean_sp >= 0.22 or has_applause))
            )
        )
        if is_award:
            # If the gap runs into the very end of a broadcast AND ends with a long singing block (>=22s),
            # split Award speech vs trailing Encore cleanly so Award doesn't swallow Encore!
            award_end_f = end_f
            encore_tail_f: int | None = None
            if next_st is None and scores is not None and scores.size > 0 and g_dur >= 55.0:
                stimes = scores[:, 0]
                tail_mask = (stimes >= s_sec + 20.0) & (stimes <= e_sec - 15.0)
                tail_idxs = np.flatnonzero(tail_mask)
                for p_i in tail_idxs:
                    if p_i < 2 or p_i + 4 >= len(scores):
                        continue
                    prior_mask = (stimes >= max(s_sec, float(stimes[p_i]) - 12.0)) & (stimes < float(stimes[p_i]))
                    m_next = float(np.maximum(scores[p_i:p_i + 4, 1], scores[p_i:p_i + 4, 3]).mean())
                    sing_next = float(scores[p_i:p_i + 4, 3].mean())
                    sp_next = float(scores[p_i:p_i + 4, 2].mean())
                    if (
                        prior_mask.any()
                        and float(scores[prior_mask, 2].mean()) >= 0.24
                        and m_next >= 0.45
                        and sing_next >= 0.18
                        and sp_next < 0.28
                        and (e_sec - float(stimes[p_i])) >= 18.0
                    ):
                        split_sec = float(stimes[p_i])
                        encore_tail_f, _ = _refine_visual_boundary(source, index, split_sec, window=1.5, edge="start", audio_scores=scores)
                        if start_f < encore_tail_f < end_f - 10:
                            award_end_f = encore_tail_f
                        else:
                            encore_tail_f = None
                        break

            # Detect winner face mainly in the second half (trophy/winner speech)
            w_idx, w_sim = match_stage_by_face((s_sec + index.seconds(award_end_f)) / 2.0, index.seconds(award_end_f))
            w_thr = max(0.34, _face_match_threshold(stage_galleries.get(w_idx, []) if w_idx is not None else [], 0.68) - 0.02)
            winner_st = sorted_stages[w_idx] if (w_idx is not None and w_sim >= w_thr) else None
            out.append({
                "id": "award-01",
                "kind": "award",
                "artist": winner_st.get("artist") if winner_st else None,
                "title": "1위 수상 · Winner Announcement",
                "related_stage_id": winner_st.get("id") if winner_st else None,
                "suggested_start_frame": start_f,
                "suggested_end_frame": award_end_f,
                "start_seconds": round(s_sec, 3),
                "end_seconds": round(index.seconds(award_end_f), 3),
                "evidence": {"audio_seconds": [round(s_sec, 2), round(index.seconds(award_end_f), 2)], "scene_prediction": pred},
            })
            award_created = True
            if encore_tail_f is not None and end_f > encore_tail_f:
                out.append({
                    "id": "encore-01",
                    "kind": "encore",
                    "artist": winner_st.get("artist") if winner_st else None,
                    "title": winner_st.get("title") if winner_st else "Encore Stage",
                    "related_stage_id": winner_st.get("id") if winner_st else None,
                    "suggested_start_frame": encore_tail_f,
                    "suggested_end_frame": end_f,
                    "start_seconds": round(index.seconds(encore_tail_f), 3),
                    "end_seconds": round(e_sec, 3),
                    "source_ends_during_clip": (duration - e_sec) <= 1.5,
                    "evidence": {"audio_seconds": [round(index.seconds(encore_tail_f), 2), round(e_sec, 2)]},
                })
            continue

        # 3) Comeback VCR / Stage Intro immediately before next_st
        if (
            "vcr" in allowed_kinds
            and next_st is not None
            and (forced_kind == "vcr" or (
                6.0 <= g_dur <= 52.0
                and (_VCR_KEYWORDS.search(ocr_blob) is not None or (matched_idx == next_stage_idx and face_sim >= face_thr and mean_sp < 0.30))
            ))
        ):
            vcr_idx += 1
            out.append({
                "id": f"vcr-{vcr_idx:02d}",
                "kind": "vcr",
                "artist": next_st.get("artist"),
                "title": f"{next_st.get('title') or next_st['id']} (Intro / VCR)",
                "related_stage_id": next_st.get("id"),
                "suggested_start_frame": start_f,
                "suggested_end_frame": end_f,
                "start_seconds": round(s_sec, 3),
                "end_seconds": round(e_sec, 3),
                "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)], "face_sim": round(face_sim, 3)},
            })
            continue

        # 4) Interview vs MC Talk (gaps with clear speech >= 7s)
        if forced_kind in {"interview", "mc"} or (g_dur >= 7.0 and (mean_sp >= 0.18 or max_sp >= 0.32 or has_applause)):
            is_interview = (forced_kind == "interview") or (_INTERVIEW_KEYWORDS.search(ocr_blob) is not None) or (
                matched_idx is not None and face_sim >= face_thr and mean_sp >= 0.20 and _best_face_similarity(
                    [f for sec in sorted(kf_map.keys()) if s_sec <= sec <= e_sec for f in faces_for_sec(sec)][:5], mc_gallery
                ) < face_sim - 0.05
            )
            if is_interview and matched_idx is not None and "interview" in allowed_kinds:
                rel_st = sorted_stages[matched_idx]
                int_idx += 1
                out.append({
                    "id": f"interview-{int_idx:02d}",
                    "kind": "interview",
                    "artist": rel_st.get("artist"),
                    "title": f"Interview · {rel_st.get('artist') or rel_st.get('title') or int_idx:02d}",
                    "related_stage_id": rel_st.get("id"),
                    "suggested_start_frame": start_f,
                    "suggested_end_frame": end_f,
                    "start_seconds": round(s_sec, 3),
                    "end_seconds": round(e_sec, 3),
                    "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)], "face_sim": round(face_sim, 3)},
                })
            elif "mc" in allowed_kinds:
                mc_idx += 1
                out.append({
                    "id": f"mc-{mc_idx:02d}",
                    "kind": "mc",
                    "title": f"MC / Talk {mc_idx:02d}",
                    "suggested_start_frame": start_f,
                    "suggested_end_frame": end_f,
                    "start_seconds": round(s_sec, 3),
                    "end_seconds": round(e_sec, 3),
                    "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)], "scene_prediction": pred},
                })
            continue

        # 5) Commercial / Ad Break (>=22s low speech & low music)
        if "ad" in allowed_kinds and g_dur >= 22.0 and (_AD_KEYWORDS.search(ocr_blob) is not None or (mean_sp < 0.16 and mean_m < 0.34)):
            ad_idx += 1
            out.append({
                "id": f"ad-{ad_idx:02d}",
                "kind": "ad",
                "title": f"Ad / Break {ad_idx:02d}",
                "suggested_start_frame": start_f,
                "suggested_end_frame": end_f,
                "start_seconds": round(s_sec, 3),
                "end_seconds": round(e_sec, 3),
                "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)]},
            })

    return out


def _refine_visual_boundary(
    source: Path,
    index: FrameIndex,
    approx_second: float,
    *,
    window: float = 2.4,
    edge: str = "start",
    step_sec: float = 2.0,
    audio_scores: np.ndarray | None = None,
) -> tuple[int, str]:
    """Refine a cliff keyframe boundary using fast GPU-downscaled shot cuts, dissolve strength, scene-checked blackouts & audio slope."""
    center_frame = index.frame_at(max(0.0, min(index.duration, approx_second)))
    eff_win = min(4.0, max(window, step_sec + 1.2))
    back_win = eff_win if edge == "start" else min(2.0, eff_win)
    fwd_win = min(2.0, eff_win) if edge == "start" else eff_win
    start_f = index.frame_at(max(0.0, approx_second - back_win))
    end_f = min(len(index.pts), index.frame_at(min(index.duration, approx_second + fwd_win)) + 1)
    if end_f - start_f <= 2:
        return center_frame, "audio_anchor"

    video = index.video
    codec_name = str(video.get("codec_name") or "").lower()
    pix_fmt = str(video.get("pix_fmt") or "").lower()
    trim_expr = f"settb={index.time_base},trim=start_pts={index.timestamp(start_f)}:end_pts={index.timestamp(end_f)}"
    bounded = bounded_input(source, index, start_f, end_f, preroll=1.2)
    out_flags = ["-fps_mode", "passthrough", "-threads:v", "1", "-f", "rawvideo", "-"]

    raw = b""
    if sys.platform == "darwin" and codec_name in {"h264", "hevc", "mpeg2video"} and pix_fmt in {"yuv420p", "yuv420p10le"}:
        dl_fmt = "p010le" if pix_fmt == "yuv420p10le" else "nv12"
        try:
            vt_cmd = [
                "ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
                "-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld",
                "-threads", "2", *bounded, "-map", f"0:{video['index']}", "-an",
                "-vf", f"{trim_expr},scale_vt=96:54,hwdownload,format={dl_fmt},format=gray",
                *out_flags,
            ]
            raw = subprocess.check_output(vt_cmd)
        except subprocess.CalledProcessError:
            raw = b""

    if not raw:
        try:
            sw_cmd = [
                "ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
                *hardware_accel_input_args(video), "-threads", "2",
                *bounded, "-map", f"0:{video['index']}", "-an",
                "-vf", f"{trim_expr},scale=96:54,format=gray", *out_flags,
            ]
            raw = subprocess.check_output(sw_cmd)
        except subprocess.CalledProcessError:
            try:
                fb_cmd = [
                    "ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-threads", "2",
                    *bounded, "-map", f"0:{video['index']}", "-an",
                    "-vf", f"{trim_expr},scale=96:54,format=gray", *out_flags,
                ]
                raw = subprocess.check_output(fb_cmd)
            except subprocess.CalledProcessError:
                return center_frame, "audio_anchor"

    frame_bytes = 96 * 54
    n_frames = len(raw) // frame_bytes
    if n_frames < 3:
        return center_frame, "audio_anchor"
    arr = np.frombuffer(raw[:n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, frame_bytes).astype(np.float32)
    diffs = np.mean(np.abs(np.diff(arr, axis=0)), axis=1)
    black_mid = detect_scene_checked_blackout(arr)
    if black_mid is not None:
        return min(len(index.pts), start_f + black_mid), "black_transition"

    strong_cuts = np.flatnonzero(diffs >= 16.0)
    if strong_cuts.size > 0:
        if audio_scores is not None and audio_scores.size > 0 and strong_cuts.size > 1:
            stimes = audio_scores[:, 0]
            smusic = np.maximum(audio_scores[:, 1], audio_scores[:, 3])
            sspeech = audio_scores[:, 2]
            best_pos = int(strong_cuts[0])
            best_weight = -1e9
            for local_i in strong_cuts:
                t_cut = index.seconds(min(len(index.pts) - 1, start_f + int(local_i) + 1))
                m_before = (stimes >= t_cut - 1.2) & (stimes < t_cut)
                m_after = (stimes >= t_cut) & (stimes <= t_cut + 1.2)
                if m_before.any() and m_after.any():
                    dm = float(smusic[m_after].mean() - smusic[m_before].mean())
                    ds = float(sspeech[m_after].mean() - sspeech[m_before].mean())
                    audio_bonus = (dm - 0.8 * ds) if edge == "start" else (-dm + 0.8 * ds)
                else:
                    audio_bonus = 0.0
                weight = min(2.0, float(diffs[local_i]) / 22.0) + 1.4 * audio_bonus
                if weight > best_weight:
                    best_weight = weight
                    best_pos = int(local_i)
            return min(len(index.pts), start_f + best_pos + 1), "visual_shot_cut"
        peak = int(np.argmax(diffs))
        return min(len(index.pts), start_f + peak + 1), "visual_shot_cut"

    peak = int(np.argmax(diffs))
    if float(diffs[peak]) >= 14.0:
        return min(len(index.pts), start_f + peak + 1), "visual_shot_cut"
    dissolve = detect_dissolve_peak(arr, span=3)
    if dissolve is not None:
        return min(len(index.pts), start_f + dissolve[0]), "dissolve_transition"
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
    """Analyze any K-pop broadcast, festival, award show, or generic recording with X-Ray cliffs & OCR."""
    if preset not in PROGRAM_PRESETS:
        raise MediaError(f"Unknown program preset: {preset!r}")
    cfg = resolve_preset_config(preset, source.name)
    min_stage = float(cfg["min_stage_seconds"])
    min_mc = float(cfg["min_mc_seconds"])
    warnings: list[str] = []

    # 1 & 2. Run audio classification concurrently with HW-scaled keyframe stream
    music_spans: list[tuple[float, float]] = []
    speech_spans: list[tuple[float, float]] = []
    applause_spans: list[tuple[float, float]] = []
    scores = np.empty((0, 5), dtype=np.float64)
    resolved_audio = "rms-fallback"
    accel_label = active_hardware_decoder_label(index.video)

    def _run_audio_stage() -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]], str, str | None]:
        if not index.audio:
            spans = [(0.0, index.duration)] if index.duration > 0 else []
            return np.empty((0, 5), dtype=np.float64), spans, [], [], "rms-fallback", "Source has no audio track; falling back to single visual range."
        try:
            backend_name = resolve_audio_backend(audio_backend)
            emit(progress, "audio", "started", backend=backend_name, preset=preset, percent=16.0, accel=accel_label)
            sc = classify_sound(source, index, workspace, backend=backend_name)
            m_sp, s_sp, a_sp = _audio_windows_from_scores(sc, min_stage_seconds=min_stage, min_mc_seconds=min_mc)
            emit(
                progress, "audio", "finished", backend=backend_name, percent=34.0, accel=accel_label,
                music_windows_seconds=[[round(s, 2), round(e, 2)] for s, e in m_sp],
                speech_windows_seconds=[[round(s, 2), round(e, 2)] for s, e in s_sp],
            )
            return sc, m_sp, s_sp, a_sp, backend_name, None
        except Exception as exc:
            rms = read_envelope(source, index, workspace)
            m_sp = _audio_windows_from_rms(rms, index.duration, min_stage_seconds=min_stage)
            emit(
                progress, "audio", "finished", backend="rms-fallback", percent=34.0, accel=accel_label,
                music_windows_seconds=[[round(s, 2), round(e, 2)] for s, e in m_sp],
            )
            return np.empty((0, 5), dtype=np.float64), m_sp, [], [], "rms-fallback", f"Audio classifier fallback ({exc}); using RMS energy envelope."

    emit(progress, "proxy", "started", percent=36.0, accel=accel_label)
    with ThreadPoolExecutor(max_workers=2) as par_pool:
        audio_fut = par_pool.submit(_run_audio_stage)
        kf_fut = par_pool.submit(
            _extract_keyframes_stream,
            source, index, workspace, progress=progress, pct_start=36.0, pct_end=58.0,
        )
        scores, music_spans, speech_spans, applause_spans, resolved_audio, audio_warn = audio_fut.result()
        kf_map = kf_fut.result()
    if audio_warn:
        warnings.append(audio_warn)

    kf_secs, kf_feats = _compute_visual_features(kf_map)

    scene_model: FastSceneClassifier | None = load_scene_classifier(vision_backend)
    scene_predictions: dict[str, dict] = {}
    if scene_model is not None and kf_secs:
        all_paths = [kf_map[s] for s in kf_secs]
        for start_i in range(0, len(all_paths), 64):
            preds = scene_model.predict_images(all_paths[start_i:start_i + 64])
            for item in preds:
                scene_predictions[item["path"]] = item
        accel_label = f"{accel_label} · {scene_model.info.get('selected_backend', 'cpu').upper()}"

    emit(progress, "title_scan", "finished", percent=60.0, accel=accel_label,
         processed_frames=len(kf_secs), keyframes_decoded=len(kf_secs))

    # 3. Full-timeline logo-trimmed multi-layout title OCR + OCR stage grouping
    parsed_by_sec = _scan_title_cards(
        kf_map, workspace, ocr, duration=index.duration, progress=progress,
        scores=scores, kf_feats=kf_feats, ocr_regions=cfg.get("ocr_regions"),
    )
    anchors = _group_ocr_stage_runs(parsed_by_sec, music_spans, min_stage_seconds=min_stage)
    watermark_scores = _compute_corner_watermark_scores(kf_map, kf_secs)

    # 4. X-Ray stage similarity cliffs + face-guided Opening Photo & Ending Fairy refinement
    xray_stages = _locate_xray_stage_edges(anchors, kf_secs, kf_feats, scores, index.duration)
    face_cache, mc_gallery, stage_galleries = _extend_stage_edges_with_faces(
        xray_stages, kf_map, kf_secs, kf_feats, scores, speech_spans, index.duration,
    )
    emit(
        progress, "xray", "finished", percent=80.0, accel=accel_label,
        partial_candidates=[{
            "id": f"stage-{i:02d}", "kind": "stage",
            "title": st.get("title"), "artist": st.get("artist"),
            "start_note": st.get("start_note"), "end_note": st.get("end_note"),
            "suggested_start_frame": index.frame_at(st["approx_start"]),
            "suggested_end_frame": min(len(index.pts), max(index.frame_at(st["approx_start"]) + 1, index.frame_at(st["approx_end"]))),
        } for i, st in enumerate(xray_stages, 1)],
    )

    # 5. Fast GPU frame-exact hard-cut boundary refinement
    candidates: list[dict] = []
    frame_count = len(index.pts)
    total_stages = max(1, len(xray_stages))
    emit(progress, "boundaries", "started", count=len(xray_stages) + len(speech_spans), percent=81.0)

    step_sec = 2.0 if index.duration >= 180 else 1.0

    def refine_stage(item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any], int, str, int, str]:
        idx_num, st = item
        sf, sev = _refine_visual_boundary(
            source, index, st["approx_start"], window=1.6, edge="start", step_sec=step_sec, audio_scores=scores,
        )
        ef, eev = _refine_visual_boundary(
            source, index, st["approx_end"], window=1.6, edge="end", step_sec=step_sec, audio_scores=scores,
        )
        return idx_num, st, sf, sev, ef, eev

    with ThreadPoolExecutor(max_workers=min(4, total_stages)) as pool:
        refined_list = list(pool.map(refine_stage, enumerate(xray_stages, 1)))

    for idx, st, start_f, start_ev, end_f, end_ev in refined_list:
        cid = f"stage-{idx:02d}"
        if end_f <= start_f:
            start_f = index.frame_at(st["approx_start"])
            end_f = min(frame_count, max(start_f + 1, index.frame_at(st["approx_end"])))

        artist = st.get("artist")
        title = st.get("title")
        source_ends = (index.duration - index.seconds(end_f)) <= 1.5
        kind = "stage"
        if (
            preset in {"weekly-music", "award-show"}
            and idx == len(xray_stages)
            and len(xray_stages) >= 2
            and any(abs(st["approx_start"] - sp_e) <= 8.0 and (sp_e - sp_s) >= 25.0 for sp_s, sp_e in speech_spans)
            and st["approx_start"] >= index.duration * 0.78
        ):
            kind = "encore"
            cid = "encore-01"

        s_note = f"{st.get('start_note', 'Stage start')} ({start_ev})"
        e_note = f"{st.get('end_note', 'Stage end')} ({end_ev})"
        candidates.append({
            "id": cid,
            "kind": kind,
            "artist": artist,
            "title": title,
            "start_note": s_note,
            "end_note": e_note,
            "suggested_start_frame": start_f,
            "suggested_end_frame": end_f,
            "start_seconds": round(index.seconds(start_f), 3),
            "end_seconds": round(index.seconds(end_f), 3),
            "source_ends_during_clip": source_ends,
            "evidence": {
                "anchor_type": st.get("anchor_type"),
                "card_span": [round(st["card_first"], 1), round(st["card_last"], 1)],
                "start_evidence": start_ev,
                "end_evidence": end_ev,
                "xray_curve": st.get("xray_curve", []),
                "ocr_lines": st.get("ocr_lines", [])[:8],
            },
        })
        pct = 81.0 + 16.0 * (idx / total_stages)
        emit(progress, "boundaries", "running", percent=round(pct, 1),
             stages_examined=idx, total_stages=total_stages, clip_id=cid,
             keyframes_decoded=len(kf_secs),
             latest_ocr_text=f"{artist} - {title}" if (artist and title) else (title or artist or ""),
             partial_candidates=[{
                 "id": c["id"], "kind": c["kind"], "title": c.get("title"), "artist": c.get("artist"),
                 "start_note": c.get("start_note"), "end_note": c.get("end_note"),
                 "suggested_start_frame": c["suggested_start_frame"], "suggested_end_frame": c["suggested_end_frame"],
             } for c in candidates])

    # Add non-overlapping classified inter-stage & trailing blocks (Complete Award, Encore, VCR, Interview, MC, Ad)
    gap_candidates = _classify_inter_stage_gaps(
        source, index, candidates, scores, kf_map, parsed_by_sec, scene_predictions,
        face_cache, stage_galleries, mc_gallery, applause_spans, preset=preset,
        watermark_scores=watermark_scores, supported_kinds=cfg.get("supported_kinds"),
    )
    candidates.extend(gap_candidates)

    candidates.sort(key=lambda item: item["suggested_start_frame"])

    # Persist structured X-Ray multi-modal telemetry (workspace/xray.json) for Studio Inspector UI
    xray_samples: list[dict[str, Any]] = []
    if kf_secs:
        stimes = scores[:, 0] if scores.size > 0 else np.empty(0)
        sample_grid = kf_secs[::max(1, len(kf_secs) // 400)]
        for sec in sample_grid:
            m_val, sp_val, sng_val = 0.0, 0.0, 0.0
            if stimes.size > 0:
                near = (stimes >= sec - 1.5) & (stimes <= sec + 1.5)
                if near.any():
                    m_val = round(float(scores[near, 1].mean()), 3)
                    sp_val = round(float(scores[near, 2].mean()), 3)
                    sng_val = round(float(scores[near, 3].mean()), 3)
            spred = scene_predictions.get(str(kf_map[sec]))
            art, tit, _ = parsed_by_sec.get(sec, (None, None, []))
            xray_samples.append({
                "t": round(float(sec), 2),
                "music": m_val,
                "speech": sp_val,
                "singing": sng_val,
                "scene": spred.get("label") if spred else None,
                "watermark": watermark_scores.get(sec),
                "face_count": len(face_cache.get(sec, [])),
                "ocr": f"{art} - {tit}" if (art and tit) else (tit or art),
            })
    xray_payload = {
        "schema": "autocut.xray.v1",
        "detector": f"universal:{preset}",
        "duration_seconds": round(index.duration, 3),
        "frame_count": frame_count,
        "samples": xray_samples,
        "segments": [
            {
                "id": c["id"],
                "kind": c["kind"],
                "start_seconds": c.get("start_seconds"),
                "end_seconds": c.get("end_seconds"),
                "evidence": c.get("evidence"),
            }
            for c in candidates
        ],
    }
    try:
        write_json(workspace / "xray.json", xray_payload)
    except OSError:
        pass

    emit(progress, "boundaries", "finished", count=len(candidates), percent=98.0,
         keyframes_decoded=len(kf_secs), xray_path=str((workspace / "xray.json").resolve()))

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
