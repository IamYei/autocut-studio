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
    "mbc", "uhd", "live", "lve", "sbs", "kbs", "kbs2", "mnet", "mnel", "minet", "nanet",
    "jtbc", "tvn", "ubc", "hd", "4k", "8k", "uhdsbs", "uhesbs", "whdsbs", "dhdsbs",
    "whdkbs", "whdkbs2", "wdkbs", "wdkbsq", "kbs2hd", "sbshd", "mbchd", "mbcuhd",
    "show", "all", "12", "15", "19", "쇼", "음악중심", "쇼음악중심", "인기가요", "뮤직뱅크", "엠카운트다운",
    "더쇼", "쇼챔피언", "생방송", "샘비숭", "본방송", "실시간", "문자투표", "앱투표", "투표", "순위", "후보",
    "1위", "mc", "vcr", "comeback", "comebackstage", "hotdebut", "debutstage", "debut",
    "goodbye", "goodbyestage", "specialstage", "special", "firststage", "unitstage", "solostage",
    "encore", "최초공개", "컴백", "컴백스페셜", "핫데뷔", "데뷔", "굿바이", "스페셜스테이지", "스페셜",
    "인기가요차트", "인기기요차트", "entry", "new", "count", "doun", "down", "botm", "boin", "domn", "couat", "court",
    "뮤크", "사막방송중", "자막방송중", "자막방송", "화면해설", "지니뮤직", "genie", "studios", "prism",
    "eoiu", "eotu", "eoeu", "si03", "siq3", "ue03", "ox", "oz", "ozks", "zas", "oㅈ", "도",
    "musie", "music", "stac", "od", "you", "ht", "att", "batt", "cne", "stcu", "voh",
    "연출", "자막", "행정", "전기효과", "미술", "미술지원", "소도구", "조명", "음향", "촬영", "편집", "제작", "기획",
}
_OCR_NOISE_PATTERNS = re.compile(
    r"(?:생방송\s*앱\s*투표|(?:실|신|삼)시간\s*[앱업]\s*.{1,3}표|.{1,2}시간\s*[앱업]\s*.{1,2}표\s*진.{1,2}|문자\s*투표|"
    r"[uwde]?hd\s*sbs|mbc\s*uhd|[uw]?hd\s*kbs|kbs\s*2?tv|이시각\s*사전\s*투표|사전\s*투표율|"
    r"간접.?가상광고|잠시\s*후\s*계속|다음\s*시간에|\d+월\s*\d+일\s*\(.?\)\s*방송|"
    r"시각장애인|청각장애인|각장애인을|자막방송|화면해설|행동요령|guidelines\s+hikers|"
    r"special\s*stage|come\s*back(?:\s*stage)?|hot\s*debut|debut\s*stage|goodbye\s*stage|최초\s*공개|"
    r"인기[가기]요\s*차트|지니\s*뮤직|카메라\s*퍼스트|전식\s*감독|"
    r"작사\s*[•·|l:/]|작곡\s*[•·|l:/]|편곡\s*[•·|l:/]|미술지원|소도구|특수효과|카메라|"
    r"^\[[^\]]{1,16}\]$|"
    r"유료\s*\d+원|#\d{3,5}|^\d[\d:.,/% ]*$)",
    re.IGNORECASE,
)
_LEADING_SHOW_PREFIX = re.compile(
    r"^(?:(?:(?:쇼!?\s*)?음\s*중|쇼!?\s*음악중심|인기가요|뮤직뱅크|엠카운트다운|쇼챔피언|더쇼|SHOW!?\s*)\s*)+",
    re.IGNORECASE,
)
_LEADING_OCR_GARBAGE = re.compile(
    r"^(?:유[⑥6]|E[o0]주|[①-⑳◉◎○●@©®#]+\s*|"
    r"(?:O[ㅈ즈xXzZnN]|HO[NZX]|대OX|페ON|즙OZ|뮤미O|미O|ㅁO|AR\s*D|R\s*D\s*O?|#A)\s*[•·]?\s+|"
    r"@Z[sS]?\s+|®\s*Z\s+)+"
)
_VOTING_TICKER_PATTERN = re.compile(
    r"(?:생방송\s*앱\s*투표|실시간\s*앱\s*투표|신시간\s*앱\s*[투두후]표|문자\s*투표|1위\s*후보|투표\s*현황|앱\s*투표|이시각\s*사전\s*투표)",
    re.IGNORECASE,
)
_CREDIT_LINE_PATTERN = re.compile(
    r"(?:작사|작곡|편곡|lyrics\s*[:/]|composed\s*by|arranged\s*by|作词|作曲|作詞)",
    re.IGNORECASE,
)
_ARTIST_PAREN_PATTERN = re.compile(r"([A-Za-z0-9가-힣&.\- ]{1,24}\([A-Za-z0-9가-힣&.\- ]{2,24}\))$")


def _clean_ocr_text(raw: str) -> str:
    text = " ".join((raw or "").strip().split())
    if not text:
        return ""
    text = _LEADING_OCR_GARBAGE.sub("", text).strip()
    text = _LEADING_SHOW_PREFIX.sub("", text).strip()
    # Normalize OCR bracket typo like "RESCENE(리센느]" or "아일릿[ILLIT)" -> "(...)"
    text = re.sub(r"\[([A-Za-z0-9가-힣&.\- ]{2,20})\)", r"(\1)", text)
    text = re.sub(r"\(([A-Za-z0-9가-힣&.\- ]{2,20})\]", r"(\1)", text)
    text = re.sub(r"\[([A-Za-z0-9가-힣&.\- ]{2,20})\]$", r"(\1)", text) if re.search(r"[A-Za-z가-힣]\s*\[", text) else text
    # Strip edge punctuation, but NEVER eat closing ')' if '(' exists inside!
    text = text.strip("•·|/-—–<>◉◎○●\"'=#* ")
    while text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    if text.count("(") > text.count(")"):
        text = text + ")"
    return text


def _dedupe_artist_from_title(artist: str | None, title: str | None) -> tuple[str | None, str | None]:
    """Remove redundant artist copies concatenated onto the start or end of a song title."""
    if not artist or not title:
        return artist, title
    a_clean = artist.strip()
    t_clean = title.strip()
    na, nt = _norm_key(a_clean), _norm_key(t_clean)
    if na == nt:
        return a_clean, None
    # Check exact substring strip (either full artist string or main name before '(')
    variants = [a_clean]
    if "(" in a_clean:
        base_a = a_clean.split("(", 1)[0].strip()
        inner_a = a_clean.split("(", 1)[1].rstrip(")").strip()
        if len(base_a) >= 2:
            variants.append(base_a)
        if len(inner_a) >= 2:
            variants.append(inner_a)
    for var in variants:
        if len(var) < 2:
            continue
        pat_end = re.compile(r"[\s|·•\-]*" + re.escape(var) + r"\s*$", re.IGNORECASE)
        m_end = pat_end.search(t_clean)
        if m_end and m_end.start() >= 2:
            cand = t_clean[:m_end.start()].strip(" |·•-/—–")
            if cand and not _is_broadcast_noise(cand):
                return a_clean, cand
        pat_start = re.compile(r"^\s*" + re.escape(var) + r"[\s|·•\-]+", re.IGNORECASE)
        m_start = pat_start.match(t_clean)
        if m_start and len(t_clean) - m_start.end() >= 2:
            cand = t_clean[m_start.end():].strip(" |·•-/—–")
            if cand and not _is_broadcast_noise(cand):
                return a_clean, cand
    # Reject near-identical OCR typos of the artist name itself (e.g. "KOIKEYZ" vs "KO1KEYZ")
    if min(len(na), len(nt)) >= 4 and abs(len(na) - len(nt)) <= 2 and SequenceMatcher(None, na, nt).ratio() >= 0.80:
        return a_clean, None
    return a_clean, t_clean


def _extract_credit_anchored_title(
    lines: list[dict],
    *,
    known_artist: str | None = None,
) -> tuple[str | None, str | None]:
    """Locate universal songwriting credit lines (작사/작곡/편곡/Lyrics) and read the song title & artist right above."""
    if not lines:
        return None, None
    credit_lines = [
        ln for ln in lines
        if float(ln.get("confidence", 1.0)) >= 0.30 and _CREDIT_LINE_PATTERN.search(str(ln.get("text") or ""))
    ]
    if not credit_lines:
        return None, None

    # Use the highest-confidence credit line as geometric anchor (Apple Vision y is bottom-up [0..1])
    # Skip composer continuation lines (e.g. "Rizin (ARTiffect), 329 (ARTiffect)" / "UM SEJUNG(153/Joombas), Kang ...")
    composer_cont = re.compile(r"(?:\([^)]*(?:joombas|artiffect|muze|plnt|lalala|monotree|153|cube|sm|yg|jyp|hybe|starship)[^)]*\)|,\s*[A-Za-z0-9가-힣 ]+\([^)]+\)|\b외\s*$|:\s*\S+,\s*\S+)", re.IGNORECASE)
    anchor = max(credit_lines, key=lambda ln: float(ln.get("confidence", 0.0)))
    ay = float(anchor.get("y", 0.14))
    ax = float(anchor.get("x", 0.45))

    above: list[tuple[float, float, str]] = []
    for ln in lines:
        if ln is anchor or float(ln.get("confidence", 1.0)) < 0.32:
            continue
        raw = str(ln.get("text") or "").strip()
        if not raw or _CREDIT_LINE_PATTERN.search(raw) or composer_cont.search(raw):
            continue
        ly = float(ln.get("y", 0.0))
        lx = float(ln.get("x", 0.0))
        dy = ly - ay
        # Directly above the credit bar (within +0.012..+0.13 vertical, horizontally aligned)
        if 0.012 <= dy <= 0.13 and (ax - 0.18) <= lx <= (ax + 0.48):
            cleaned = _clean_ocr_text(raw)
            if cleaned and not _is_broadcast_noise(cleaned):
                above.append((lx, ly, cleaned))

    if not above:
        return None, None

    # Group tokens on the nearest horizontal band right above the credit line
    min_dy = min(y - ay for _, y, _ in above)
    band = sorted([(x, y, txt) for x, y, txt in above if (y - ay) <= min_dy + 0.035], key=lambda t: t[0])
    if not band:
        return None, None

    # Handle vertically stacked 2-row intro cards (Title on upper row, Artist on lower row above credits)
    if len(band) == 1 and len(above) >= 2:
        upper_rows = sorted(
            [(x, y, txt) for x, y, txt in above if y > band[0][1] + 0.012 and (y - band[0][1]) <= 0.085],
            key=lambda t: (t[1] - band[0][1], t[0]),
        )
        if upper_rows:
            band = [upper_rows[0], band[0]]

    if len(band) >= 2:
        left_txt = band[0][2]
        right_txt = band[-1][2]
        if known_artist:
            ka = _norm_key(known_artist)
            lk, rk = _norm_key(left_txt), _norm_key(right_txt)
            if SequenceMatcher(None, ka, rk).ratio() >= SequenceMatcher(None, ka, lk).ratio():
                art_out = known_artist if len(known_artist) >= len(right_txt) else right_txt
                return _dedupe_artist_from_title(art_out, left_txt)
            art_out = known_artist if len(known_artist) >= len(left_txt) else left_txt
            return _dedupe_artist_from_title(art_out, right_txt)
        # Without known_artist, parenthetical Alias token (e.g. "RESCENE(리센느)") is usually the artist
        if "(" in right_txt and "(" not in left_txt:
            return _dedupe_artist_from_title(right_txt, left_txt)
        if "(" in left_txt and "(" not in right_txt:
            return _dedupe_artist_from_title(left_txt, right_txt)
        return _dedupe_artist_from_title(right_txt, left_txt)

    single = band[0][2]
    if known_artist:
        art_out, tit_out = _dedupe_artist_from_title(known_artist, single)
        if tit_out is None:
            return art_out, None
        if tit_out != single:
            return art_out, tit_out
        # Fuzzy strip if OCR had slight typo on known_artist at end of "Title Artist"
        parts = single.split()
        if len(parts) >= 2:
            for k in range(1, min(4, len(parts))):
                tail = " ".join(parts[-k:])
                if SequenceMatcher(None, _norm_key(known_artist), _norm_key(tail)).ratio() >= 0.68:
                    cand_tit = " ".join(parts[:-k]).strip(" |·•-/—–")
                    if cand_tit and not _is_broadcast_noise(cand_tit):
                        return known_artist, cand_tit
        return _dedupe_artist_from_title(known_artist, single)

    m_paren = _ARTIST_PAREN_PATTERN.search(single)
    if m_paren and m_paren.start() >= 2:
        tit_part = single[:m_paren.start()].strip(" |·•-/—–")
        art_part = m_paren.group(1).strip()
        if tit_part and not _is_broadcast_noise(tit_part):
            return art_part, tit_part
    return None, single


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
    # Reject fuzzy OCR typos of broadcast status badges (e.g. "HOLIEBUT" -> "hotdebut", "COMERACK" -> "comeback")
    if compact.isascii() and 5 <= len(compact) <= 14:
        for badge in ("hotdebut", "comeback", "specialstage", "goodbye", "comebackstage", "debutstage"):
            if SequenceMatcher(None, compact, badge).ratio() >= 0.72:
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


def _compute_visual_novelty(kf_secs: list[int], kf_feats: np.ndarray, *, half_win: int = 6) -> np.ndarray:
    """Compute checkerboard self-similarity novelty scores across keyframe feature embeddings."""
    n = len(kf_secs)
    if n < 2 * half_win + 2 or kf_feats.size == 0:
        return np.zeros(n, dtype=np.float32)
    feats = np.nan_to_num(kf_feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    novelty = np.zeros(n, dtype=np.float32)
    for i in range(half_win, n - half_win):
        pre = feats[i - half_win:i].mean(axis=0)
        post = feats[i:i + half_win].mean(axis=0)
        pn = float(np.linalg.norm(pre))
        qn = float(np.linalg.norm(post))
        if pn > 1e-6 and qn > 1e-6:
            sim = float(np.dot(pre, post) / (pn * qn))
            novelty[i] = max(0.0, 1.0 - sim)
    return novelty


def _split_long_music_span(
    span: tuple[float, float],
    scores: np.ndarray,
    *,
    min_stage_seconds: float,
    max_single_stage: float = 270.0,
    kf_secs: list[int] | None = None,
    visual_novelty: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Split back-to-back or over-long music blocks using applause/speech dips + visual novelty peaks."""
    start, end = span
    dur = end - start
    if dur < max(min_stage_seconds * 2.0 + 10.0, 155.0):
        return [span]

    times = scores[:, 0] if scores.size > 0 else np.empty(0)
    splits: list[float] = []
    min_sep = max(80.0, min_stage_seconds * 1.8)

    if scores.size > 0 and dur > max_single_stage:
        singing = scores[:, 3]
        music = np.maximum(scores[:, 1], singing)
        speech = scores[:, 2]
        applause = scores[:, 4]
        boundary_score = music - 0.65 * speech - 0.55 * applause
        mask = (times >= start + min_stage_seconds) & (times <= end - min_stage_seconds)
        cand_idxs = np.flatnonzero(mask)
        for idx in sorted(cand_idxs, key=lambda i: float(boundary_score[i])):
            t = float(times[idx])
            if float(boundary_score[idx]) > 0.38 and dur < 480.0:
                break
            if any(abs(t - prev) < min_sep for prev in splits):
                continue
            if (t - start) < min_stage_seconds or (end - t) < min_stage_seconds:
                continue
            splits.append(t)

    # Also split >=155s continuous music spans when a strong visual scene/palette shift occurs
    # alongside a local singing dip or applause surge (captures back-to-back stages with missed title cards).
    if kf_secs and visual_novelty is not None and len(kf_secs) == len(visual_novelty) and visual_novelty.size >= 8:
        k_arr = np.asarray(kf_secs, dtype=np.float32)
        nz = visual_novelty[visual_novelty > 0]
        med_nov = float(np.median(nz)) if nz.size > 0 else 0.0
        std_nov = float(np.std(nz)) if nz.size > 0 else 0.0
        in_span = np.flatnonzero((k_arr >= start + min_stage_seconds) & (k_arr <= end - min_stage_seconds))
        for i in sorted(in_span, key=lambda j: -float(visual_novelty[j])):
            nov = float(visual_novelty[i])
            z = (nov - med_nov) / max(0.03, std_nov)
            if nov < 0.18 or z < 1.35:
                break
            t = float(k_arr[i])
            if any(abs(t - prev) < min_sep for prev in splits):
                continue
            if (t - start) < min_stage_seconds or (end - t) < min_stage_seconds:
                continue
            audio_dip = True
            if scores.size > 0:
                near = (times >= t - 5.0) & (times <= t + 5.0)
                if near.any():
                    min_m = float(np.minimum(scores[near, 1], np.maximum(0.0, 1.0 - scores[near, 2])).min())
                    max_ap = float(scores[near, 4].max())
                    max_sp = float(scores[near, 2].max())
                    audio_dip = (min_m < 0.65) or (max_ap >= 0.25) or (max_sp >= 0.18) or (nov >= 0.30)
            if audio_dip:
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
    split_long: bool = True,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]]]:
    """Segment timeline into music, speech, and applause intervals, separating BGM-backed MC/Award speech from stages."""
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

    if len(times) >= 5:
        kernel5 = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
        speech_sm = np.convolve(np.pad(speech, 2, mode="edge"), kernel5, mode="valid")
        sing_sm = np.convolve(np.pad(singing, 2, mode="edge"), kernel5, mode="valid")
        music_sm = np.convolve(np.pad(music, 2, mode="edge"), kernel5, mode="valid")
    elif len(times) >= 3:
        kernel3 = np.array([0.25, 0.50, 0.25], dtype=np.float64)
        speech_sm = np.convolve(np.pad(speech, 1, mode="edge"), kernel3, mode="valid")
        sing_sm = np.convolve(np.pad(singing, 1, mode="edge"), kernel3, mode="valid")
        music_sm = np.convolve(np.pad(music, 1, mode="edge"), kernel3, mode="valid")
    else:
        speech_sm, sing_sm, music_sm = speech, singing, music

    # Rap/hip-hop K-pop verses (e.g. aespa - LEMONADE) have high speech (0.55-0.82) BUT sustained
    # music (>=0.46) and singing (>=0.25). True BGM-backed MC/Interview/Award talk has sing_sm < 0.24!
    rap_music_shield = (music_sm >= 0.46) & (sing_sm >= 0.25)
    speech_dominant = (
        (
            ((speech_sm >= 0.38) & (speech_sm >= sing_sm + 0.12) & (sing_sm < 0.25))
            | ((speech >= 0.48) & (singing < 0.24) & (music < 0.55))
            | ((speech >= 0.62) & (singing < 0.18) & (sing_sm < 0.24))
        )
        & (~rap_music_shield)
    )
    music_active = (
        (~speech_dominant)
        & ((music >= 0.36) | (singing >= 0.28) | ((music >= 0.24) & (applause >= 0.30)))
        & ((singing >= 0.22) | (sing_sm >= 0.25) | ((music - speech) >= 0.14) | (applause >= 0.30))
    )
    speech_active = (speech >= 0.28) & ((speech >= singing + 0.08) | (speech >= music * 0.62)) & (singing < 0.42)
    applause_active = applause >= 0.35

    def _collect_runs(mask: np.ndarray) -> list[tuple[float, float]]:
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
        return raw

    # Speech-guarded music merging: bridge short <=5.0s rap/beat dips freely without gluing back-to-back songs (>5.5s pauses)
    raw_music = _collect_runs(music_active)
    merged_music: list[tuple[float, float]] = []
    for s, e in raw_music:
        if not merged_music:
            merged_music.append((s, e))
            continue
        ps, pe = merged_music[-1]
        gap = s - pe
        if gap <= 5.0:
            merged_music[-1] = (ps, max(pe, e))
        elif gap <= 7.5:
            in_gap = (times >= pe) & (times <= s)
            gap_sp = float(speech[in_gap].mean()) if in_gap.any() else 0.0
            gap_m = float(music[in_gap].mean()) if in_gap.any() else 0.0
            if gap_sp < 0.35 and gap_m >= 0.25:
                merged_music[-1] = (ps, max(pe, e))
            else:
                merged_music.append((s, e))
        elif gap <= 14.0:
            in_gap = (times >= pe) & (times <= s)
            gap_sp = float(speech[in_gap].mean()) if in_gap.any() else 0.0
            gap_m = float(music[in_gap].mean()) if in_gap.any() else 0.0
            gap_sg_max = float(singing[in_gap].max()) if in_gap.any() else 0.0
            if gap_m >= 0.58 and (gap_sp < 0.65 or gap_sg_max >= 0.20):
                merged_music[-1] = (ps, max(pe, e))
            else:
                merged_music.append((s, e))
        else:
            merged_music.append((s, e))
    for s, e in merged_music:
        if e - s >= min_stage_seconds:
            music_spans.append((s, e))

    for mask, target, merge_gap, min_dur in (
        (speech_active, speech_spans, 4.0, min_mc_seconds),
        (applause_active, applause_spans, 2.5, 1.5),
    ):
        for s, e in _merge_intervals(_collect_runs(mask), merge_gap):
            if e - s >= min_dur:
                target.append((s, e))

    if split_long:
        split_music: list[tuple[float, float]] = []
        for sp in music_spans:
            split_music.extend(_split_long_music_span(sp, scores, min_stage_seconds=min_stage_seconds, max_single_stage=300.0))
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
    """Single-pass hardware-scaled keyframe sampler across the source (interlaced-safe & GOP-aware)."""
    kf_dir = workspace / "universal-keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, float(index.duration))
    step_sec = 2 if duration >= 180 else 1

    meta_marker = kf_dir / ".done.txt"
    existing = sorted(kf_dir.glob("kf_*.jpg"))
    if meta_marker.is_file() and existing and meta_marker.read_text(encoding="utf-8") == f"{step_sec}:{int(duration)}:{width}":
        out_map = {int(p.stem.split("_")[1]) * step_sec: p for p in existing if "_" in p.stem}
        emit(progress, "proxy", "running", percent=pct_end, keyframes_decoded=len(out_map),
             preview_frame_path=str(existing[-1]), accel=active_hardware_decoder_label(index.video))
        return out_map

    for old in existing:
        old.unlink(missing_ok=True)

    video = index.video
    codec_name = str(video.get("codec_name") or "").lower()
    pix_fmt = str(video.get("pix_fmt") or "").lower()
    field_order = str(video.get("field_order") or "").lower()
    interlaced = field_order in {"tt", "bb", "tb", "bt"}
    vidx = video["index"]
    pattern = str(kf_dir / "kf_%06d.jpg")
    accel_label = active_hardware_decoder_label(video)

    # Only use -skip_frame nokey on progressive streams whose median keyframe spacing <= step_sec
    median_gop = 999.0
    if len(index.keyframes) >= 2:
        kf_times = [index.seconds(k) for k in index.keyframes[:min(256, len(index.keyframes))]]
        diffs = np.diff(kf_times)
        if diffs.size > 0:
            median_gop = float(np.median(diffs))
    safe_nokey = (not interlaced) and (median_gop <= step_sec + 0.35)

    vt_scale_ok = (
        (not interlaced)
        and sys.platform == "darwin"
        and codec_name in {"h264", "hevc", "mpeg2video"}
        and pix_fmt in {"yuv420p", "yuv420p10le"}
    )

    def run_stream(extra_in: list[str], vf_expr: str, use_nokey: bool) -> None:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-progress", "pipe:1",
            *extra_in, *(["-skip_frame", "nokey"] if use_nokey else []),
            "-threads", "2", "-i", str(source),
            "-map", f"0:{vidx}", "-an", "-sn",
            "-vf", vf_expr, "-q:v", "5", "-threads:v", "2", "-start_number", "0", "-y", pattern,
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

    deint_prefix = "yadif=0:-1:0," if interlaced else ""
    sw_vf = f"setpts=PTS-STARTPTS,{deint_prefix}fps=1/{step_sec}:round=near,scale=w='min({width},iw)':h=-2"
    hw_args = [] if interlaced else hardware_accel_input_args(video)
    succeeded = False

    if vt_scale_ok:
        dl_fmt = "p010le" if pix_fmt == "yuv420p10le" else "nv12"
        src_w = int(video.get("width") or 1920)
        src_h = int(video.get("height") or 1080)
        scale_h = max(64, (round(min(width, src_w) * src_h / max(1, src_w)) // 2) * 2)
        scale_w = max(64, (min(width, src_w) // 2) * 2)
        vt_vf = f"setpts=PTS-STARTPTS,fps=1/{step_sec}:round=near,scale_vt={scale_w}:{scale_h},hwdownload,format={dl_fmt}"
        try:
            run_stream(["-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"], vt_vf, use_nokey=safe_nokey)
            succeeded = True
        except subprocess.CalledProcessError:
            for old in kf_dir.glob("kf_*.jpg"):
                old.unlink(missing_ok=True)

    if not succeeded and hw_args:
        try:
            run_stream(hw_args, sw_vf, use_nokey=safe_nokey)
            succeeded = True
        except subprocess.CalledProcessError:
            for old in kf_dir.glob("kf_*.jpg"):
                old.unlink(missing_ok=True)

    if not succeeded:
        accel_label = "CPU"
        run_stream([], sw_vf, use_nokey=safe_nokey)

    frames = sorted(kf_dir.glob("kf_*.jpg"))
    if not frames:
        run_stream([], sw_vf, use_nokey=False)
        frames = sorted(kf_dir.glob("kf_*.jpg"))

    out_map = {int(p.stem.split("_")[1]) * step_sec: p for p in frames if "_" in p.stem}
    if out_map:
        meta_marker.write_text(f"{step_sec}:{int(duration)}:{width}", encoding="utf-8")
        emit(progress, "proxy", "running", percent=pct_end, keyframes_decoded=len(out_map),
             preview_frame_path=str(frames[-1]), accel=accel_label)
    return out_map


def _extract_crisp_frames_at(
    source: Path,
    index: FrameIndex,
    seconds_list: list[int],
    workspace: Path,
    *,
    max_width: int = 1920,
) -> dict[int, Path]:
    """Extract targeted crisp deinterlaced Full-HD frames at selected seconds for high-accuracy OCR."""
    if not seconds_list or not source.is_file() or not index.video:
        return {}
    crisp_dir = workspace / "universal-crisp-frames"
    crisp_dir.mkdir(parents=True, exist_ok=True)
    field_order = str(index.video.get("field_order") or "").lower()
    interlaced = field_order in {"tt", "bb", "tb", "bt"}
    deint = "yadif=0:-1:0," if interlaced else ""
    vf_expr = f"{deint}scale=w='min({max_width},iw)':h=-2"
    vidx = index.video["index"]
    unique_secs = sorted({max(0, min(int(index.duration) - 1, int(s))) for s in seconds_list if 0 <= s < index.duration})

    def grab_one(sec: int) -> tuple[int, Path | None]:
        out = crisp_dir / f"c_{sec:06d}.jpg"
        if out.is_file() and out.stat().st_size > 1024:
            return sec, out
        cmd = [
            "ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
            "-ss", f"{float(sec):.3f}", "-i", str(source),
            "-map", f"0:{vidx}", "-an", "-sn", "-frames:v", "1",
            "-vf", vf_expr, "-q:v", "2", "-y", str(out),
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=12)
            if proc.returncode == 0 and out.is_file() and out.stat().st_size > 1024:
                return sec, out
        except (subprocess.SubprocessError, OSError):
            pass
        return sec, None

    out_map: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for sec, path in pool.map(grab_one, unique_secs):
            if path is not None:
                out_map[sec] = path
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
                # On "Title | Artist(Alias)" badges (e.g. "Why | 니나(NINA)"), flip so artist is Artist(Alias)
                if sep == " | " and "(" in right and "(" not in left:
                    return _dedupe_artist_from_title(right, left)
                return _dedupe_artist_from_title(left, right)

    if len(texts) >= 2:
        return _dedupe_artist_from_title(texts[1], texts[0])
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
    return_all_text: bool = False,
) -> dict[int, tuple[str | None, str | None, list[dict]]] | tuple[dict[int, tuple[str | None, str | None, list[dict]]], dict[int, list[dict]]]:
    """Show-agnostic 4-zone OCR with high-res Sobel text-energy gate & SHA256 cache."""
    if ocr is None or not kf_map:
        return ({}, {}) if return_all_text else {}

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

    tl_box = (ocr_regions or {}).get("top_left", [0.02, 0.22, 0.08, 0.48])
    tr_box = (ocr_regions or {}).get("top_right", [0.02, 0.22, 0.52, 0.95])
    lt_box = (ocr_regions or {}).get("lower_third", [0.66, 0.94, 0.04, 0.74])
    br_box = (ocr_regions or {}).get("bottom_right", [0.70, 0.95, 0.52, 0.96])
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

        scene_changed = scene_deltas[idx_s] >= 0.05 or idx_s == 0
        audio_active = True
        if scores is not None and scores.size > 0 and idx_s % 2 != 0:
            stimes = scores[:, 0]
            near = (stimes >= sec - 3.0) & (stimes <= sec + 3.0)
            if near.any():
                audio_active = float(np.maximum(scores[near, 1], np.maximum(scores[near, 2], scores[near, 3])).max()) >= 0.18

        regions = (
            ("top_left", img[int(h * tl_box[0]):int(h * tl_box[1]), int(w * tl_box[2]):int(w * tl_box[3])]),
            ("top_right", img[int(h * tr_box[0]):int(h * tr_box[1]), int(w * tr_box[2]):int(w * tr_box[3])]),
            ("lower_third", img[int(h * lt_box[0]):int(h * lt_box[1]), int(w * lt_box[2]):int(w * lt_box[3])]),
            ("bottom_right", img[int(h * br_box[0]):int(h * br_box[1]), int(w * br_box[2]):int(w * br_box[3])]),
        )
        for region_name, crop_bgr in regions:
            if crop_bgr.size == 0:
                continue
            gray_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            # Evaluate Sobel text energy at 160x48 so thin/subtle broadcast overlays aren't erased
            sig = cv2.resize(gray_crop, (160, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
            if float(sig.std()) < 11.0:
                continue
            gx = np.abs(cv2.Sobel(sig, cv2.CV_32F, 1, 0, ksize=3))
            mean_gx = float(np.mean(gx))
            p95_gx = float(np.percentile(gx, 95))
            if mean_gx < 5.5 and p95_gx < 28.0:
                continue
            # Even during silent slates / ballad intros, strong crisp text edges bypass audio gating
            if not audio_active and not scene_changed and p95_gx < 35.0:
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
        adaptive_timeout = max(90, min(320, int(round(max(1, len(jobs)) * 0.45)) + 30))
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

    for (sec, region_name), src_sec in alias_to_prev.items():
        src_lines = per_sec_regions.get(src_sec, {}).get(region_name)
        if src_lines and region_name not in per_sec_regions.get(sec, {}):
            per_sec_regions.setdefault(sec, {})[region_name] = src_lines

    parsed_by_sec: dict[int, tuple[str | None, str | None, list[dict]]] = {}
    raw_all_by_sec: dict[int, list[dict]] = {}
    for sec in sorted(per_sec_regions.keys()):
        reg_map = per_sec_regions[sec]
        combined_lines: list[dict] = []
        best_pair: tuple[str | None, str | None] = (None, None)
        best_lines: list[dict] = []
        best_score = -1
        for region_name in ("top_left", "top_right", "lower_third", "bottom_right"):
            lines = reg_map.get(region_name, [])
            if not lines:
                continue
            combined_lines.extend(lines)
            art, tit = _parse_ocr_title_artist(
                lines, reject_voting_context=(region_name in {"lower_third", "bottom_right"}),
            )
            zone_bonus = 1 if region_name in {"top_left", "top_right"} else 0
            base_score = 4 if (art and tit) else (2 if (art or tit) else 0)
            score = base_score + zone_bonus
            if score > best_score and (art or tit):
                best_score = score
                best_pair = (art, tit)
                best_lines = lines
        if combined_lines:
            raw_all_by_sec[sec] = combined_lines
        if best_pair[0] or best_pair[1]:
            parsed_by_sec[sec] = (best_pair[0], best_pair[1], best_lines)
            art, tit = best_pair
            latest_text = f"{art} - {tit}" if (art and tit) else (tit or art or "")

    emit(progress, "ocr", "finished", submitted=len(jobs), reads=len(raw_ocr),
         ocr_lines_read=total_lines, latest_ocr_text=latest_text, percent=76.0)
    if return_all_text:
        return parsed_by_sec, raw_all_by_sec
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
        if any(sim(xa, xb) >= 0.72 for xa in tokens_a for xb in tokens_b):
            return True

    # Two-field match: allow matching primary identity unless BOTH have distinct long (>=5 char) secondary fields
    if tit_a and tit_b and sim(tit_a, tit_b) >= 0.70:
        if not art_a or not art_b or sim(art_a, art_b) >= 0.42 or min(len(art_a), len(art_b)) <= 4:
            return True
    if art_a and art_b and len(art_a) >= 2 and sim(art_a, art_b) >= 0.72:
        if not tit_a or not tit_b or sim(tit_a, tit_b) >= 0.42 or min(len(tit_a), len(tit_b)) <= 4:
            return True
    if tit_a and art_b and len(tit_a) >= 3 and sim(tit_a, art_b) >= 0.72:
        if not art_a or not tit_b or sim(art_a, tit_b) >= 0.45 or min(len(art_a), len(tit_b)) <= 4:
            return True
    if art_a and tit_b and len(art_a) >= 3 and sim(art_a, tit_b) >= 0.72:
        if not tit_a or not art_b or sim(tit_a, art_b) >= 0.45 or min(len(tit_a), len(art_b)) <= 4:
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

    # Pre-interpolate audio music, speech & singing arrays aligned to kf_secs
    kf_music = np.full(len(kf_secs), 0.5, dtype=np.float32)
    kf_speech = np.zeros(len(kf_secs), dtype=np.float32)
    kf_sing = np.zeros(len(kf_secs), dtype=np.float32)
    if scores is not None and scores.size > 0:
        stimes = scores[:, 0]
        smusic = np.maximum(scores[:, 1], scores[:, 3])
        sspeech = scores[:, 2]
        ssing = scores[:, 3]
        kf_music = np.interp(secs_arr, stimes, smusic).astype(np.float32)
        kf_speech = np.interp(secs_arr, stimes, sspeech).astype(np.float32)
        kf_sing = np.interp(secs_arr, stimes, ssing).astype(np.float32)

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
        has_audio_bounds = ("audio_start" in anchor and "audio_end" in anchor)
        if has_audio_bounds:
            a_start = float(anchor["audio_start"])
            a_end = float(anchor["audio_end"])
            win_lo = max(prev_end_limit, a_start - 20.0)
            win_hi = min(next_cf, a_end + 22.0, duration)
        else:
            win_lo = max(prev_end_limit, cf - 68.0)
            win_hi = min(next_cf - 1.0, max(cl + 85.0, cf + 310.0), duration)
        w_idxs = np.flatnonzero((secs_arr >= win_lo) & (secs_arr <= win_hi))
        if w_idxs.size < 4:
            resolved.append({
                **anchor,
                "approx_start": float(anchor.get("audio_start", cf)),
                "approx_end": min(duration, max(float(anchor.get("audio_start", cf)) + 30.0, float(anchor.get("audio_end", cl)))),
                "start_note": "Audio/title anchor",
                "end_note": "Audio/title end",
                "xray_curve": [],
            })
            prev_end_limit = resolved[-1]["approx_end"]
            continue

        sim_stage = _cosine_sim(kf_feats[w_idxs], stage_proto)
        sim_studio = _cosine_sim(kf_feats[w_idxs], studio_proto)
        raw_like = (sim_stage - 0.50 * sim_studio) + 0.14 * (kf_music[w_idxs] - kf_speech[w_idxs])
        # Studio-anchored global baseline + stage interior peak so long dark breaks / studio intros calibrate cleanly
        if studio_indices:
            st_sub = np.asarray(studio_indices[:min(64, len(studio_indices))], dtype=np.int64)
            studio_raw = (
                _cosine_sim(kf_feats[st_sub], stage_proto)
                - 0.50 * _cosine_sim(kf_feats[st_sub], studio_proto)
                + 0.14 * (kf_music[st_sub] - kf_speech[st_sub])
            )
            studio_ref = float(np.percentile(studio_raw, 50))
        else:
            studio_ref = float(np.percentile(raw_like, 10))
        lo_p = float(np.percentile(raw_like, 10))
        lo_anchor = 0.5 * studio_ref + 0.5 * lo_p
        w_secs = secs_arr[w_idxs]
        in_win = (w_secs >= cf) & (w_secs <= max(cf + 4.0, proto_hi))
        interior_med = float(np.percentile(raw_like[in_win], 75)) if in_win.any() else float(np.percentile(raw_like, 90))
        hi_p = max(float(np.percentile(raw_like, 90)), interior_med)
        span_p = max(0.25, hi_p - lo_anchor)
        likeness = np.clip((raw_like - lo_anchor) / span_p, 0.0, 1.0)

        # 1) Find Start Cliff (tight around audio_start when audio-grounded, else up to 65s before card)
        if has_audio_bounds:
            a_start = float(anchor["audio_start"])
            a_end = float(anchor["audio_end"])
            s_lo = max(prev_end_limit, a_start - 16.0)
            s_hi = min(a_end - 30.0, a_start + 12.0)
            start_cands = np.flatnonzero((w_secs >= s_lo) & (w_secs <= s_hi))
            best_start_sec = max(prev_end_limit, a_start)
        else:
            start_cands = np.flatnonzero((w_secs >= max(prev_end_limit, cf - 65.0)) & (w_secs <= cf + 2.0))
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
            if has_audio_bounds:
                dist_penalty = 0.015 * abs(float(w_secs[pos]) - float(anchor["audio_start"]))
            else:
                dist_penalty = 0.004 * max(0.0, (cf - float(w_secs[pos])) - 36.0)
            score = jump + 0.25 * music_rise + 0.15 * speech_drop - dist_penalty
            if score > best_start_jump:
                best_start_jump = score
                best_start_sec = float(w_secs[pos])

        if best_start_jump < 0.12:
            best_start_sec = max(prev_end_limit, float(anchor["audio_start"]) if has_audio_bounds else (cf - 5.0))
            start_note = f"Audio onset ({best_start_sec:.1f}s)" if has_audio_bounds else f"Title card + audio onset ({cf:.1f}s)"
        else:
            start_note = f"Visual stage jump +{best_start_jump:.2f}"

        # 2) Find End Cliff (tight around audio_end when audio-grounded, else after card)
        if has_audio_bounds:
            a_end = float(anchor["audio_end"])
            end_lo = max(best_start_sec + 35.0, a_end - 12.0)
            end_hi = min(next_cf, a_end + 18.0, duration)
            best_end_sec = min(end_hi, max(end_lo, a_end))
        else:
            end_lo = max(best_start_sec + 42.0, cl - 4.0)
            end_hi = min(next_cf - 1.0, best_start_sec + 295.0, duration)
            best_end_sec = min(end_hi, max(end_lo + 4.0, cl + 16.0))
        end_cands = np.flatnonzero((w_secs >= end_lo) & (w_secs <= end_hi))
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
            # Mid-song continuation guard: penalize cuts where strong music/singing continues unless next stage begins immediately
            post_slice = w_idxs[pos + 1:min(len(w_idxs), pos + 6)]
            cont_penalty = 0.0
            if post_slice.size > 0 and float(w_secs[pos]) < next_cf - 8.0:
                post_music = float(np.mean(kf_music[post_slice]))
                post_sing = float(np.mean(kf_sing[post_slice]))
                cont_penalty = 0.65 * max(0.0, post_music - 0.45) + 0.45 * max(0.0, post_sing - 0.25)
            dist_pen_e = 0.012 * abs(float(w_secs[pos]) - float(anchor["audio_end"])) if has_audio_bounds else 0.0
            edge_score = drop + 0.40 * max(0.0, speech_after - 0.25) + 0.35 * music_drop - cont_penalty - dist_pen_e
            if edge_score > best_end_drop:
                best_end_drop = edge_score
                best_end_sec = float(w_secs[pos])

        if best_end_drop < 0.14:
            best_end_sec = min(end_hi, max(best_start_sec + 35.0, float(anchor["audio_end"]) if has_audio_bounds else (cl + 20.0)))
            end_note = f"Audio stage end ({best_end_sec:.1f}s)" if has_audio_bounds else f"Post-card stage tail ({best_end_sec:.1f}s)"
        else:
            end_note = f"Visual stage drop -{best_end_drop:.2f}"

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
            detected = model.detect(img_bgr, min_size=20)
            if detected:
                top_faces = sorted(detected, key=lambda f: float(f[2] * f[3]), reverse=True)[:6]
                return [model.embed(img_bgr, face)[0] for face in top_faces]
        except Exception:
            pass
    clf = _load_face_cascade()
    if clf is None:
        return []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    min_dim = max(20, w // 28)
    boxes = clf.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(min_dim, min_dim))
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


def _extract_dense_edge_frames(
    source: Path,
    index: FrameIndex,
    win_start: float,
    win_end: float,
    *,
    width: int = 640,
    fps: float = 2.0,
) -> list[tuple[float, np.ndarray]]:
    """Decode dense low-resolution BGR frames around stage boundaries for opening photos & ending fairies."""
    if win_end <= win_start + 0.4 or not source.is_file() or not index.video:
        return []
    vw = int(index.video.get("width") or 1920)
    vh = int(index.video.get("height") or 1080)
    if vw <= 0 or vh <= 0:
        return []
    target_w = max(160, width)
    target_h = max(90, int(round(target_w * vh / max(1, vw))) // 2 * 2)

    start_f = index.frame_at(max(0.0, win_start))
    end_f = min(len(index.pts), index.frame_at(min(index.duration, win_end)) + 1)
    if end_f <= start_f + 1:
        return []

    bounded = bounded_input(source, index, start_f, end_f, preroll=1.0)
    trim_expr = f"settb={index.time_base},trim=start_pts={index.timestamp(start_f)}:end_pts={index.timestamp(end_f)}"
    vf_expr = f"{trim_expr},fps={fps:.2f},scale={target_w}:{target_h},format=bgr24"
    out_flags = ["-fps_mode", "passthrough", "-threads:v", "1", "-f", "rawvideo", "-"]

    raw = b""
    video = index.video
    codec_name = str(video.get("codec_name") or "").lower()
    pix_fmt = str(video.get("pix_fmt") or "").lower()
    field_order = str(video.get("field_order") or "").lower()
    interlaced = field_order in {"tt", "bb", "tb", "bt"}
    if (not interlaced) and sys.platform == "darwin" and codec_name in {"h264", "hevc", "mpeg2video"} and pix_fmt in {"yuv420p", "yuv420p10le"}:
        dl_fmt = "p010le" if pix_fmt == "yuv420p10le" else "nv12"
        vt_vf = f"{trim_expr},fps={fps:.2f},scale_vt=w={target_w}:h={target_h},hwdownload,format={dl_fmt},format=bgr24"
        try:
            vt_cmd = [
                "ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
                "-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld", "-threads", "2",
                *bounded, "-map", f"0:{index.video['index']}", "-an",
                "-vf", vt_vf, *out_flags,
            ]
            raw = subprocess.check_output(vt_cmd)
        except (subprocess.CalledProcessError, OSError):
            raw = b""
    if not raw:
        try:
            cmd = [
                "ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
                *hardware_accel_input_args(index.video), "-threads", "2",
                *bounded, "-map", f"0:{index.video['index']}", "-an",
                "-vf", vf_expr, *out_flags,
            ]
            raw = subprocess.check_output(cmd)
        except (subprocess.CalledProcessError, OSError):
            try:
                fb_cmd = [
                    "ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-threads", "2",
                    *bounded, "-map", f"0:{index.video['index']}", "-an",
                    "-vf", vf_expr, *out_flags,
                ]
                raw = subprocess.check_output(fb_cmd)
            except (subprocess.CalledProcessError, OSError):
                return []

    frame_bytes = target_w * target_h * 3
    n_frames = len(raw) // frame_bytes
    if n_frames <= 0:
        return []
    frames: list[tuple[float, np.ndarray]] = []
    t0 = index.seconds(start_f)
    step = 1.0 / max(0.5, fps)
    for i in range(n_frames):
        chunk = raw[i * frame_bytes:(i + 1) * frame_bytes]
        arr = np.frombuffer(chunk, dtype=np.uint8).reshape(target_h, target_w, 3).copy()
        frames.append((min(win_end, t0 + (i + 0.5) * step), arr))
    return frames


def _extend_stage_edges_with_faces(
    xray_stages: list[dict[str, Any]],
    kf_map: dict[int, Path],
    kf_secs: list[int],
    kf_feats: np.ndarray,
    scores: np.ndarray | None,
    speech_spans: list[tuple[float, float]],
    duration: float,
    *,
    source: Path | None = None,
    index: FrameIndex | None = None,
) -> tuple[dict[int, list[np.ndarray]], list[np.ndarray], dict[int, list[np.ndarray]]]:
    """Use per-stage face+appearance galleries + dense 2fps edge frames to catch opening photos & ending fairies."""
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
                if img is not None and img.shape[1] > 640:
                    nh = max(64, int(round(img.shape[0] * 640 / img.shape[1])))
                    img = cv2.resize(img, (640, nh), interpolation=cv2.INTER_AREA)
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

    # Build interior stage face galleries (up to 24 embeddings across ~18 evenly spaced keyframes)
    stage_galleries: dict[int, list[np.ndarray]] = {}
    for idx, st in enumerate(xray_stages):
        lo = st["approx_start"] + 4.0
        hi = st["approx_end"] - 2.0
        in_secs = [s for s in kf_secs if lo <= s <= hi]
        gal: list[np.ndarray] = []
        if in_secs:
            step = max(1, len(in_secs) // 18)
            for s in in_secs[::step]:
                gal.extend(faces_at(s))
                if len(gal) >= 24:
                    break
        stage_galleries[idx] = gal

    secs_arr = np.asarray(kf_secs, dtype=np.float32)
    use_dense = bool(
        source is not None
        and index is not None
        and source.is_file()
        and index.video
        and index.duration >= max(kf_secs) * 0.85
    )

    # Prefetch dense edge frames in parallel (keep 2 workers on 4K to avoid HW decoder contention)
    dense_back_cache: dict[int, list[tuple[float, np.ndarray]]] = {}
    dense_fwd_cache: dict[int, list[tuple[float, np.ndarray]]] = {}
    if use_dense and source is not None and index is not None:
        edge_jobs: list[tuple[int, str, float, float]] = []
        for idx, st in enumerate(xray_stages):
            gal = stage_galleries.get(idx, [])
            prev_lim = xray_stages[idx - 1]["approx_end"] if idx > 0 else 0.0
            next_lim = xray_stages[idx + 1]["approx_start"] if idx + 1 < len(xray_stages) else duration
            if gal:
                edge_jobs.append((idx, "back", max(prev_lim, st["approx_start"] - 9.0), min(duration, st["approx_start"] + 0.5)))
                edge_jobs.append((idx, "fwd", max(0.0, st["approx_end"] - 0.5), min(next_lim, st["approx_end"] + 11.0)))

        def _fetch_edge(item: tuple[int, str, float, float]) -> tuple[int, str, list[tuple[float, np.ndarray]]]:
            i_idx, side, w0, w1 = item
            return i_idx, side, _extract_dense_edge_frames(source, index, w0, w1, width=480, fps=1.5)

        if edge_jobs:
            vw_src = int(index.video.get("width") or 1920)
            edge_workers = 2 if vw_src >= 3000 else 4
            with ThreadPoolExecutor(max_workers=edge_workers) as pool:
                for i_idx, side, frames in pool.map(_fetch_edge, edge_jobs):
                    if side == "back":
                        dense_back_cache[i_idx] = frames
                    else:
                        dense_fwd_cache[i_idx] = frames

    for idx, st in enumerate(xray_stages):
        gal = stage_galleries.get(idx, [])
        face_thr = _face_match_threshold(gal, 0.70)
        face_thr_edge = max(0.34, face_thr - 0.04) if (gal and gal[0].size == 128) else max(0.66, face_thr - 0.02)
        face_thr_hi = max(face_thr_edge, min(0.88, face_thr))
        prev_limit = xray_stages[idx - 1]["approx_end"] if idx > 0 else 0.0
        next_limit = xray_stages[idx + 1]["approx_start"] if idx + 1 < len(xray_stages) else duration

        # Compute stage prototype similarity curve for fallback visual closeup check
        proto_idxs = np.flatnonzero((secs_arr >= st["card_first"]) & (secs_arr <= min(st["approx_end"], st["card_last"] + 12.0)))
        stage_proto = np.mean(kf_feats[proto_idxs], axis=0) if proto_idxs.size > 0 else None

        # 1) Backward Opening Photo / Closeup scan [max(prev_limit, approx_start - 18s), approx_start)
        if gal or stage_proto is not None:
            back_lo = max(prev_limit, st["approx_start"] - 18.0)
            dense_back = dense_back_cache.get(idx, [])
            if dense_back:
                cand_back_samples: list[tuple[float, list[np.ndarray]]] = [
                    (t_sec, _extract_frame_faces(frame_img))
                    for t_sec, frame_img in reversed(dense_back)
                    if back_lo <= t_sec < st["approx_start"]
                ]
            else:
                cand_back_samples = [
                    (float(s), faces_at(s))
                    for s in reversed(kf_secs)
                    if max(prev_limit, st["approx_start"] - 16.0) <= s < st["approx_start"]
                ]

            extended_start = st["approx_start"]
            face_matched_start = False
            for t_sec, f_list in cand_back_samples:
                m_lvl, sp_lvl = audio_at(t_sec)
                if sp_lvl >= 0.48 and m_lvl < 0.25:
                    break
                if not f_list:
                    if (extended_start - t_sec) <= 4.5 and (m_lvl >= 0.22 or stage_proto is not None):
                        continue
                    break
                sim_f = _best_face_similarity(f_list, gal) if gal else 0.0
                sim_mc = _best_face_similarity(f_list, mc_gallery) if mc_gallery else 0.0
                if sim_f >= face_thr_hi and sim_f >= sim_mc + 0.04:
                    extended_start = t_sec
                    face_matched_start = True
                elif stage_proto is not None and sp_lvl < 0.32 and (st["approx_start"] - t_sec) <= 6.5:
                    pos = int(np.searchsorted(secs_arr, int(round(t_sec))))
                    if pos < len(kf_feats) and float(_cosine_sim(kf_feats[pos:pos + 1], stage_proto)[0]) >= 0.80:
                        extended_start = t_sec
                    else:
                        break
                elif (extended_start - t_sec) <= 4.5 and m_lvl >= 0.32:
                    continue
                else:
                    break
            if extended_start < st["approx_start"]:
                st["approx_start"] = max(prev_limit, round(extended_start, 2))
                if face_matched_start:
                    st["start_note"] = f"Opening face match ({st['approx_start']:.1f}s)"

        # 2) Forward Ending Fairy scan (approx_end, min(next_limit, approx_end + 20s)]
        if gal:
            next_gal = stage_galleries.get(idx + 1, [])
            fwd_hi = min(next_limit, st["approx_end"] + 20.0)
            dense_fwd = dense_fwd_cache.get(idx, [])
            if dense_fwd:
                cand_fwd_samples: list[tuple[float, list[np.ndarray]]] = [
                    (t_sec, _extract_frame_faces(frame_img))
                    for t_sec, frame_img in dense_fwd
                    if st["approx_end"] < t_sec <= fwd_hi
                ]
            else:
                cand_fwd_samples = [
                    (float(s), faces_at(s))
                    for s in kf_secs
                    if st["approx_end"] < s <= min(next_limit, st["approx_end"] + 18.0)
                ]

            extended_end = st["approx_end"]
            face_matched_end = False
            for t_sec, f_list in cand_fwd_samples:
                m_lvl, sp_lvl = audio_at(t_sec)
                if sp_lvl >= 0.50 and m_lvl < 0.22:
                    break
                if not f_list:
                    # Tolerate up to a 4.5s blank/camera sweep into ending fairy pose even during fade-out
                    if (t_sec - extended_end) <= 4.5 and (m_lvl >= 0.22 or sp_lvl < 0.32):
                        continue
                    break
                sim_f = _best_face_similarity(f_list, gal)
                sim_mc = _best_face_similarity(f_list, mc_gallery)
                sim_next = _best_face_similarity(f_list, next_gal)
                next_thr = _face_match_threshold(next_gal, 0.74) + 0.04
                if next_gal and sim_next >= next_thr and sim_next > sim_f + 0.05:
                    break
                if sim_f >= face_thr_edge and sim_f >= sim_mc + 0.04:
                    pad_step = 0.6 if dense_fwd else 2.0
                    extended_end = min(next_limit, t_sec + pad_step)
                    face_matched_end = True
                elif (t_sec - extended_end) <= 4.5 and m_lvl >= 0.28:
                    continue
                else:
                    break
            if extended_end > st["approx_end"] and face_matched_end:
                st["approx_end"] = round(min(next_limit, extended_end), 2)
                st["end_note"] = f"Ending fairy face match ({st['approx_end']:.1f}s)"

    return face_cache, mc_gallery, stage_galleries


_AWARD_KEYWORDS = re.compile(
    r"(?:1위|후보|수상|트로피|총점|소감|음원|음반|온라인\s*음원|사전\s*투표\s*\d+%|ON-?AIR\s*점수|SNS\s*\d+%|WINNER|TROPHY)",
    re.IGNORECASE,
)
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
    raw_ocr_by_sec: dict[int, list[dict]] | None = None,
) -> list[dict[str, Any]]:
    """Classify gaps between/before/after stages into complete award, encore, VCR, interview, MC, or ad."""
    frame_count = len(index.pts)
    duration = float(index.duration)
    sorted_stages = sorted(stage_candidates, key=lambda c: c["suggested_start_frame"])

    # Collect raw uncovered gaps >= 4.0s
    raw_gaps: list[tuple[int, int, dict | None, dict | None]] = []
    cursor = 0
    prev_stage: dict | None = None
    for idx_s, st in enumerate(sorted_stages):
        sf = int(st["suggested_start_frame"])
        ef = int(st["suggested_end_frame"])
        if sf > cursor and (index.seconds(sf) - index.seconds(cursor)) >= 4.0:
            raw_gaps.append((cursor, sf, prev_stage, st))
        cursor = max(cursor, ef)
        prev_stage = st
    if frame_count > cursor and (duration - index.seconds(cursor)) >= 4.0:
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
        if raw_ocr_by_sec:
            for sec, lines in raw_ocr_by_sec.items():
                if s_sec - 1.0 <= sec <= e_sec + 1.0:
                    for l in lines:
                        if l.get("text"):
                            chunks.append(str(l["text"]))
        return " ".join(chunks)

    def match_stage_by_face(
        s_sec: float,
        e_sec: float,
        preferred_idx: int | None = None,
        exclude_idxs: set[int] | None = None,
    ) -> tuple[int | None, float]:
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
            if not gal or (exclude_idxs and s_i in exclude_idxs):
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
    can_refine_visual = source.is_file() and bool(index.video) and len(index.pts) > 4

    def refine_gap_edges(g_sf: int, g_ef: int, label: str) -> tuple[int, int]:
        # Adjacent stage boundaries are already frame-refined; avoid spawning extra per-gap ffmpeg decodes
        return g_sf, g_ef

    def watermark_missing(s_sec: float, e_sec: float) -> bool:
        if not watermark_scores:
            return False
        pts = [watermark_scores[sec] for sec in sorted(watermark_scores) if s_sec <= sec <= e_sec]
        if len(pts) < 4:
            return False
        # Require >= 12s uninterrupted low-watermark or low median correlation
        return (e_sec - s_sec) >= 12.0 and float(np.median(pts)) < 0.35

    def is_award_position_eligible(s_sec: float, next_st: dict | None) -> bool:
        """Prevent mid-show '1위 후보' nominee previews (with multiple stages remaining) from stealing award-01."""
        if next_st is None:
            return True
        # Only allow award BEFORE a stage when that stage is the VERY LAST stage (Encore) and shorter than a full stage
        if sorted_stages and next_st is sorted_stages[-1]:
            next_dur = float(next_st.get("end_seconds", 0.0)) - float(next_st.get("start_seconds", 0.0))
            if next_dur <= 135.0 and s_sec >= duration * 0.42:
                return True
        return False

    def sub_classify_long_gap(
        g_sf: int, g_ef: int, prev_st: dict | None, next_st: dict | None,
    ) -> list[tuple[int, int, str]]:
        """State machine splitting multi-segment gaps (>=24s) into homogeneous runs (>=6s)."""
        s_sec = index.seconds(g_sf)
        e_sec = index.seconds(g_ef)
        if e_sec - s_sec < 24.0:
            return []
        allow_award_here = is_award_position_eligible(s_sec, next_st)
        bin_w = 4.0
        bins: list[tuple[float, float, str]] = []
        t = s_sec
        while t < e_sec - 2.0:
            b_end = min(e_sec, t + bin_w)
            bm, bsp, bmax_sp, bsing = gap_audio_stats(t, max(t + 0.5, b_end - 0.1))
            bt = gap_ocr_text(t, max(t + 0.5, b_end - 0.1))
            mid_k = min(kf_map.items(), key=lambda kv: abs(kv[0] - (t + b_end) * 0.5))[1] if kf_map else None
            bpred = scene_predictions.get(str(mid_k)) if mid_k else None
            wm_pts = [watermark_scores[sec] for sec in sorted(watermark_scores or {}) if t <= sec < b_end]
            wm_low = bool(wm_pts) and float(np.median(wm_pts)) < 0.35

            label = "mc"
            # Check trailing encore singing BEFORE watermark drop (ending credits often hide corner watermark!)
            if next_st is None and prev_st is not None and bsing >= 0.24 and bm >= 0.40 and bsp < 0.34:
                label = "encore"
            elif allow_award_here and ((bpred and bpred.get("label") == "award_board" and bpred.get("confidence", 0) >= 0.55) or _AWARD_KEYWORDS.search(bt)):
                label = "award"
            elif wm_low or _AD_KEYWORDS.search(bt):
                label = "ad"
            elif next_st is not None and (e_sec - b_end) <= 45.0 and (_VCR_KEYWORDS.search(bt) or (bm >= 0.42 and bsp < 0.22)):
                label = "vcr"
            elif bsp < 0.12 and bm < 0.24:
                label = "ad"
            elif (bpred and bpred.get("label") in {"mc", "interview"}) or bsp >= 0.16 or bmax_sp >= 0.28:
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

        # Keep complete Award announcements intact: absorb adjacent speech/MC/interview & short <25s pauses into award!
        if any(r[2] == "award" for r in merged_runs):
            changed = True
            while changed:
                changed = False
                for i in range(len(merged_runs)):
                    if merged_runs[i][2] != "award":
                        continue
                    if i > 0 and (merged_runs[i - 1][2] in {"mc", "interview"} or (merged_runs[i - 1][2] == "ad" and (merged_runs[i - 1][1] - merged_runs[i - 1][0]) < 25.0)):
                        merged_runs[i - 1][2] = "award"
                        changed = True
                    if i + 1 < len(merged_runs) and (merged_runs[i + 1][2] in {"mc", "interview"} or (merged_runs[i + 1][2] == "ad" and (merged_runs[i + 1][1] - merged_runs[i + 1][0]) < 25.0)):
                        merged_runs[i + 1][2] = "award"
                        changed = True
            remerged: list[list[Any]] = [merged_runs[0]]
            for rs, re_, rlbl in merged_runs[1:]:
                if rlbl == remerged[-1][2]:
                    remerged[-1][1] = re_
                else:
                    remerged.append([rs, re_, rlbl])
            merged_runs = remerged

        # Convert short <12s ad wipes to mc and coalesce adjacent mc runs so a single MC talk isn't fractured
        coalesced: list[list[Any]] = []
        for rs, re_, rlbl in merged_runs:
            if (re_ - rs) < 6.0:
                if coalesced:
                    coalesced[-1][1] = re_
                continue
            if rlbl == "ad" and (re_ - rs) < 12.0:
                rlbl = "mc"
            if coalesced and coalesced[-1][2] == rlbl:
                coalesced[-1][1] = re_
            else:
                coalesced.append([rs, re_, rlbl])

        if len(coalesced) <= 1:
            return []
        # Snap award -> encore bin boundary directly to exact singing onset in audio scores
        if scores is not None and scores.size > 0:
            stimes = scores[:, 0]
            for ci in range(len(coalesced) - 1):
                if coalesced[ci][2] == "award" and coalesced[ci + 1][2] == "encore":
                    approx_b = float(coalesced[ci][1])
                    win_lo = max(float(coalesced[ci][0]) + 15.0, approx_b - bin_w - 4.0)
                    win_hi = min(float(coalesced[ci + 1][1]) - 10.0, approx_b + bin_w)
                    w_idxs = np.flatnonzero((stimes >= win_lo) & (stimes <= win_hi))
                    for wi in w_idxs:
                        m_v = float(max(scores[wi, 1], scores[wi, 3]))
                        sg_v = float(scores[wi, 3])
                        sp_v = float(scores[wi, 2])
                        if sg_v >= 0.24 and m_v >= 0.40 and sp_v < 0.34:
                            snap_t = float(stimes[wi])
                            coalesced[ci][1] = snap_t
                            coalesced[ci + 1][0] = snap_t
                            break
        filtered: list[tuple[int, int, str]] = []
        for rs, re_, rlbl in coalesced:
            rf0 = g_sf if abs(rs - s_sec) < 0.2 else index.frame_at(rs)
            rf1 = g_ef if abs(re_ - e_sec) < 0.2 else index.frame_at(re_)
            if filtered:
                rf0 = max(rf0, filtered[-1][1])
            if rf1 > rf0 and (index.seconds(rf1) - index.seconds(rf0)) >= 6.0:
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

    has_explicit_award = any(fk == "award" for _, _, _, _, fk in expanded_gaps)

    for g_sf, g_ef, prev_st, next_st, forced_kind in expanded_gaps:
        s_sec = index.seconds(g_sf)
        e_sec = index.seconds(g_ef)
        g_dur = e_sec - s_sec
        if g_dur < 4.0:
            continue
        mean_m, mean_sp, max_sp, mean_sing = gap_audio_stats(s_sec, e_sec)
        ocr_blob = gap_ocr_text(s_sec, e_sec)
        mid_path = min(kf_map.items(), key=lambda kv: abs(kv[0] - (s_sec + e_sec) / 2.0))[1] if kf_map else None
        pred = scene_predictions.get(str(mid_path)) if mid_path else None
        has_applause = any(ap_s <= e_sec and ap_e >= s_sec for ap_s, ap_e in applause_spans)

        next_stage_idx = sorted_stages.index(next_st) if next_st in sorted_stages else None
        matched_idx, face_sim = match_stage_by_face(s_sec, e_sec, preferred_idx=next_stage_idx)
        face_thr = _face_match_threshold(stage_galleries.get(matched_idx, []) if matched_idx is not None else [], 0.70)

        # 0) Encore FIRST for trailing singing blocks (ending credits often hide corner watermark!)
        if (
            (forced_kind == "encore" or (
                forced_kind is None
                and prev_st is not None
                and next_st is None
                and g_dur >= 18.0
                and (award_created or (mean_m >= 0.36 and mean_sing >= 0.22 and mean_sp < 0.35 and (s_sec >= duration * 0.55 or has_applause)))
            ))
            and "encore" in allowed_kinds
        ):
            start_f, end_f = refine_gap_edges(g_sf, g_ef, "encore")
            # On multi-stage broadcasts, many groups stand on stage together during the ending; require a strong match or inherit from award
            encore_thr = max(face_thr + 0.12, 0.48) if (len(sorted_stages) >= 3 and matched_idx is not None and stage_galleries.get(matched_idx) and stage_galleries[matched_idx][0].size == 128) else face_thr
            winner_st = sorted_stages[matched_idx] if (matched_idx is not None and face_sim >= encore_thr) else None
            if out and out[-1]["kind"] == "award":
                rel_id = out[-1].get("related_stage_id")
                award_ref = next((st for st in sorted_stages if st["id"] == rel_id), None)
                if award_ref is not None:
                    winner_st = award_ref
            out.append({
                "id": "encore-01",
                "kind": "encore",
                "artist": winner_st.get("artist") if winner_st else None,
                "title": winner_st.get("title") if winner_st else "Encore Stage",
                "related_stage_id": winner_st.get("id") if winner_st else None,
                "suggested_start_frame": start_f,
                "suggested_end_frame": end_f,
                "start_seconds": round(index.seconds(start_f), 3),
                "end_seconds": round(index.seconds(end_f), 3),
                "source_ends_during_clip": (duration - index.seconds(end_f)) <= 1.5,
                "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)], "face_sim": round(face_sim, 3)},
            })
            continue

        # 1) Corner watermark missing >= 12s -> commercial/ad break
        if forced_kind == "ad" or (forced_kind is None and watermark_missing(s_sec, e_sec) and g_dur >= 12.0):
            if "ad" in allowed_kinds:
                start_f, end_f = refine_gap_edges(g_sf, g_ef, "ad")
                ad_idx += 1
                out.append({
                    "id": f"ad-{ad_idx:02d}",
                    "kind": "ad",
                    "title": f"Ad / Break {ad_idx:02d}",
                    "suggested_start_frame": start_f,
                    "suggested_end_frame": end_f,
                    "start_seconds": round(index.seconds(start_f), 3),
                    "end_seconds": round(index.seconds(end_f), 3),
                    "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)], "watermark_drop": True},
                })
            continue

        # 2) Complete Award / 1st Place Announcement (keeps nominee score board + speech together, never mid-show preview!)
        is_award = (
            "award" in allowed_kinds
            and not award_created
            and is_award_position_eligible(s_sec, next_st)
            and (
                forced_kind == "award"
                or (
                    not has_explicit_award
                    and forced_kind in {None, "mc", "interview"}
                    and (
                        (pred and pred["label"] == "award_board" and pred["confidence"] >= 0.55)
                        or (_AWARD_KEYWORDS.search(ocr_blob) is not None and g_dur >= 8.0)
                        or (g_dur >= 30.0 and (mean_sp >= 0.22 or has_applause) and (forced_kind is None or s_sec >= duration * 0.75))
                    )
                )
            )
        )
        if is_award:
            start_f, end_f = refine_gap_edges(g_sf, g_ef, "award")
            # If the gap runs into the very end of a broadcast AND ends with a long singing block (>=18s),
            # split Award speech vs trailing Encore cleanly so Award doesn't swallow Encore!
            award_end_f = end_f
            encore_tail_f: int | None = None
            if next_st is None and scores is not None and scores.size > 0 and g_dur >= 45.0:
                stimes = scores[:, 0]
                tail_mask = (stimes >= s_sec + 18.0) & (stimes <= e_sec - 15.0)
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
                        and float(scores[prior_mask, 2].mean()) >= 0.22
                        and m_next >= 0.42
                        and sing_next >= 0.16
                        and sp_next < 0.28
                        and (e_sec - float(stimes[p_i])) >= 18.0
                    ):
                        split_sec = float(stimes[p_i])
                        encore_tail_f, _ = _refine_visual_boundary(source, index, split_sec, window=2.0, edge="start", audio_scores=scores)
                        if start_f < encore_tail_f < end_f - 10:
                            award_end_f = encore_tail_f
                        else:
                            encore_tail_f = None
                        break

            # Detect winner face mainly in the second half (trophy/winner speech), excluding a trailing encore candidate!
            excl_winner: set[int] = set()
            if next_st is not None and next_stage_idx is not None:
                n_dur = index.seconds(int(next_st["suggested_end_frame"])) - index.seconds(int(next_st["suggested_start_frame"]))
                if next_st is sorted_stages[-1] and n_dur <= 150.0:
                    excl_winner.add(next_stage_idx)
            w_idx, w_sim = match_stage_by_face(
                (s_sec + index.seconds(award_end_f)) / 2.0,
                index.seconds(award_end_f),
                exclude_idxs=excl_winner or None,
            )
            w_gal = stage_galleries.get(w_idx, []) if w_idx is not None else []
            w_thr = max(0.34, _face_match_threshold(w_gal, 0.68) - 0.02)
            if len(sorted_stages) >= 3 and w_gal and w_gal[0].size == 128:
                w_thr = max(w_thr + 0.12, 0.48)
            winner_st = sorted_stages[w_idx] if (w_idx is not None and w_sim >= w_thr) else None
            out.append({
                "id": "award-01",
                "kind": "award",
                "artist": winner_st.get("artist") if winner_st else None,
                "title": "1위 수상 · Winner Announcement",
                "related_stage_id": winner_st.get("id") if winner_st else None,
                "suggested_start_frame": start_f,
                "suggested_end_frame": award_end_f,
                "start_seconds": round(index.seconds(start_f), 3),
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
                    "end_seconds": round(index.seconds(end_f), 3),
                    "source_ends_during_clip": (duration - index.seconds(end_f)) <= 1.5,
                    "evidence": {"audio_seconds": [round(index.seconds(encore_tail_f), 2), round(e_sec, 2)]},
                })
            continue

        # 3) Comeback VCR / Stage Intro immediately before next_st
        if (
            "vcr" in allowed_kinds
            and next_st is not None
            and (forced_kind == "vcr" or (
                4.5 <= g_dur <= 52.0
                and (_VCR_KEYWORDS.search(ocr_blob) is not None or (matched_idx == next_stage_idx and face_sim >= face_thr and mean_sp < 0.30))
            ))
        ):
            start_f, end_f = refine_gap_edges(g_sf, g_ef, "vcr")
            vcr_idx += 1
            out.append({
                "id": f"vcr-{vcr_idx:02d}",
                "kind": "vcr",
                "artist": next_st.get("artist"),
                "title": f"{next_st.get('title') or next_st['id']} (Intro / VCR)",
                "related_stage_id": next_st.get("id"),
                "suggested_start_frame": start_f,
                "suggested_end_frame": end_f,
                "start_seconds": round(index.seconds(start_f), 3),
                "end_seconds": round(index.seconds(end_f), 3),
                "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)], "face_sim": round(face_sim, 3)},
            })
            continue

        # 4) Interview vs MC Talk (gaps >= 4.0s with clear speech/applause/talk context)
        if forced_kind in {"interview", "mc"} or (g_dur >= 4.0 and (mean_sp >= 0.14 or max_sp >= 0.28 or has_applause)):
            is_interview = (forced_kind == "interview") or (_INTERVIEW_KEYWORDS.search(ocr_blob) is not None) or (
                matched_idx is not None and face_sim >= face_thr and mean_sp >= 0.18 and _best_face_similarity(
                    [f for sec in sorted(kf_map.keys()) if s_sec <= sec <= e_sec for f in faces_for_sec(sec)][:5], mc_gallery
                ) < face_sim - 0.05
            )
            if is_interview and matched_idx is not None and "interview" in allowed_kinds:
                start_f, end_f = refine_gap_edges(g_sf, g_ef, "interview")
                rel_st = sorted_stages[matched_idx]
                int_idx += 1
                label_target = rel_st.get("artist") or rel_st.get("title") or f"{int_idx:02d}"
                out.append({
                    "id": f"interview-{int_idx:02d}",
                    "kind": "interview",
                    "artist": rel_st.get("artist"),
                    "title": f"Interview · {label_target}",
                    "related_stage_id": rel_st.get("id"),
                    "suggested_start_frame": start_f,
                    "suggested_end_frame": end_f,
                    "start_seconds": round(index.seconds(start_f), 3),
                    "end_seconds": round(index.seconds(end_f), 3),
                    "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)], "face_sim": round(face_sim, 3)},
                })
            elif "mc" in allowed_kinds:
                start_f, end_f = refine_gap_edges(g_sf, g_ef, "mc")
                mc_idx += 1
                out.append({
                    "id": f"mc-{mc_idx:02d}",
                    "kind": "mc",
                    "title": f"MC / Talk {mc_idx:02d}",
                    "suggested_start_frame": start_f,
                    "suggested_end_frame": end_f,
                    "start_seconds": round(index.seconds(start_f), 3),
                    "end_seconds": round(index.seconds(end_f), 3),
                    "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)], "scene_prediction": pred},
                })
            continue

        # 5) Commercial / Ad Break (>=22s low speech & low music) vs fallback MC segment (>=6s active bridge)
        if "ad" in allowed_kinds and g_dur >= 22.0 and (_AD_KEYWORDS.search(ocr_blob) is not None or (mean_sp < 0.14 and mean_m < 0.30)):
            start_f, end_f = refine_gap_edges(g_sf, g_ef, "ad")
            ad_idx += 1
            out.append({
                "id": f"ad-{ad_idx:02d}",
                "kind": "ad",
                "title": f"Ad / Break {ad_idx:02d}",
                "suggested_start_frame": start_f,
                "suggested_end_frame": end_f,
                "start_seconds": round(index.seconds(start_f), 3),
                "end_seconds": round(index.seconds(end_f), 3),
                "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)]},
            })
        elif "mc" in allowed_kinds and g_dur >= 6.0 and (mean_m >= 0.15 or mean_sp >= 0.10 or bool(ocr_blob.strip())):
            start_f, end_f = refine_gap_edges(g_sf, g_ef, "mc")
            mc_idx += 1
            out.append({
                "id": f"mc-{mc_idx:02d}",
                "kind": "mc",
                "title": f"MC / Talk {mc_idx:02d}",
                "suggested_start_frame": start_f,
                "suggested_end_frame": end_f,
                "start_seconds": round(index.seconds(start_f), 3),
                "end_seconds": round(index.seconds(end_f), 3),
                "evidence": {"audio_seconds": [round(s_sec, 2), round(e_sec, 2)]},
            })

    # Coalesce adjacent identical non-stage segments (e.g. consecutive VCR/MC runs separated by <= 6s)
    if len(out) >= 2:
        merged_out: list[dict[str, Any]] = [out[0]]
        for item in out[1:]:
            prev = merged_out[-1]
            same_kind = prev.get("kind") == item.get("kind") and item.get("kind") in {"mc", "vcr", "ad"}
            same_rel = prev.get("related_stage_id") == item.get("related_stage_id")
            gap_s = float(item.get("start_seconds", 0.0)) - float(prev.get("end_seconds", 0.0))
            if same_kind and same_rel and gap_s <= 6.0:
                prev["suggested_end_frame"] = item["suggested_end_frame"]
                prev["end_seconds"] = item["end_seconds"]
                continue
            merged_out.append(item)
        out = merged_out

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
    field_order = str(video.get("field_order") or "").lower()
    interlaced = field_order in {"tt", "bb", "tb", "bt"}
    trim_expr = f"settb={index.time_base},trim=start_pts={index.timestamp(start_f)}:end_pts={index.timestamp(end_f)}"
    bounded = bounded_input(source, index, start_f, end_f, preroll=1.2)
    out_flags = ["-fps_mode", "passthrough", "-threads:v", "1", "-f", "rawvideo", "-"]

    raw = b""
    if (not interlaced) and sys.platform == "darwin" and codec_name in {"h264", "hevc", "mpeg2video"} and pix_fmt in {"yuv420p", "yuv420p10le"}:
        dl_fmt = "p010le" if pix_fmt == "yuv420p10le" else "nv12"
        try:
            vt_cmd = [
                "ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
                "-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld",
                "-threads", "2", *bounded, "-map", f"0:{video['index']}", "-an",
                "-vf", f"{trim_expr},scale_vt=96:54,hwdownload,format={dl_fmt},format=gray",
                *out_flags,
            ]
            raw = subprocess.check_output(vt_cmd, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            raw = b""

    if not raw:
        try:
            hw_in = [] if interlaced else hardware_accel_input_args(video)
            sw_cmd = [
                "ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
                *hw_in, "-threads", "2",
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


def _resolve_ocr_frames(
    source: Path,
    index: FrameIndex,
    probe_secs: list[int],
    workspace: Path,
    kf_map: dict[int, Path] | None = None,
    *,
    max_width: int = 1280,
) -> dict[int, Path]:
    """Reuse already-decoded 1280px keyframes within <=3s (zero ffmpeg seeks!), falling back to crisp seeks only when missing."""
    out: dict[int, Path] = {}
    missing: list[int] = []
    avail_secs = sorted(kf_map.keys()) if kf_map else []
    for sec in sorted({max(0, int(s)) for s in probe_secs if 0 <= s < index.duration}):
        if avail_secs:
            pos = int(np.searchsorted(avail_secs, sec))
            best_s = None
            best_d = 999
            for cand_i in (pos - 1, pos):
                if 0 <= cand_i < len(avail_secs):
                    d = abs(avail_secs[cand_i] - sec)
                    if d < best_d:
                        best_d = d
                        best_s = avail_secs[cand_i]
            if best_s is not None and best_d <= 3 and kf_map is not None:
                p = kf_map[best_s]
                if p.is_file():
                    out[sec] = p
                    continue
        missing.append(sec)
    if missing:
        out.update(_extract_crisp_frames_at(source, index, missing, workspace, max_width=max_width))
    return out


def _discover_audio_visual_stages(
    source: Path,
    index: FrameIndex,
    workspace: Path,
    ocr: OCR | None,
    music_spans: list[tuple[float, float]],
    scores: np.ndarray,
    kf_secs: list[int],
    visual_novelty: np.ndarray,
    *,
    min_stage_seconds: float,
    kf_map: dict[int, Path] | None = None,
    progress: Progress | None = None,
) -> tuple[list[dict[str, Any]], dict[int, tuple[str | None, str | None, list[dict]]], dict[int, list[dict]]]:
    """Audio-visual-first stage discovery with targeted 1280px top-left OCR & automatic watermark suppression."""
    parsed_by_sec: dict[int, tuple[str | None, str | None, list[dict]]] = {}
    raw_ocr_by_sec: dict[int, list[dict]] = {}
    if not music_spans:
        return [], parsed_by_sec, raw_ocr_by_sec

    # 1. Pick sparse timestamps inside every music_span (~1 frame per 18-20s -> ~140 frames for a 75-min show)
    probe_secs: list[int] = []
    for s, e in music_spans:
        dur = e - s
        if dur < min_stage_seconds * 0.8:
            continue
        t = s + min(10.0, dur * 0.15)
        end_lim = max(t + 1.0, e - min(8.0, dur * 0.10))
        step = 18.0 if dur <= 160.0 else 20.0
        while t <= end_lim:
            probe_secs.append(int(round(t)))
            t += step
        if int(round(end_lim)) not in probe_secs:
            probe_secs.append(int(round(end_lim)))

    crisp_map = _resolve_ocr_frames(source, index, probe_secs, workspace, kf_map=kf_map, max_width=1280) if ocr is not None else {}

    # 2. Run ONE cached batched OCR pass strictly on the top-left badge region (x=0.01..0.55, y_top=0.02..0.22)
    per_sec_lines: dict[int, list[dict]] = {}
    if ocr is not None and crisp_map:
        crop_dir = workspace / "universal-crisp-tl-crops"
        crop_dir.mkdir(parents=True, exist_ok=True)
        cache_path = workspace / "universal-crisp-ocr-cache.json"
        ocr_cache: dict[str, list[dict]] = {}
        if cache_path.is_file():
            try:
                raw_c = json.loads(cache_path.read_text(encoding="utf-8-sig"))
                if isinstance(raw_c, dict):
                    ocr_cache = raw_c
            except (OSError, ValueError):
                ocr_cache = {}

        jobs: list[dict] = []
        job_meta: list[tuple[int, int, str]] = []
        cached_hits: list[tuple[int, list[dict]]] = []
        jid = 0
        for sec in sorted(crisp_map.keys()):
            img = cv2.imread(str(crisp_map[sec]))
            if img is None or img.size == 0:
                continue
            h, w = img.shape[:2]
            crop = img[int(h * 0.02):int(h * 0.22), int(w * 0.01):int(w * 0.55)]
            if crop.size == 0:
                continue
            if w < 1400:
                crop = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
            elif w < 1600:
                crop = cv2.resize(crop, (int(crop.shape[1] * 1.5), int(crop.shape[0] * 1.5)), interpolation=cv2.INTER_CUBIC)
            digest = hashlib.sha256(np.ascontiguousarray(crop).tobytes()).hexdigest()[:24]
            if digest in ocr_cache:
                cached_hits.append((sec, ocr_cache[digest]))
                continue
            out_p = crop_dir / f"tl_{sec:06d}.png"
            cv2.imwrite(str(out_p), crop)
            jobs.append({"id": jid, "path": str(out_p)})
            job_meta.append((jid, sec, digest))
            jid += 1

        emit(progress, "ocr", "started", submitted=len(jobs), cached=len(cached_hits), percent=62.0)
        raw_res: dict = {}
        if jobs:
            timeout = max(60, min(240, int(round(len(jobs) * 0.6)) + 30))
            try:
                raw_res = ocr.read(jobs, allow_partial=True, timeout=timeout)
            except Exception:
                raw_res = {}

        dirty = False
        for sec, lines in cached_hits:
            if lines:
                per_sec_lines[sec] = lines
        for j, sec, digest in job_meta:
            lines = raw_res.get(j, [])
            if lines or j in raw_res:
                ocr_cache[digest] = lines
                dirty = True
            if lines:
                per_sec_lines[sec] = lines
        if dirty:
            try:
                write_json(cache_path, ocr_cache)
            except OSError:
                pass

    # 3. Automatic Show-Agnostic Static Watermark / Broadcast Chrome Suppression (TF-IDF across 60s buckets)
    all_buckets = {sec // 60 for sec in per_sec_lines}
    static_keys: set[str] = set()
    if len(all_buckets) >= 5:
        key_buckets: dict[str, set[int]] = {}
        for sec, lines in per_sec_lines.items():
            bkt = sec // 60
            for ln in lines:
                cleaned = _clean_ocr_text(str(ln.get("text") or ""))
                nk = _norm_key(cleaned)
                if nk:
                    key_buckets.setdefault(nk, set()).add(bkt)
        threshold_bkts = max(4, int(round(len(all_buckets) * 0.40)))
        static_keys = {nk for nk, bkts in key_buckets.items() if len(bkts) >= threshold_bkts}

    total_lines = 0
    latest_text = ""
    for sec in sorted(per_sec_lines.keys()):
        lines = per_sec_lines[sec]
        raw_ocr_by_sec[sec] = list(lines)
        total_lines += len(lines)
        # Filter static broadcast watermarks + leftmost animated show-logo tokens (e.g. M COUNTDOWN / SBS / MBC bug)
        non_static = [
            ln for ln in lines
            if _norm_key(_clean_ocr_text(str(ln.get("text") or ""))) not in static_keys
        ]
        has_right_text = any(
            float(ln.get("x", 0.0)) >= 0.16 and not _is_broadcast_noise(_clean_ocr_text(str(ln.get("text") or "")))
            for ln in non_static
        )
        filtered = []
        for ln in non_static:
            cleaned = _clean_ocr_text(str(ln.get("text") or ""))
            if not cleaned or _is_broadcast_noise(cleaned):
                continue
            lx = float(ln.get("x", 0.0))
            # Drop short animated show-logo garbage sitting in the extreme-left logo slot (x_crop < 0.19)
            if has_right_text and lx < 0.19 and len(cleaned) <= 6:
                continue
            filtered.append(ln)
        art, tit = _parse_ocr_title_artist(filtered, reject_voting_context=False)
        if art or tit:
            parsed_by_sec[sec] = (art, tit, filtered)
            latest_text = f"{art} - {tit}" if (art and tit) else (tit or art or "")

    emit(progress, "ocr", "finished", submitted=len(crisp_map), reads=len(per_sec_lines),
         ocr_lines_read=total_lines, latest_ocr_text=latest_text, percent=72.0)

    # 4. Split back-to-back songs inside each music_span using persistent identity shifts + visual novelty
    k_arr = np.asarray(kf_secs, dtype=np.float32) if kf_secs else np.empty(0, dtype=np.float32)
    stimes = scores[:, 0] if scores.size > 0 else np.empty(0)

    def _find_best_split_between(lo_t: float, hi_t: float) -> float:
        if hi_t <= lo_t + 1.0:
            return (lo_t + hi_t) * 0.5
        cand_ts = k_arr[(k_arr >= lo_t) & (k_arr <= hi_t)]
        if cand_ts.size == 0:
            cand_ts = np.arange(lo_t, hi_t + 0.5, 2.0, dtype=np.float32)
        best_t = (lo_t + hi_t) * 0.5
        best_sc = -1e9
        for t in cand_ts:
            tf = float(t)
            nov = 0.0
            if k_arr.size > 0 and visual_novelty.size == k_arr.size:
                pos = int(np.argmin(np.abs(k_arr - tf)))
                nov = float(visual_novelty[pos])
            ap_s = sing_s = mus_s = 0.0
            if stimes.size > 0:
                near = (stimes >= tf - 3.0) & (stimes <= tf + 3.0)
                if near.any():
                    ap_s = float(scores[near, 4].max())
                    sing_s = float(scores[near, 3].mean())
                    mus_s = float(scores[near, 1].mean())
            sc = 1.35 * nov + 0.55 * ap_s + 0.45 * max(0.0, 0.7 - sing_s) + 0.30 * max(0.0, 0.7 - mus_s)
            if sc > best_sc:
                best_sc = sc
                best_t = tf
        return best_t

    anchors: list[dict[str, Any]] = []
    for sp_s, sp_e in music_spans:
        span_reads = [(sec, *parsed_by_sec[sec]) for sec in sorted(parsed_by_sec) if sp_s - 2.0 <= sec <= sp_e + 2.0]
        # Cluster consecutive reads inside this music_span by matching artist/title identity
        clusters: list[dict[str, Any]] = []
        for sec, art, tit, lines in span_reads:
            matched = None
            for cl in reversed(clusters):
                if sec - cl["last"] > 95.0:
                    break
                c_pair = (_choose_clean_label(cl["artists"]), _choose_clean_label(cl["titles"]))
                if _same_song_or_artist(c_pair, (art, tit)):
                    matched = cl
                    break
            if matched is not None:
                matched["last"] = sec
                if art:
                    matched["artists"].append(art)
                if tit:
                    matched["titles"].append(tit)
                matched["lines"].extend(lines)
                matched["hits"] += 1
            else:
                clusters.append({
                    "first": sec, "last": sec,
                    "artists": [art] if art else [],
                    "titles": [tit] if tit else [],
                    "lines": list(lines),
                    "hits": 1,
                })

        # Keep persistent clusters (hits >= 2, or single clean hit when no multi-hit cluster dominates)
        persistent = [c for c in clusters if c["hits"] >= 2]
        if not persistent and clusters:
            best_c = max(clusters, key=lambda c: (c["hits"], bool(c["artists"]) + bool(c["titles"])))
            persistent = [best_c]
        persistent.sort(key=lambda c: c["first"])

        # Deduplicate overlapping/same-identity persistent clusters inside this music_span
        dedup_clusters: list[dict[str, Any]] = []
        for cl in persistent:
            c_art = _choose_clean_label(cl["artists"])
            c_tit = _choose_clean_label(cl["titles"])
            if not c_art and not c_tit:
                continue
            cl["clean_artist"], cl["clean_title"] = _dedupe_artist_from_title(c_art, c_tit)
            if dedup_clusters:
                prev = dedup_clusters[-1]
                if _same_song_or_artist((prev["clean_artist"], prev["clean_title"]), (cl["clean_artist"], cl["clean_title"])):
                    prev["last"] = max(prev["last"], cl["last"])
                    prev["hits"] += cl["hits"]
                    prev["artists"].extend(cl["artists"])
                    prev["titles"].extend(cl["titles"])
                    prev["clean_artist"], prev["clean_title"] = _dedupe_artist_from_title(
                        _choose_clean_label(prev["artists"]), _choose_clean_label(prev["titles"]),
                    )
                    continue
                if cl["first"] <= prev["last"]:
                    # Overlapping secondary hit (e.g. brief promo): keep higher-hit cluster
                    if cl["hits"] > prev["hits"]:
                        dedup_clusters[-1] = cl
                    continue
            dedup_clusters.append(cl)

        # Split [sp_s, sp_e] across distinct persistent OCR identities ONLY when span >= 220s (2+ back-to-back songs!)
        # Single 150-215s songs must never be fractured by transient OCR typos!
        sub_stages: list[tuple[float, float, dict[str, Any] | None]] = []
        min_ocr_split = max(min_stage_seconds, 75.0)
        if len(dedup_clusters) >= 2 and (sp_e - sp_s) >= 220.0:
            strong_clusters = [
                c for c in dedup_clusters
                if c["hits"] >= 2 and max(len(_norm_key(c.get("clean_artist"))), len(_norm_key(c.get("clean_title")))) >= 3
            ]
        else:
            strong_clusters = []

        if len(strong_clusters) >= 2:
            cur_s = sp_s
            for idx_c, cl in enumerate(strong_clusters):
                if idx_c + 1 < len(strong_clusters):
                    nxt = strong_clusters[idx_c + 1]
                    lo_b = max(cur_s + min_ocr_split, float(cl["last"]) - 2.0)
                    hi_b = min(sp_e - min_ocr_split, float(nxt["first"]) + 2.0)
                    if hi_b >= lo_b:
                        t_split = _find_best_split_between(lo_b, hi_b)
                        sub_stages.append((cur_s, t_split, cl))
                        cur_s = t_split
                    else:
                        continue
                else:
                    sub_stages.append((cur_s, sp_e, cl))
        else:
            only_cl = max(dedup_clusters, key=lambda c: (c["hits"], bool(c.get("clean_artist")) + bool(c.get("clean_title")))) if dedup_clusters else None
            sub_stages.append((sp_s, sp_e, only_cl))

        # For any remaining long sub-stage >= 235s (same-artist 2-song comeback or 0-OCR concert), split via visual novelty
        for sub_s, sub_e, cl in sub_stages:
            if (sub_e - sub_s) >= max(235.0, min_stage_seconds * 2.5):
                parts = _split_long_music_span(
                    (sub_s, sub_e), scores,
                    min_stage_seconds=max(min_stage_seconds, 75.0),
                    max_single_stage=295.0,
                    kf_secs=kf_secs,
                    visual_novelty=visual_novelty,
                )
            else:
                parts = [(sub_s, sub_e)]

            for p_s, p_e in parts:
                if p_e - p_s < min_stage_seconds:
                    continue
                art = cl["clean_artist"] if cl else None
                tit = cl["clean_title"] if cl else None
                anchors.append({
                    "audio_start": float(p_s),
                    "audio_end": float(p_e),
                    "card_first": float(max(p_s, cl["first"])) if (cl and p_s <= cl["first"] <= p_e) else float(p_s),
                    "card_last": float(min(p_e, cl["last"])) if (cl and p_s <= cl["last"] <= p_e) else float(p_e),
                    "artist": art,
                    "title": tit,
                    "ocr_lines": (cl["lines"][:12] if cl else []),
                    "hits": (cl["hits"] if cl else 0),
                    "anchor_type": "audio_ocr" if cl else "audio",
                })

    anchors.sort(key=lambda a: a["audio_start"])
    return anchors, parsed_by_sec, raw_ocr_by_sec


def _enrich_stage_titles_from_intros(
    source: Path,
    index: FrameIndex,
    workspace: Path,
    ocr: OCR | None,
    anchors: list[dict[str, Any]],
    *,
    kf_map: dict[int, Path] | None = None,
) -> None:
    """Probe intro lower-strip frames on every stage using universal credit-line anchoring (reusing 1280px keyframes)."""
    if ocr is None or not anchors or not source.is_file():
        return
    need_idxs = list(range(len(anchors)))

    probe_map: dict[int, list[int]] = {}
    all_secs: list[int] = []
    for idx in need_idxs:
        a = anchors[idx]
        s0 = float(a.get("audio_start", a["card_first"]))
        e0 = float(a.get("audio_end", a["card_last"]))
        offsets = [6.0, 13.0, 20.0]
        secs = [int(round(s0 + off)) for off in offsets if s0 + off < e0 - 6.0]
        probe_map[idx] = secs
        all_secs.extend(secs)

    # Use crisp 1920px frames for the 3 intro credit probes per stage so thin songwriting credit lines read at 100% clarity
    crisp_map = _extract_crisp_frames_at(source, index, all_secs, workspace, max_width=1920)
    if not crisp_map:
        return

    crop_dir = workspace / "universal-crisp-intro-crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict] = []
    job_sec: dict[int, int] = {}
    jid = 0
    y_top_lo, y_top_hi = 0.66, 0.96
    x_lo, x_hi = 0.04, 0.96
    for sec in sorted(crisp_map.keys()):
        img = cv2.imread(str(crisp_map[sec]))
        if img is None or img.size == 0:
            continue
        h, w = img.shape[:2]
        # Bottom intro slate band where universal songwriting credits & title cards appear
        crop = img[int(h * y_top_lo):int(h * y_top_hi), int(w * x_lo):int(w * x_hi)]
        if crop.size == 0:
            continue
        if w < 1600:
            crop = cv2.resize(crop, (int(crop.shape[1] * 1.5), int(crop.shape[0] * 1.5)), interpolation=cv2.INTER_CUBIC)
        out_p = crop_dir / f"intro_{sec:06d}.png"
        cv2.imwrite(str(out_p), crop)
        jobs.append({"id": jid, "path": str(out_p)})
        job_sec[jid] = sec
        jid += 1

    if not jobs:
        return
    try:
        raw_res = ocr.read(jobs, allow_partial=True, timeout=max(60, min(180, len(jobs) + 30)))
    except Exception:
        return

    # Map crop-local Vision (x, y) [bottom-up] back into full-frame [0..1] geometry for exact credit-line anchoring
    crop_h_frac = y_top_hi - y_top_lo
    crop_w_frac = x_hi - x_lo
    y_bot_offset = 1.0 - y_top_hi
    sec_lines: dict[int, list[dict]] = {}
    for j, lines in raw_res.items():
        if not lines or j not in job_sec:
            continue
        remapped: list[dict] = []
        for ln in lines:
            remapped.append({
                **ln,
                "x": x_lo + float(ln.get("x", 0.0)) * crop_w_frac,
                "y": y_bot_offset + float(ln.get("y", 0.0)) * crop_h_frac,
            })
        sec_lines[job_sec[j]] = remapped

    for idx in need_idxs:
        a = anchors[idx]
        existing_art = a.get("artist")
        existing_tit = a.get("title")
        # Pick the strongest known artist hint (preferring longer parenthetical artist like "RESCENE(리센느)")
        hints = [h for h in (existing_art, existing_tit) if h]
        known_artist = max(hints, key=lambda s: ("(" in s, len(s))) if hints else None
        found_arts: list[str] = []
        found_tits: list[str] = []
        for sec in probe_map.get(idx, []):
            lines = sec_lines.get(sec, [])
            if not lines:
                continue
            art_c, tit_c = _extract_credit_anchored_title(lines, known_artist=known_artist)
            if art_c:
                found_arts.append(art_c)
            if tit_c:
                found_tits.append(tit_c)
        if found_tits:
            best_tit = _choose_clean_label(found_tits)
            best_art = _choose_clean_label(found_arts) if found_arts else known_artist
            if best_art and best_tit:
                best_art, best_tit = _dedupe_artist_from_title(best_art, best_tit)
                a["artist"] = best_art
                a["title"] = best_tit
        elif existing_tit and not existing_art and "(" in existing_tit and ")" in existing_tit:
            a["artist"] = existing_tit
            a["title"] = None


def _probe_gap_ocr_text(
    source: Path,
    index: FrameIndex,
    workspace: Path,
    ocr: OCR | None,
    stage_candidates: list[dict[str, Any]],
    raw_ocr_by_sec: dict[int, list[dict]],
    *,
    kf_map: dict[int, Path] | None = None,
) -> None:
    """Sample 2-3 full frames per uncovered inter-stage/trailing gap >=10s for award/VCR/interview keywords."""
    if ocr is None or not source.is_file():
        return
    duration = float(index.duration)
    sorted_st = sorted(stage_candidates, key=lambda c: float(c.get("start_seconds", 0.0)))
    gap_windows: list[tuple[float, float]] = []
    cur = 0.0
    for st in sorted_st:
        s0 = float(st.get("start_seconds", 0.0))
        e0 = float(st.get("end_seconds", 0.0))
        if s0 - cur >= 10.0:
            gap_windows.append((cur, s0))
        cur = max(cur, e0)
    if duration - cur >= 10.0:
        gap_windows.append((cur, duration))

    probe_secs: list[int] = []
    for gs, ge in gap_windows:
        gdur = ge - gs
        for frac in (0.15, 0.40, 0.68):
            sec = int(round(gs + gdur * frac))
            if sec not in raw_ocr_by_sec:
                probe_secs.append(sec)
    if not probe_secs:
        return
    crisp_map = _resolve_ocr_frames(source, index, probe_secs, workspace, kf_map=kf_map, max_width=1280)
    if not crisp_map:
        return
    jobs = [{"id": i, "path": str(crisp_map[sec])} for i, sec in enumerate(sorted(crisp_map.keys()))]
    sec_by_id = {i: sec for i, sec in enumerate(sorted(crisp_map.keys()))}
    try:
        raw_res = ocr.read(jobs, allow_partial=True, timeout=max(45, min(120, len(jobs) * 2 + 20)))
    except Exception:
        return
    for jid, lines in raw_res.items():
        if lines and jid in sec_by_id:
            raw_ocr_by_sec[sec_by_id[jid]] = lines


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
    face_library: Path | None = None,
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
            # Defer back-to-back stage splitting to multi-modal OCR + visual novelty stage discovery!
            m_sp, s_sp, a_sp = _audio_windows_from_scores(sc, min_stage_seconds=min_stage, min_mc_seconds=min_mc, split_long=False)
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
    visual_novelty = _compute_visual_novelty(kf_secs, kf_feats)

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

    # 3. Audio-Visual-First Stage Discovery + Targeted 1280px OCR + Credit-Anchored Intro Titles
    if source.is_file() and index.duration >= 20.0 and music_spans:
        anchors, parsed_by_sec, raw_ocr_by_sec = _discover_audio_visual_stages(
            source, index, workspace, ocr, music_spans, scores, kf_secs, visual_novelty,
            min_stage_seconds=min_stage, kf_map=kf_map, progress=progress,
        )
        _enrich_stage_titles_from_intros(source, index, workspace, ocr, anchors, kf_map=kf_map)
        # Same-song reunion safety net: merge adjacent fragments of the exact same song separated by a brief non-speech dip
        reunited: list[dict[str, Any]] = []
        for a in anchors:
            if reunited:
                prev = reunited[-1]
                p_start = float(prev.get("audio_start", prev["card_first"]))
                p_end = float(prev.get("audio_end", prev["card_last"]))
                a_start = float(a.get("audio_start", a["card_first"]))
                a_end = float(a.get("audio_end", a["card_last"]))
                gap_len = a_start - p_end
                combined_dur = a_end - p_start
                distinct_titles = (
                    bool(prev.get("title")) and bool(a.get("title"))
                    and SequenceMatcher(None, _norm_key(prev["title"]), _norm_key(a["title"])).ratio() < 0.55
                    and min(len(_norm_key(prev["title"])), len(_norm_key(a["title"]))) >= 3
                )
                same_id = _same_song_or_artist((prev.get("artist"), prev.get("title")), (a.get("artist"), a.get("title")))
                gap_sp = 0.0
                gap_m = 0.0
                if scores.size > 0 and gap_len > 0:
                    g_mask = (scores[:, 0] >= p_end) & (scores[:, 0] <= a_start)
                    if g_mask.any():
                        gap_sp = float(scores[g_mask, 2].mean())
                        gap_m = float(scores[g_mask, 1].mean())
                if same_id and not distinct_titles and gap_len <= 14.0 and combined_dur <= 235.0 and (gap_sp < 0.38 or gap_m >= 0.50):
                    prev["audio_end"] = a_end
                    prev["card_last"] = max(float(prev["card_last"]), float(a["card_last"]))
                    prev["hits"] = int(prev.get("hits", 0)) + int(a.get("hits", 0))
                    if not prev.get("artist") and a.get("artist"):
                        prev["artist"] = a["artist"]
                    if not prev.get("title") and a.get("title"):
                        prev["title"] = a["title"]
                    continue
            reunited.append(a)
        anchors = reunited
    else:
        if music_spans:
            split_music: list[tuple[float, float]] = []
            for sp in music_spans:
                split_music.extend(
                    _split_long_music_span(
                        sp, scores, min_stage_seconds=min_stage, kf_secs=kf_secs, visual_novelty=visual_novelty,
                    )
                )
            music_spans = split_music
        parsed_by_sec, raw_ocr_by_sec = _scan_title_cards(
            kf_map, workspace, ocr, duration=index.duration, progress=progress,
            scores=scores, kf_feats=kf_feats, ocr_regions=cfg.get("ocr_regions"),
            return_all_text=True,
        )
        anchors = _group_ocr_stage_runs(parsed_by_sec, music_spans, min_stage_seconds=min_stage)
    watermark_scores = _compute_corner_watermark_scores(kf_map, kf_secs)

    # 4. X-Ray stage similarity cliffs + face-guided Opening Photo & Ending Fairy refinement
    xray_stages = _locate_xray_stage_edges(anchors, kf_secs, kf_feats, scores, index.duration)
    face_cache, mc_gallery, stage_galleries = _extend_stage_edges_with_faces(
        xray_stages, kf_map, kf_secs, kf_feats, scores, speech_spans, index.duration,
        source=source, index=index,
    )

    # 4b. Enrich stages with local FaceLibrary identities (zero extra video decoding!)
    from .faces import match_embeddings_to_library

    for idx_st, st in enumerate(xray_stages):
        gal = stage_galleries.get(idx_st, [])
        if not gal:
            continue
        lib_matches = match_embeddings_to_library(gal, library_path=face_library)
        strong_matches = [m for m in lib_matches if m["hits"] >= 2 or m["best_score"] >= 0.42]
        if not strong_matches:
            continue
        st["face_library_matches"] = [
            {
                "person_id": m["person_id"],
                "name": m["names"][0] if m.get("names") else m["person_id"],
                "group": m.get("group"),
                "hits": m["hits"],
                "score": round(float(m["best_score"]), 3),
            }
            for m in strong_matches[:4]
        ]
        st["roles"] = [
            {
                "name": m["names"][0] if m.get("names") else m["person_id"],
                "role": "performer",
            }
            for m in strong_matches[:6]
        ]
        if not st.get("artist"):
            top = strong_matches[0]
            st["artist"] = top.get("group") or (top["names"][0] if top.get("names") else top["person_id"])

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
            preset != "generic"
            and idx == len(xray_stages)
            and len(xray_stages) >= 2
            and any(abs(st["approx_start"] - sp_e) <= 10.0 and (sp_e - sp_s) >= 25.0 for sp_s, sp_e in speech_spans)
            and st["approx_start"] >= index.duration * 0.55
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
            **({"roles": st["roles"]} if st.get("roles") else {}),
            "evidence": {
                "anchor_type": st.get("anchor_type"),
                "card_span": [round(st["card_first"], 1), round(st["card_last"], 1)],
                "start_evidence": start_ev,
                "end_evidence": end_ev,
                "xray_curve": st.get("xray_curve", []),
                "ocr_lines": st.get("ocr_lines", [])[:8],
                **({"face_library_matches": st["face_library_matches"]} if st.get("face_library_matches") else {}),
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

    # Probe OCR on uncovered gaps >= 10s (Award scoreboards, VCR intros, Interviews) reusing 1280px keyframes
    if source.is_file() and index.duration >= 20.0:
        _probe_gap_ocr_text(source, index, workspace, ocr, candidates, raw_ocr_by_sec, kf_map=kf_map)

    # Add non-overlapping classified inter-stage & trailing blocks (Complete Award, Encore, VCR, Interview, MC, Ad)
    gap_candidates = _classify_inter_stage_gaps(
        source, index, candidates, scores, kf_map, parsed_by_sec, scene_predictions,
        face_cache, stage_galleries, mc_gallery, applause_spans, preset=preset,
        watermark_scores=watermark_scores, supported_kinds=cfg.get("supported_kinds"),
        raw_ocr_by_sec=raw_ocr_by_sec,
    )
    # Enrich award / encore / interview / mc gaps using cached SFace embeddings against local FaceLibrary
    for gc in gap_candidates:
        g_kind = gc.get("kind")
        if g_kind not in {"award", "encore", "interview", "mc"}:
            continue
        gs = float(gc.get("start_seconds", 0.0))
        ge = float(gc.get("end_seconds", 0.0))
        gap_vecs = [
            vec
            for sec, vecs in face_cache.items()
            if gs <= sec <= ge
            for vec in vecs
        ]
        if not gap_vecs:
            continue
        g_matches = match_embeddings_to_library(gap_vecs, library_path=face_library)
        strong_g = [m for m in g_matches if m["hits"] >= 2 or m["best_score"] >= 0.40]
        if not strong_g:
            continue
        role_label = "winner" if g_kind == "award" else ("mc" if g_kind == "mc" else "performer")
        gc["roles"] = [
            {"name": m["names"][0] if m.get("names") else m["person_id"], "role": role_label}
            for m in strong_g[:6]
        ]
        ev = gc.setdefault("evidence", {})
        ev["face_library_matches"] = [
            {
                "person_id": m["person_id"],
                "name": m["names"][0] if m.get("names") else m["person_id"],
                "group": m.get("group"),
                "hits": m["hits"],
                "score": round(float(m["best_score"]), 3),
            }
            for m in strong_g[:4]
        ]
        if not gc.get("artist") and g_kind in {"award", "encore", "interview"}:
            top = strong_g[0]
            gc["artist"] = top.get("group") or (top["names"][0] if top.get("names") else top["person_id"])
            if g_kind == "interview" and str(gc.get("title", "")).startswith("Interview"):
                gc["title"] = f"Interview · {gc['artist']}"
    candidates.extend(gap_candidates)

    # Enforce strict monotonic non-overlapping frame ranges and snap <4.0s non-stage slivers
    candidates.sort(key=lambda item: (int(item["suggested_start_frame"]), int(item["suggested_end_frame"])))
    reconciled: list[dict] = []
    for cand in candidates:
        sf = max(0, min(frame_count, int(cand["suggested_start_frame"])))
        ef = max(sf, min(frame_count, int(cand["suggested_end_frame"])))
        if reconciled:
            prev_ef = int(reconciled[-1]["suggested_end_frame"])
            if sf < prev_ef:
                sf = prev_ef
            elif (
                reconciled[-1].get("kind") not in {"stage", "encore"}
                and cand.get("kind") not in {"stage", "encore"}
                and 0 < (index.seconds(sf) - index.seconds(prev_ef)) < 4.0
            ):
                reconciled[-1]["suggested_end_frame"] = sf
                reconciled[-1]["end_seconds"] = round(index.seconds(sf), 3)
        if ef <= sf or (index.seconds(ef) - index.seconds(sf)) < 1.0:
            continue
        cand["suggested_start_frame"] = sf
        cand["suggested_end_frame"] = ef
        cand["start_seconds"] = round(index.seconds(sf), 3)
        cand["end_seconds"] = round(index.seconds(ef), 3)
        reconciled.append(cand)
    candidates = reconciled

    # ISDB-T BML / EIT cue fusion for precise broadcast cutting
    bml_summary: dict[str, Any] | None = None
    if source.suffix.lower() in {".ts", ".m2ts"}:
        try:
            from .bml import inspect_ts_bml, refine_candidates_with_bml

            bml_info = inspect_ts_bml(source)
            write_json(workspace / "bml.json", bml_info)
            candidates, bml_summary = refine_candidates_with_bml(index, candidates, bml_info)
            emit(progress, "bml", "finished", **bml_summary)
        except Exception as exc:
            warnings.append(f"BML inspection skipped: {exc}")

    # Post-gap Encore promotion: if the final stage immediately follows an Award announcement, promote it to Encore!
    if preset != "generic" and len(candidates) >= 2 and not any(c.get("kind") == "encore" for c in candidates):
        last_c = candidates[-1]
        prev_c = candidates[-2]
        if (
            last_c.get("kind") == "stage"
            and prev_c.get("kind") == "award"
            and (float(last_c["start_seconds"]) - float(prev_c["end_seconds"])) <= 18.0
            and (float(last_c["end_seconds"]) - float(last_c["start_seconds"])) <= 150.0
        ):
            old_last_id = last_c.get("id")
            last_c["kind"] = "encore"
            last_c["id"] = "encore-01"
            if prev_c.get("related_stage_id") == old_last_id:
                prev_c["related_stage_id"] = None
            if prev_c.get("related_stage_id"):
                last_c["related_stage_id"] = prev_c["related_stage_id"]
                winner_ref = next((c for c in candidates if c.get("id") == prev_c["related_stage_id"]), None)
                if winner_ref is not None:
                    if winner_ref.get("artist"):
                        last_c["artist"] = winner_ref["artist"]
                    if winner_ref.get("title"):
                        last_c["title"] = winner_ref["title"]
            elif not last_c.get("title"):
                last_c["title"] = "Encore Stage"

    # Persist structured X-Ray multi-modal telemetry (workspace/xray.json) for Studio Inspector UI
    xray_samples: list[dict[str, Any]] = []
    if kf_secs:
        stimes = scores[:, 0] if scores.size > 0 else np.empty(0)
        sec_to_idx = {sec: i for i, sec in enumerate(kf_secs)}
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
            k_i = sec_to_idx.get(sec, -1)
            nov_val = round(float(visual_novelty[k_i]), 3) if 0 <= k_i < len(visual_novelty) else 0.0
            xray_samples.append({
                "t": round(float(sec), 2),
                "music": m_val,
                "speech": sp_val,
                "singing": sng_val,
                "novelty": nov_val,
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
        "bml": bml_summary,
        "candidates": candidates,
        "warnings": warnings,
    }
