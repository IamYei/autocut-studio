"""Rich metadata sidecar exporters, container tag builders, and setlist reconciliation."""

from __future__ import annotations

import csv
import io
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from unicodedata import normalize
from xml.etree import ElementTree as ET

from .media import MediaError


def normalize_match_text(text: str | None) -> str:
    if not text:
        return ""
    value = normalize("NFKC", text).casefold()
    value = re.sub(r"[\s\-_.,!?'\"()\[\]{}:;/\\·•~]+", "", value)
    return value


def build_ffmetadata(
    segment: dict,
    *,
    global_metadata: dict | None = None,
    chapters: list[dict] | None = None,
) -> str:
    """Build an FFmpeg FFMETADATA1 file with rich container tags and chapters."""
    lines = [";FFMETADATA1"]

    def esc(value: object) -> str:
        text = str(value)
        for char in ("\\", "=", ";", "#", "\n"):
            text = text.replace(char, "\\" + char)
        return text

    tags: dict[str, str] = {}
    if global_metadata:
        for key, value in global_metadata.items():
            if value is not None and str(value).strip():
                tags[str(key).upper()] = str(value).strip()

    title = segment.get("filename_label") or segment.get("title") or segment.get("id")
    artist = segment.get("artist")
    if title:
        tags.setdefault("TITLE", str(title))
    if artist:
        tags.setdefault("ARTIST", str(artist))
    if segment.get("kind"):
        tags.setdefault("GENRE", f"K-Pop / {segment['kind']}")
    if segment.get("award"):
        tags.setdefault("AWARD", str(segment["award"]))
    if segment.get("event"):
        tags.setdefault("ALBUM", str(segment["event"]))
    if segment.get("date"):
        tags.setdefault("DATE", str(segment["date"]))
    if segment.get("notes"):
        tags.setdefault("COMMENT", str(segment["notes"]))
    if segment.get("roles"):
        roles_text = "; ".join(
            f"{entry.get('name', '')} ({entry.get('role', 'performer')})"
            for entry in segment["roles"]
            if isinstance(entry, dict) and entry.get("name")
        )
        if roles_text:
            tags["PERFORMERS"] = roles_text
    if isinstance(segment.get("custom_metadata"), dict):
        for key, value in segment["custom_metadata"].items():
            if key and value is not None and str(value).strip():
                tags[str(key).strip().upper()] = str(value).strip()
    tags.setdefault("ENCODER_TOOL", "AutoCut Studio")

    for key, value in tags.items():
        lines.append(f"{key}={esc(value)}")

    origin_sec = float(segment.get("start_seconds", 0.0))
    for chapter in chapters or segment.get("chapters", []) or []:
        start_ms = max(0, int(round((float(chapter.get("start_seconds", origin_sec)) - origin_sec) * 1000)))
        end_ms = max(start_ms + 1, int(round((float(chapter.get("end_seconds", origin_sec)) - origin_sec) * 1000)))
        ch_title = chapter.get("title") or chapter.get("id") or chapter.get("kind") or "Chapter"
        lines.extend([
            "",
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={start_ms}",
            f"END={end_ms}",
            f"title={esc(ch_title)}",
        ])

    return "\n".join(lines) + "\n"


def export_timeline_csv(segments: list[dict], destination: Path, *, bom: bool = True) -> Path:
    """Export segments and chapters to UTF-8 CSV with exact frame and timecode columns."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if bom else "utf-8"
    fieldnames = [
        "unit", "id", "parent_id", "kind", "artist", "title", "filename_label",
        "start_frame", "end_frame", "start_seconds", "end_seconds", "duration_seconds",
        "state", "award", "notes",
    ]
    with destination.open("w", encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for seg in segments:
            s_sec = float(seg.get("start_seconds", 0.0))
            e_sec = float(seg.get("end_seconds", 0.0))
            writer.writerow({
                "unit": "segment",
                "id": seg.get("id", ""),
                "parent_id": "",
                "kind": seg.get("kind", ""),
                "artist": seg.get("artist", ""),
                "title": seg.get("title", ""),
                "filename_label": seg.get("filename_label", ""),
                "start_frame": seg.get("start_frame", ""),
                "end_frame": seg.get("end_frame", ""),
                "start_seconds": f"{s_sec:.6f}",
                "end_seconds": f"{e_sec:.6f}",
                "duration_seconds": f"{max(0.0, e_sec - s_sec):.6f}",
                "state": seg.get("state", ""),
                "award": seg.get("award", ""),
                "notes": seg.get("notes", ""),
            })
            for ch in seg.get("chapters", []) or []:
                cs = float(ch.get("start_seconds", 0.0))
                ce = float(ch.get("end_seconds", 0.0))
                writer.writerow({
                    "unit": "chapter",
                    "id": ch.get("id", ""),
                    "parent_id": seg.get("id", ""),
                    "kind": ch.get("kind", ""),
                    "artist": ch.get("artist", seg.get("artist", "")),
                    "title": ch.get("title", ""),
                    "filename_label": ch.get("filename_label", ""),
                    "start_frame": ch.get("start_frame", ""),
                    "end_frame": ch.get("end_frame", ""),
                    "start_seconds": f"{cs:.6f}",
                    "end_seconds": f"{ce:.6f}",
                    "duration_seconds": f"{max(0.0, ce - cs):.6f}",
                    "state": ch.get("state", ""),
                    "award": ch.get("award", ""),
                    "notes": ch.get("notes", ""),
                })
    return destination


def _mkv_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:012.9f}"


def export_mkv_chapters_xml(segments: list[dict], destination: Path) -> Path:
    """Export segments (and nested chapters) to standard Matroska Chapters XML."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("Chapters")
    edition = ET.SubElement(root, "EditionEntry")
    for idx, seg in enumerate(segments, 1):
        atom = ET.SubElement(edition, "ChapterAtom")
        ET.SubElement(atom, "ChapterUID").text = str(100000 + idx)
        ET.SubElement(atom, "ChapterTimeStart").text = _mkv_timestamp(float(seg.get("start_seconds", 0.0)))
        ET.SubElement(atom, "ChapterTimeEnd").text = _mkv_timestamp(float(seg.get("end_seconds", 0.0)))
        disp = ET.SubElement(atom, "ChapterDisplay")
        label = seg.get("title") or seg.get("filename_label") or seg.get("id") or f"Segment {idx}"
        if seg.get("artist") and seg["artist"] not in label:
            label = f"{seg['artist']} - {label}"
        ET.SubElement(disp, "ChapterString").text = label
        ET.SubElement(disp, "ChapterLanguage").text = "und"
        for c_idx, ch in enumerate(seg.get("chapters", []) or [], 1):
            sub = ET.SubElement(atom, "ChapterAtom")
            ET.SubElement(sub, "ChapterUID").text = str(100000 + idx * 1000 + c_idx)
            ET.SubElement(sub, "ChapterTimeStart").text = _mkv_timestamp(float(ch.get("start_seconds", 0.0)))
            ET.SubElement(sub, "ChapterTimeEnd").text = _mkv_timestamp(float(ch.get("end_seconds", 0.0)))
            cdisp = ET.SubElement(sub, "ChapterDisplay")
            ET.SubElement(cdisp, "ChapterString").text = ch.get("title") or ch.get("id") or f"Chapter {c_idx}"
            ET.SubElement(cdisp, "ChapterLanguage").text = "und"
    ET.indent(root, space="  ")
    xml_bytes = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")
    destination.write_bytes(xml_bytes)
    return destination


def _smpte(seconds: float, fps: float = 30.0) -> str:
    fps_int = max(1, int(round(fps)))
    total_frames = max(0, int(round(seconds * fps_int)))
    frames = total_frames % fps_int
    total_secs = total_frames // fps_int
    secs = total_secs % 60
    minutes = (total_secs // 60) % 60
    hours = total_secs // 3600
    return f"{hours:02d}:{minutes:02d}:{secs:02d}:{frames:02d}"


def export_cmx3600_edl(segments: list[dict], destination: Path, *, title: str = "AutoCut", fps: float = 30.0) -> Path:
    """Export segments to a CMX 3600 EDL for NLE interchange (Premiere / DaVinci)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    rec_cursor = 0.0
    edit_no = 1
    for seg in segments:
        if seg.get("kind") == "unclassified":
            continue
        start = float(seg.get("start_seconds", 0.0))
        end = float(seg.get("end_seconds", 0.0))
        dur = max(0.0, end - start)
        if dur <= 0:
            continue
        lines.append(
            f"{edit_no:03d}  AX       AA/V  C        "
            f"{_smpte(start, fps)} {_smpte(end, fps)} "
            f"{_smpte(rec_cursor, fps)} {_smpte(rec_cursor + dur, fps)}"
        )
        clip_name = f"{seg.get('artist', '')} - {seg.get('title', seg.get('id', ''))}".strip(" -")
        lines.append(f"* FROM CLIP NAME: {clip_name}")
        lines.append(f"* COMMENT: kind={seg.get('kind', '')} id={seg.get('id', '')}")
        rec_cursor += dur
        edit_no += 1
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def parse_setlist_csv(path: Path) -> list[dict]:
    """Parse a show setlist CSV (order, artist, title, kind, notes)."""
    text = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise MediaError("Setlist CSV has no header row.")
    rows = []
    for idx, raw in enumerate(reader, 1):
        lowered = {str(k).strip().casefold(): (v or "").strip() for k, v in raw.items() if k is not None}
        artist = lowered.get("artist") or lowered.get("performer") or lowered.get("艺人") or ""
        title = lowered.get("title") or lowered.get("song") or lowered.get("曲目") or ""
        kind = lowered.get("kind") or lowered.get("type") or lowered.get("类型") or "stage"
        order_raw = lowered.get("order") or lowered.get("index") or lowered.get("顺序") or str(idx)
        try:
            order = int(order_raw)
        except ValueError:
            order = idx
        if not artist and not title:
            continue
        rows.append({
            "order": order,
            "artist": artist,
            "title": title,
            "kind": kind.casefold(),
            "notes": lowered.get("notes") or lowered.get("备注") or "",
        })
    return sorted(rows, key=lambda item: item["order"])


def _match_aliases(text: str | None) -> list[str]:
    if not text:
        return []
    parts = [text]
    for group in re.findall(r"\(([^)]+)\)", text):
        parts.append(group)
    stripped = re.sub(r"\([^)]*\)", " ", text)
    if stripped.strip():
        parts.append(stripped)
    seen: list[str] = []
    for part in parts:
        norm = normalize_match_text(part)
        if norm and norm not in seen:
            seen.append(norm)
    return seen


def _fold_ocr_lookalikes(token: str) -> str:
    return (
        token.replace("0", "o")
        .replace("1", "i")
        .replace("!", "i")
        .replace("@", "a")
        .replace("rn", "m")
    )


def _fuzzy_match_score(a_raw: str | None, b_raw: str | None) -> float:
    aliases_a = _match_aliases(a_raw)
    aliases_b = _match_aliases(b_raw)
    if not aliases_a or not aliases_b:
        return 0.0
    best = 0.0
    for a in aliases_a:
        fa = _fold_ocr_lookalikes(a)
        for b in aliases_b:
            fb = _fold_ocr_lookalikes(b)
            if a == b or fa == fb:
                return 1.0
            if a in b or b in a or fa in fb or fb in fa:
                ratio = min(len(a), len(b)) / max(len(a), len(b))
                best = max(best, max(0.86, ratio))
            sim = SequenceMatcher(None, fa, fb).ratio()
            if sim >= 0.72:
                best = max(best, sim)
    return best


def reconcile_setlist(setlist: list[dict], segments: list[dict]) -> dict:
    """Compare an imported setlist against detected/reviewed segments with fuzzy/alias matching."""
    stage_like = [
        seg for seg in segments
        if seg.get("kind") in {"stage", "encore", "award", "special", "collab"}
    ]
    used_seg_ids: set[str] = set()
    matched = []
    missing = []
    duplicates = []

    for entry in setlist:
        hits = []
        for seg in stage_like:
            t_score = _fuzzy_match_score(
                entry.get("title"), seg.get("filename_label") or seg.get("title"),
            )
            a_score = _fuzzy_match_score(entry.get("artist"), seg.get("artist"))
            if not a_score and entry.get("artist"):
                a_score = 0.75 * _fuzzy_match_score(
                    entry.get("artist"), seg.get("filename_label") or seg.get("title"),
                )
            score = 0.6 * t_score + 0.4 * a_score
            if score >= 0.42 or (t_score >= 0.85 and not entry.get("artist")) or (a_score >= 0.85 and not entry.get("title")):
                hits.append((score, seg))
        hits.sort(key=lambda item: (-item[0], item[1].get("start_frame", 0)))
        if not hits:
            missing.append(entry)
        else:
            best_score, best_seg = hits[0]
            used_seg_ids.add(best_seg["id"])
            matched.append({
                "setlist_order": entry["order"],
                "artist": entry["artist"],
                "title": entry["title"],
                "segment_id": best_seg["id"],
                "start_frame": best_seg.get("start_frame"),
                "end_frame": best_seg.get("end_frame"),
                "score": round(best_score, 3),
            })
            if len(hits) > 1:
                duplicates.append({
                    "setlist_order": entry["order"],
                    "artist": entry["artist"],
                    "title": entry["title"],
                    "segment_ids": [seg["id"] for _, seg in hits],
                })

    extra_segments = [
        {
            "id": seg["id"],
            "kind": seg.get("kind"),
            "artist": seg.get("artist"),
            "title": seg.get("title"),
            "start_frame": seg.get("start_frame"),
            "end_frame": seg.get("end_frame"),
        }
        for seg in stage_like
        if seg["id"] not in used_seg_ids
    ]

    return {
        "schema": "autocut.setlist-reconcile.v1",
        "total_setlist": len(setlist),
        "matched_count": len(matched),
        "missing_count": len(missing),
        "duplicate_count": len(duplicates),
        "extra_count": len(extra_segments),
        "matched": matched,
        "missing": missing,
        "duplicates": duplicates,
        "extra_segments": extra_segments,
    }
