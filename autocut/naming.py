from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from string import Formatter
from unicodedata import normalize

from .media import MediaError

BROADCAST_TEMPLATE = "{broadcast_prefix} {title} {res}.{codec}{audio_suffix}{tag_suffix}"
MNET_TEMPLATE = "{date}.Mnet Plus.{title}.WEB-DL.{res}.{codec}{tag_suffix}"
AWARD_TEMPLATE = "{date} {event} {title} {res}.{codec}{audio_suffix}{tag_suffix}"
VIDEO_LABELS = {
    "mpeg2-smart": "MPEG2",
    "ffv1": "FFV1",
    "h264": "H264",
    "h264-hw": "H264",
    "h264-nvenc": "H264",
    "h264-qsv": "H264",
    "h264-amf": "H264",
    "hevc-videotoolbox": "HEVC",
    "hevc-hw": "HEVC",
    "hevc-nvenc": "HEVC",
    "hevc-qsv": "HEVC",
    "hevc-amf": "HEVC",
    "hevc-smart": "HEVC",
    "stream-copy": "COPY",
}
SUPPORTED_CONTAINERS = ("auto", "mkv", "mp4", "ts", "mov")
INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)", re.I)


def broadcast_prefix(source: Path) -> str | None:
    stem = normalize("NFC", source.stem)
    match = re.match(r"^(\d{6}) (.+?)\s+(?:\(\s*\d+\s*회\s*\)|\d+\s*회\b)", stem)
    return " ".join(match.groups()) if match else None


def parse_source_metadata(source: Path) -> dict:
    """Infer date, show/event name, episode, preset, naming template, and container from filename."""
    stem = normalize("NFC", source.stem)
    lower = stem.casefold()
    ext = source.suffix.lower().lstrip(".")
    if ext == "m2ts":
        ext = "ts"
    container = ext if ext in {"mkv", "mp4", "ts", "mov"} else "mkv"

    # Extract date: YYMMDD or YYYYMMDD or YYYY-MM-DD / YYYY.MM.DD
    date_yymmdd = ""
    m_ymd = re.search(r"(?:^|[ ._\-\[])((?:20)?(\d{2}))[.\-_]?(\d{2})[.\-_]?(\d{2})(?=[ ._\-\]]|$)", stem)
    if m_ymd:
        cand = f"{m_ymd.group(2)}{m_ymd.group(3)}{m_ymd.group(4)}"
        try:
            datetime.strptime(cand, "%y%m%d")
            date_yymmdd = cand
        except ValueError:
            pass

    ep_match = re.search(r"(?:\(\s*(\d+)\s*회\s*\)|(\d+)\s*회\b|\b[Ee][Pp]\.?\s*(\d+)\b|\bE(\d{2,4})\b)", stem)
    episode = next((g for g in ep_match.groups() if g), "") if ep_match else ""

    prefix = broadcast_prefix(source) or ""
    if not prefix and date_yymmdd:
        # Try clean leading prefix before resolution/codec tokens
        clean = re.sub(r"\b(?:2160p|1080[pi]|720p|4K|UHD|HDTV|WEB-DL|MPEG2|HEVC|H\.?264|H\.?265|AAC|AC3|FLAC)\b.*", "", stem, flags=re.I).strip(" ._-")
        if clean:
            prefix = clean

    # Infer show/event name
    event = prefix
    if date_yymmdd and event.startswith(date_yymmdd):
        event = event[len(date_yymmdd):].strip(" ._-")
    if not event:
        event = stem

    # Infer program archetype preset
    if "인기가요" in lower or "inkigayo" in lower:
        preset = "inkigayo"
    elif "뮤직뱅크" in lower or "music bank" in lower or "musicbank" in lower or "music-bank" in lower:
        preset = "music-bank"
    elif any(k in lower for k in ("mama", "mma", "gda", "golden disc", "aaa", "awards", "시상식", "대상")):
        preset = "award-show"
    elif any(k in lower for k in ("가요대전", "가요대축제", "가요대제전", "gayo", "song festival")):
        preset = "gayo-festival"
    elif any(k in lower for k in ("kcon", "concert", "festival", "콘서트", "페스티벌", "tour")):
        preset = "concert-festival"
    elif any(k in lower for k in ("엠카운트다운", "m countdown", "mcountdown", "음악중심", "music core", "더쇼", "the show", "쇼챔피언", "show champion")):
        preset = "weekly-music"
    else:
        preset = "auto"

    # Infer naming preset
    if "mnet plus" in lower and "web-dl" in lower:
        naming_preset = "mnet-plus"
    elif preset == "award-show":
        naming_preset = "award"
    elif prefix:
        naming_preset = "broadcast"
    else:
        naming_preset = "clean"

    return {
        "date": date_yymmdd,
        "broadcast_prefix": prefix,
        "event": event,
        "episode": episode,
        "program_preset": preset,
        "naming_preset": naming_preset,
        "container": container,
    }


def resolve_container_ext(source: Path, container: str = "auto", codec: str | None = None) -> str:
    """Resolve output container extension (without leading dot), auto-matching source by default."""
    norm = (container or "auto").lower().lstrip(".")
    if norm == "m2ts":
        norm = "ts"
    if norm not in SUPPORTED_CONTAINERS:
        raise MediaError(f"Unsupported output container: {container!r}. Supported: {SUPPORTED_CONTAINERS}")
    if norm == "auto":
        src_ext = source.suffix.lower().lstrip(".")
        if src_ext == "m2ts":
            src_ext = "ts"
        norm = src_ext if src_ext in {"mkv", "mp4", "ts", "mov"} else "mkv"
    # FFV1 lossless or smart-render MKV paths require Matroska container
    if codec == "ffv1" and norm != "mkv":
        norm = "mkv"
    if codec in {"mpeg2-smart", "hevc-smart"} and norm != "mkv":
        norm = "mkv"
    return norm


def render_filename(
    source: Path, segment: dict, video: dict, codec: str, audio_codec: str | None,
    *, prefix: str | None = None, template: str | None = None, date: str | None = None,
    release_tag: str | None = None, container: str = "mkv",
) -> str:
    ext = "." + resolve_container_ext(source, container, codec)
    identifier, kind = segment["id"], segment["kind"]
    label = segment.get("filename_label") or segment.get("title") or identifier
    artist = segment.get("artist") or ""
    if any(not isinstance(value, str) for value in (label, artist, prefix or "", release_tag or "")):
        raise MediaError("Filename fields must be text.")
    artist, label = artist.strip(), label.strip()
    if artist and not segment.get("filename_label"):
        # Older detectors stored the entire title card in title.
        if label.casefold().startswith(f"{artist.casefold()} - "):
            label = label[len(artist) + 3:].strip()
        else:
            for separator in (" - ", " "):
                if label.casefold().endswith(f"{separator}{artist.casefold()}"):
                    label = label[:-(len(separator) + len(artist))].strip()
                    break
    content = f"{artist} - {label}" if artist else label
    if template is None and prefix is None and release_tag is None:
        title = content if artist else segment.get("title") or kind
        stem = re.sub(r'[^\w.() &-]', "_", f"{identifier} {title}")[:130].rstrip(" .")
        return f"{stem}{ext}"
    if date is None:
        match = re.match(r"^(\d{6})(?=[ ._\-]|$)", prefix or source.stem)
        date = match[1] if match else ""
    elif prefix is not None and re.match(r"^\d{6} ", prefix):
        prefix = f"{date}{prefix[6:]}"
    if date:
        try:
            if not re.fullmatch(r"\d{6}", date):
                raise ValueError
            datetime.strptime(date, "%y%m%d")
        except (TypeError, ValueError) as exc:
            raise MediaError("Filename date must be YYMMDD.") from exc
    scan = "i" if video.get("field_order") in {"tt", "tb", "bt", "bb"} else "p"
    audio = audio_codec.upper() if audio_codec else ""
    fields = {
        "date": date, "broadcast_prefix": prefix or "", "title": content, "label": label,
        "artist": artist, "kind": kind, "id": identifier, "res": f"{video['height']}{scan}",
        "codec": VIDEO_LABELS[codec], "audio": audio, "audio_suffix": f".{audio}" if audio else "",
        "tag": release_tag or "", "tag_suffix": f"-{release_tag}" if release_tag else "",
        "event": str(segment.get("event") or ""),
        "award": str(segment.get("award") or ""),
        "episode": str(segment.get("episode") or ""),
    }
    selected_template = template
    if selected_template is None:
        selected_template = BROADCAST_TEMPLATE if prefix else "{title} {res}.{codec}{audio_suffix}{tag_suffix}"
    parts = []
    try:
        for literal, field, spec, conversion in Formatter().parse(selected_template):
            parts.append(literal)
            if field is None:
                continue
            if field not in fields or spec or conversion:
                raise MediaError(f"Unsupported filename template field: {field}")
            if not fields[field] and field in {"date", "broadcast_prefix"}:
                raise MediaError(f"Missing filename field: {field}")
            parts.append(fields[field])
    except ValueError as exc:
        raise MediaError("Invalid filename template.") from exc
    stem = normalize("NFC", " ".join("".join(parts).split()))
    for known_ext in (".mkv", ".mp4", ".ts", ".mov"):
        if stem.lower().endswith(known_ext):
            stem = stem[:-len(known_ext)]
            break
    stem = INVALID.sub("_", stem).strip(" .")
    if not stem:
        raise MediaError("Filename template produced an empty name.")
    if DEVICE.match(stem):
        stem = "_" + stem
    if len(stem.encode("utf-8")) > 240:
        raise MediaError("Filename exceeds 240 UTF-8 bytes. Use a shorter template.")
    return stem + ext
