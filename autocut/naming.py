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
VIDEO_LABELS = {"mpeg2-smart": "MPEG2", "ffv1": "FFV1", "h264": "H264",
                "hevc-videotoolbox": "HEVC", "hevc-smart": "HEVC", "stream-copy": "COPY"}
INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)", re.I)


def broadcast_prefix(source: Path) -> str | None:
    stem = normalize("NFC", source.stem)
    match = re.match(r"^(\d{6}) (.+?)\s+(?:\(\s*\d+\s*회\s*\)|\d+\s*회\b)", stem)
    return " ".join(match.groups()) if match else None


def render_filename(
    source: Path, segment: dict, video: dict, codec: str, audio_codec: str | None,
    *, prefix: str | None = None, template: str | None = None, date: str | None = None,
    release_tag: str | None = None,
) -> str:
    identifier, kind = segment["id"], segment["kind"]
    label = segment.get("filename_label") or segment.get("title") or identifier
    artist = segment.get("artist") or ""
    if any(not isinstance(value, str) for value in (label, artist, prefix or "", release_tag or "")):
        raise MediaError("Filename fields must be text.")
    content = f"{artist} - {label}" if artist else label
    if template is None and prefix is None and release_tag is None:
        title = segment.get("title") or kind
        stem = re.sub(r'[^\w.() &-]', "_", f"{identifier} {title}")[:130].rstrip(" .")
        return f"{stem}.mkv"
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
    stem = INVALID.sub("_", stem.removesuffix(".mkv")).strip(" .")
    if not stem:
        raise MediaError("Filename template produced an empty name.")
    if DEVICE.match(stem):
        stem = "_" + stem
    if len(stem.encode("utf-8")) > 240:
        raise MediaError("Filename exceeds 240 UTF-8 bytes. Use a shorter template.")
    return stem + ".mkv"
