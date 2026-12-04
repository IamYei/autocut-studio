"""High-speed studio thumbnail contact sheet (collage) generator.

Extracts evenly spaced preview tiles using fast keyframe-assisted parallel FFmpeg
seeks and renders a crisp, CJK/Hangul-aware metadata contact sheet suitable for
archiving and sharing K-pop broadcast cuts.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

from .media import MediaError, ffprobe

THEMES: dict[str, dict[str, tuple[int, int, int] | tuple[int, int, int, int]]] = {
    "studio-dark": {
        "bg": (12, 15, 22),
        "header_bg": (20, 25, 36),
        "card_bg": (18, 22, 32),
        "border": (40, 49, 68),
        "accent": (255, 77, 109),
        "accent_alt": (255, 176, 32),
        "text": (244, 246, 250),
        "muted": (154, 165, 184),
        "pill_bg": (11, 13, 18, 210),
        "pill_text": (244, 246, 250),
    },
    "studio-light": {
        "bg": (245, 247, 251),
        "header_bg": (255, 255, 255),
        "card_bg": (255, 255, 255),
        "border": (218, 226, 238),
        "accent": (225, 29, 72),
        "accent_alt": (217, 119, 6),
        "text": (15, 23, 42),
        "muted": (71, 85, 105),
        "pill_bg": (15, 23, 42, 200),
        "pill_text": (255, 255, 255),
    },
    "cinema": {
        "bg": (7, 8, 11),
        "header_bg": (13, 15, 20),
        "card_bg": (10, 12, 16),
        "border": (32, 36, 46),
        "accent": (56, 189, 248),
        "accent_alt": (167, 139, 250),
        "text": (241, 245, 249),
        "muted": (148, 163, 184),
        "pill_bg": (0, 0, 0, 215),
        "pill_text": (248, 250, 252),
    },
}


@dataclass(frozen=True)
class CollageOptions:
    cols: int = 4
    rows: int = 4
    tile_width: int = 480
    theme: str = "studio-dark"
    title: str | None = None
    artist: str | None = None
    subtitle: str | None = None
    show_timestamps: bool = True
    show_header: bool = True
    deinterlace: bool = True
    jpeg_quality: int = 92
    max_workers: int = 4


def parse_grid(spec: str) -> tuple[int, int]:
    cleaned = spec.lower().replace("×", "x").strip()
    if "x" not in cleaned:
        raise MediaError(f"Invalid collage grid {spec!r}; expected COLSxROWS (e.g. 4x4).")
    left, right = cleaned.split("x", 1)
    try:
        cols, rows = int(left), int(right)
    except ValueError as exc:
        raise MediaError(f"Invalid collage grid {spec!r}; expected integers.") from exc
    if not (1 <= cols <= 10 and 1 <= rows <= 10):
        raise MediaError("Collage columns and rows must each be between 1 and 10.")
    return cols, rows


def _candidate_fonts(mono: bool = False) -> Iterable[str]:
    if sys.platform == "darwin":
        if mono:
            return (
                "/System/Library/Fonts/SFNSMono.ttf",
                "/System/Library/Fonts/Menlo.ttc",
                "/System/Library/Fonts/Courier.ttc",
            )
        return (
            "/System/Library/Fonts/AppleSDGothicNeo.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        )
    if sys.platform == "win32":
        root = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        if mono:
            return (str(root / "consola.ttf"), str(root / "lucon.ttf"))
        return (
            str(root / "malgun.ttf"),
            str(root / "msyh.ttc"),
            str(root / "segoeui.ttf"),
            str(root / "arial.ttf"),
        )
    if mono:
        return (
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        )
    return (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )


def _load_font(size: int, *, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _candidate_fonts(mono=mono):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def format_timecode(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_bytes(size: int) -> str:
    value = float(max(0, size))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{size} B"


def _probe_media(source: Path) -> dict:
    info = ffprobe("-show_streams", "-show_format", str(source))
    video = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"
         and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    if video is None:
        raise MediaError(f"No video stream found in {source.name}.")
    audio = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    fmt = info.get("format", {})
    duration = float(fmt.get("duration") or video.get("duration") or 0.0)
    if duration <= 0:
        raise MediaError(f"Could not determine duration for {source.name}.")
    width = int(video.get("width", 1920))
    height = int(video.get("height", 1080))
    interlaced = video.get("field_order") in {"tt", "bb", "tb", "bt"}
    bitrate = int(fmt.get("bit_rate") or 0)
    size = int(fmt.get("size") or source.stat().st_size)
    return {
        "video": video,
        "audio": audio,
        "duration": duration,
        "width": width,
        "height": height,
        "interlaced": interlaced,
        "bitrate": bitrate,
        "size": size,
        "video_codec": str(video.get("codec_name", "")).upper(),
        "audio_summary": ", ".join(
            f"{str(track.get('codec_name', '')).upper()} {track.get('channels', '?')}ch"
            for track in audio[:2]
        ) or "No Audio",
    }


def _extract_tile(
    source: Path,
    timestamp: float,
    output_path: Path,
    *,
    tile_width: int,
    tile_height: int,
    deinterlace: bool,
    interlaced: bool,
) -> tuple[float, Path]:
    filters = []
    if deinterlace and interlaced:
        filters.append("yadif=mode=send_frame")
    filters.append(f"scale={tile_width}:{tile_height}:force_original_aspect_ratio=decrease")
    filters.append(f"pad={tile_width}:{tile_height}:(ow-iw)/2:(oh-ih)/2:color=black")
    # Fast keyframe seek with 1.5s decoder preroll prevents open-GOP block artifacts
    # on interlaced MPEG-2 and broadcast HEVC streams while staying fast.
    preroll = min(1.5, max(0.0, timestamp))
    coarse = max(0.0, timestamp - preroll)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{coarse:.3f}",
        "-i", str(source),
        "-ss", f"{preroll:.3f}",
        "-frames:v", "1", "-an", "-sn",
        "-vf", ",".join(filters),
        "-q:v", "2", "-y", str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return timestamp, output_path


def generate_collage(
    source: Path,
    destination: Path,
    options: CollageOptions | None = None,
) -> dict:
    """Generate a high-DPI thumbnail contact sheet image for a video file."""
    opts = options or CollageOptions()
    if opts.theme not in THEMES:
        raise MediaError(f"Unsupported collage theme: {opts.theme!r}. Choose from {sorted(THEMES)}.")
    source = source.resolve(strict=True)
    destination = destination.resolve()
    media = _probe_media(source)
    palette = THEMES[opts.theme]

    count = opts.cols * opts.rows
    duration = media["duration"]
    # Sample interiors cleanly (avoid pure black frames at 0.0 and EOF).
    margin = min(duration * 0.03, 2.5)
    usable = max(0.05, duration - 2 * margin)
    if count == 1:
        timestamps = [duration / 2.0]
    else:
        step = usable / (count - 1)
        timestamps = [margin + i * step for i in range(count)]

    aspect = media["height"] / max(1, media["width"])
    tile_w = max(160, opts.tile_width)
    tile_h = max(90, int(round(tile_w * aspect)) // 2 * 2)

    padding = 24
    gap = 12
    header_h = 112 if opts.show_header else 0
    canvas_w = padding * 2 + opts.cols * tile_w + (opts.cols - 1) * gap
    canvas_h = header_h + padding * 2 + opts.rows * tile_h + (opts.rows - 1) * gap

    with tempfile.TemporaryDirectory(prefix="autocut-collage-") as tmp:
        tmp_dir = Path(tmp)
        jobs = [
            (idx, ts, tmp_dir / f"tile-{idx:03d}.jpg")
            for idx, ts in enumerate(timestamps)
        ]
        extracted: dict[int, tuple[float, Path]] = {}
        workers = max(1, min(opts.max_workers, len(jobs)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _extract_tile,
                    source,
                    ts,
                    tile_path,
                    tile_width=tile_w,
                    tile_height=tile_h,
                    deinterlace=opts.deinterlace,
                    interlaced=media["interlaced"],
                ): idx
                for idx, ts, tile_path in jobs
            }
            for future, idx in futures.items():
                extracted[idx] = future.result()

        canvas = Image.new("RGB", (canvas_w, canvas_h), palette["bg"])
        draw = ImageDraw.Draw(canvas, "RGBA")

        if opts.show_header:
            draw.rectangle([(0, 0), (canvas_w, header_h)], fill=palette["header_bg"])
            draw.rectangle([(0, header_h - 3), (canvas_w, header_h)], fill=palette["border"])
            draw.rectangle([(0, 0), (6, header_h)], fill=palette["accent"])

            title_font = _load_font(28)
            sub_font = _load_font(17)
            mono_font = _load_font(15, mono=True)

            display_title = opts.title or source.stem
            if opts.artist and opts.artist.casefold() not in display_title.casefold():
                display_title = f"{opts.artist} — {display_title}"
            draw.text((padding + 8, 18), display_title, fill=palette["text"], font=title_font)

            scan = "i" if media["interlaced"] else "p"
            bitrate_mbps = f"{media['bitrate'] / 1_000_000:.1f} Mbps" if media["bitrate"] else "VBR"
            tech_line = (
                f"{media['width']}×{media['height']}{scan} · {media['video_codec']} · "
                f"{media['audio_summary']} · {format_timecode(duration)} · "
                f"{format_bytes(media['size'])} · {bitrate_mbps}"
            )
            draw.text((padding + 8, 56), tech_line, fill=palette["muted"], font=mono_font)

            sub_text = opts.subtitle or f"{source.name}   |   AutoCut Studio"
            draw.text((padding + 8, 82), sub_text, fill=palette["muted"], font=sub_font)

        pill_font = _load_font(max(13, int(tile_h * 0.06)), mono=True)

        for idx in range(count):
            ts, tile_path = extracted[idx]
            row, col = divmod(idx, opts.cols)
            x = padding + col * (tile_w + gap)
            y = header_h + padding + row * (tile_h + gap)

            draw.rectangle(
                [(x - 1, y - 1), (x + tile_w + 1, y + tile_h + 1)],
                outline=palette["border"],
                width=1,
            )
            if tile_path.is_file():
                with Image.open(tile_path) as tile_img:
                    canvas.paste(tile_img.convert("RGB"), (x, y))

            if opts.show_timestamps:
                label = format_timecode(ts)
                bbox = draw.textbbox((0, 0), label, font=pill_font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                px, py = 8, 4
                rx1 = x + tile_w - tw - px * 2 - 8
                ry1 = y + tile_h - th - py * 2 - 8
                rx2 = x + tile_w - 8
                ry2 = y + tile_h - 8
                draw.rounded_rectangle([(rx1, ry1), (rx2, ry2)], radius=6, fill=palette["pill_bg"])
                draw.text((rx1 + px, ry1 + py - 1), label, fill=palette["pill_text"], font=pill_font)

        destination.parent.mkdir(parents=True, exist_ok=True)
        suffix = destination.suffix.lower()
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=".autocut-collage-", suffix=suffix or ".jpg", delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            if suffix in {".jpg", ".jpeg"}:
                canvas.save(temp_path, format="JPEG", quality=opts.jpeg_quality, subsampling=0)
            elif suffix == ".webp":
                canvas.save(temp_path, format="WEBP", quality=opts.jpeg_quality)
            else:
                canvas.save(temp_path, format="PNG", optimize=True)
            os.replace(temp_path, destination)
        finally:
            temp_path.unlink(missing_ok=True)

    return {
        "schema": "autocut.collage.v1",
        "source": str(source),
        "output": str(destination),
        "grid": f"{opts.cols}x{opts.rows}",
        "tiles": count,
        "width": canvas_w,
        "height": canvas_h,
        "theme": opts.theme,
        "timestamps": [round(ts, 3) for ts in timestamps],
    }
