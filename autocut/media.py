from __future__ import annotations

import array
import bisect
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from time import monotonic
from typing import Callable
from unicodedata import normalize

AUDIO_CODECS = ("copy", "aac", "flac")


def hardware_accel_input_args(video: dict | None = None) -> list[str]:
    """Return platform-native hardware decode flags for FFmpeg (VideoToolbox / D3D11VA / CUDA / VA-API)."""
    codec = str((video or {}).get("codec_name") or "").lower()
    field_order = str((video or {}).get("field_order") or "").lower()
    if codec and codec not in {"h264", "hevc", "mpeg2video", "vp9", "av1", "prores", "mpeg4"}:
        return []
    if sys.platform == "darwin":
        if field_order in {"tt", "bb", "tb", "bt"}:
            return []
        if codec in {"", "h264", "hevc", "mpeg2video", "prores", "vp9", "av1"}:
            return ["-hwaccel", "videotoolbox"]
        return []
    if os.name == "nt":
        return ["-hwaccel", "d3d11va"]
    return ["-hwaccel", "auto"]


def active_hardware_decoder_label(video: dict | None = None) -> str:
    encoders = list_verified_hardware_encoders()
    if sys.platform == "darwin":
        args = hardware_accel_input_args(video)
        return "VideoToolbox (Metal)" if len(args) >= 2 else "CPU"
    if any(e.endswith("_nvenc") for e in encoders):
        return "NVIDIA NVENC / D3D11VA" if os.name == "nt" else "NVIDIA NVENC / CUDA"
    if any(e.endswith("_qsv") for e in encoders):
        return "Intel QSV / D3D11VA" if os.name == "nt" else "Intel QSV / VA-API"
    if any(e.endswith("_amf") for e in encoders):
        return "AMD AMF / D3D11VA"
    if os.name == "nt":
        return "D3D11VA (GPU)"
    args = hardware_accel_input_args(video)
    return "VA-API / Auto" if len(args) >= 2 else "CPU"


def publish_file(source: Path, destination: Path) -> None:
    """Publish a validated temporary artifact to destination without clobbering existing files.

    Uses a hard link on filesystems that support it (APFS/NTFS/ext4) and falls back
    cleanly to an atomic exclusive copy on filesystems without hard-link support (e.g. exFAT).
    """
    if destination.exists():
        raise MediaError(f"Output already exists: {destination}")
    try:
        os.link(source, destination)
        return
    except OSError as exc:
        if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.EOPNOTSUPP}:
            raise
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as dst, source.open("rb") as src:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


class MediaError(RuntimeError):
    pass


_PROGRESS_DURATION_RE = re.compile(r"out_time_us=(-?\d+)")
_PROGRESS_SPEED_RE = re.compile(r"speed=\s*([^\s]+)")
_PROGRESS_FRAME_RE = re.compile(r"frame=\s*(\d+)")


def ffmpeg(
    *args: str,
    strict: bool = True,
    progress: Callable[[dict], None] | None = None,
    total_seconds: float | None = None,
) -> None:
    base_cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        *(["-xerror"] if strict else []), "-nostdin",
    ]
    if progress is None:
        proc = subprocess.run(
            [*base_cmd, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        if proc.returncode != 0:
            lines = [line.strip() for line in proc.stderr.splitlines() if line.strip()]
            detail = " | ".join(lines[-3:]) if lines else f"exit code {proc.returncode}"
            raise MediaError(f"FFmpeg failed (code {proc.returncode}): {detail}")
        return

    cmd = [*base_cmd, "-progress", "pipe:1", "-nostats", *args]
    last_emit = 0.0
    state: dict[str, object] = {"percent": 0.0, "speed": "", "eta_seconds": None, "frame": 0}
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    ) as proc:
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("frame="):
                    try:
                        state["frame"] = int(line.split("=", 1)[1].strip())
                    except ValueError:
                        pass
                elif line.startswith("speed="):
                    spd = line.split("=", 1)[1].strip()
                    if spd and spd != "N/A":
                        state["speed"] = spd
                elif line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                    val = line.split("=", 1)[1].strip()
                    if val.lstrip("-").isdigit():
                        sec = max(0.0, int(val) / 1_000_000.0)
                        if total_seconds and total_seconds > 0:
                            pct = min(99.5, max(0.0, 100.0 * sec / total_seconds))
                            state["percent"] = round(pct, 1)
                            spd_str = str(state.get("speed") or "").rstrip("xX")
                            try:
                                spd_val = float(spd_str)
                                if spd_val > 0.05:
                                    state["eta_seconds"] = round(max(0.0, (total_seconds - sec) / spd_val), 1)
                            except ValueError:
                                pass
                        now = monotonic()
                        if now - last_emit >= 0.25:
                            last_emit = now
                            progress(dict(state))
                elif line == "progress=end":
                    state["percent"] = 100.0
                    state["eta_seconds"] = 0.0
                    progress(dict(state))
        except BaseException:
            proc.terminate()
            raise
        stderr = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
            detail = " | ".join(lines[-3:]) if lines else f"exit code {rc}"
            raise MediaError(f"FFmpeg failed (code {rc}): {detail}")


@lru_cache(maxsize=1)
def probe_hardware_encoders() -> frozenset[str]:
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    found: set[str] = set()
    candidates = {
        "h264_videotoolbox", "hevc_videotoolbox",
        "h264_nvenc", "hevc_nvenc",
        "h264_qsv", "hevc_qsv",
        "h264_amf", "hevc_amf",
    }
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] in candidates:
            found.add(parts[1])
    return frozenset(found)


@lru_cache(maxsize=16)
def _can_use_encoder(encoder: str) -> bool:
    """Verify hardware encoder actually initializes on this host (not merely compiled into ffmpeg)."""
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.04",
                "-frames:v", "1", "-pix_fmt", "yuv420p", "-c:v", encoder, "-f", "null", "-",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def list_verified_hardware_encoders() -> list[str]:
    """Return all hardware encoders that actually initialize on this machine."""
    avail = probe_hardware_encoders()
    if sys.platform == "darwin":
        candidates = ("hevc_videotoolbox", "h264_videotoolbox")
    elif os.name == "nt":
        candidates = ("hevc_nvenc", "h264_nvenc", "hevc_qsv", "h264_qsv", "hevc_amf", "h264_amf")
    else:
        candidates = ("hevc_nvenc", "h264_nvenc", "hevc_qsv", "h264_qsv", "hevc_vaapi", "h264_vaapi")
    return [name for name in candidates if name in avail and _can_use_encoder(name)]


def select_best_hardware_encoder(family: str) -> str | None:
    """Return best platform hardware encoder verified working on this host for 'h264' or 'hevc', or None."""
    avail = probe_hardware_encoders()
    order = (
        ("hevc_videotoolbox", "hevc_nvenc", "hevc_qsv", "hevc_amf")
        if family == "hevc"
        else ("h264_videotoolbox", "h264_nvenc", "h264_qsv", "h264_amf")
    )
    if sys.platform != "darwin":
        order = tuple(c for c in order if not c.endswith("_videotoolbox"))
    for name in order:
        if name in avail and _can_use_encoder(name):
            return name
    return None


def build_hardware_encoder_args(
    encoder: str,
    video: dict,
    *,
    no_bframes: bool = False,
) -> tuple[list[str], list[str]]:
    """Build (input_options, encode_args) for NVIDIA NVENC, Intel QSV, AMD AMF, or VideoToolbox."""
    hdr_flags, target_bitrate = resolve_hdr_and_bitrate(video)
    pix_fmt = str(video.get("pix_fmt") or "yuv420p").lower()
    is_10bit = pix_fmt in {"yuv420p10le", "p010le", "yuv420p10be"}
    field_order = str(video.get("field_order") or "unknown").lower()
    interlaced = field_order in {"tt", "bb", "tb", "bt"}
    in_opts: list[str] = []
    encode: list[str]

    if encoder == "hevc_videotoolbox":
        if not interlaced and pix_fmt in {"yuv420p", "yuv420p10le"}:
            in_opts = ["-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"]
        profile = "main10" if is_10bit else "main"
        encode = ["-c:v", "hevc_videotoolbox", "-profile:v", profile, "-b:v", target_bitrate, "-prio_speed", "1", *hdr_flags]
    elif encoder == "h264_videotoolbox":
        encode = ["-c:v", "h264_videotoolbox", "-profile:v", "high", "-pix_fmt", "yuv420p", "-b:v", target_bitrate, "-prio_speed", "1", *hdr_flags]
    elif encoder == "hevc_nvenc":
        if is_10bit:
            enc_fmt = ["-profile:v", "main10", "-pix_fmt", "p010le"]
        else:
            enc_fmt = ["-profile:v", "main", "-pix_fmt", "yuv420p"]
        encode = [
            "-c:v", "hevc_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", "18",
            "-b:v", target_bitrate, *enc_fmt, *hdr_flags,
        ]
    elif encoder == "h264_nvenc":
        encode = [
            "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", "18",
            "-profile:v", "high", "-pix_fmt", "yuv420p", "-b:v", target_bitrate, *hdr_flags,
        ]
    elif encoder == "hevc_qsv":
        enc_fmt = ["-profile:v", "main10", "-pix_fmt", "p010le"] if is_10bit else ["-profile:v", "main", "-pix_fmt", "nv12"]
        encode = ["-c:v", "hevc_qsv", "-preset", "medium", "-global_quality", "20", "-b:v", target_bitrate, *enc_fmt, *hdr_flags]
    elif encoder == "h264_qsv":
        encode = ["-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "20", "-profile:v", "high", "-pix_fmt", "nv12", "-b:v", target_bitrate, *hdr_flags]
    elif encoder == "hevc_amf":
        enc_fmt = ["-profile:v", "main10", "-pix_fmt", "p010le"] if is_10bit else ["-profile:v", "main", "-pix_fmt", "nv12"]
        encode = ["-c:v", "hevc_amf", "-quality", "balanced", "-rc", "vbr_peak", "-b:v", target_bitrate, *enc_fmt, *hdr_flags]
    elif encoder == "h264_amf":
        encode = ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "vbr_peak", "-profile:v", "high", "-pix_fmt", "nv12", "-b:v", target_bitrate, *hdr_flags]
    else:
        encode = ["-c:v", encoder, "-b:v", target_bitrate, *hdr_flags]

    if no_bframes and "-bf" not in encode:
        encode.extend(("-bf", "0"))
    return in_opts, encode


def resolve_hdr_and_bitrate(video: dict) -> tuple[list[str], str]:
    """Build color-metadata preservation flags and adaptive target video bitrate."""
    flags: list[str] = []
    for key, opt in (
        ("color_primaries", "-color_primaries"),
        ("color_trc", "-color_trc"),
        ("color_space", "-colorspace"),
        ("color_range", "-color_range"),
    ):
        val = str(video.get(key) or "").strip()
        if val and val.lower() not in {"unknown", "unspecified", "reserved"}:
            flags.extend((opt, val))

    raw_br = video.get("bit_rate")
    target_bps = 0
    if raw_br is not None and str(raw_br).isdigit():
        target_bps = int(raw_br)
    if target_bps <= 0:
        height = int(video.get("height") or 1080)
        target_bps = 24_000_000 if height >= 2000 else (12_000_000 if height >= 1000 else 8_000_000)
    else:
        target_bps = min(45_000_000, max(6_000_000, round(target_bps * 1.1)))
    return flags, f"{max(6, round(target_bps / 1_000_000))}M"


def ffprobe(*args: str) -> dict:
    output = subprocess.check_output(["ffprobe", "-v", "error", *args, "-of", "json"])
    return json.loads(output)


def source_identity(source: Path) -> dict:
    stat = source.stat()
    return {
        "path": normalize("NFC", str(source.resolve())),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def fingerprint(source: Path) -> str:
    """Hash three spaced blocks to guard against applying an index to another recording."""
    size = source.stat().st_size
    digest = hashlib.sha256()
    block = 1024 * 1024
    digest.update(size.to_bytes(8, "big"))
    with source.open("rb") as file:
        for offset in (0, max(0, (size - block) // 2), max(0, size - block)):
            file.seek(offset)
            digest.update(file.read(block))
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, encoding="utf-8", mode="w", delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@dataclass
class FrameIndex:
    media: dict
    video: dict
    audio: list[dict]
    pts: list[int]
    keyframes: list[int]
    end_pts: int

    @property
    def time_base(self) -> Fraction:
        return Fraction(self.video["time_base"])

    @property
    def duration(self) -> float:
        return self.seconds(len(self.pts))

    def timestamp(self, frame: int) -> int:
        if not 0 <= frame <= len(self.pts):
            raise MediaError(f"Frame {frame} is outside 0..{len(self.pts)}.")
        return self.pts[frame] if frame < len(self.pts) else self.end_pts

    def seconds(self, frame: int) -> float:
        return float((self.timestamp(frame) - self.pts[0]) * self.time_base)

    def frame_at(self, seconds: float) -> int:
        tick = round(seconds / self.time_base) + self.pts[0]
        right = bisect.bisect_left(self.pts, tick)
        if right == 0:
            return right
        return min((right - 1, right), key=lambda frame: abs(self.timestamp(frame) - tick))

    def span(self, start: int, end: int) -> dict:
        if end <= start:
            raise MediaError("End frame must be greater than start frame.")
        return {
            "start_frame": start,
            "end_frame": end,
            "start_pts": self.timestamp(start),
            "end_pts": self.timestamp(end),
            "start_seconds": round(self.seconds(start), 6),
            "end_seconds": round(self.seconds(end), 6),
        }


def _finalize_packet_index(
    packets: list[tuple[int, str, int]], video: dict, *, relaxed: bool,
) -> tuple[list[int], list[int], int]:
    if not packets:
        raise MediaError("The selected video stream has no timestamped packets.")
    packets.sort(key=lambda packet: packet[0])
    if relaxed:
        deduped = []
        last_pts = None
        for pkt in packets:
            if pkt[0] != last_pts:
                deduped.append(pkt)
                last_pts = pkt[0]
        packets = deduped
    points = [packet[0] for packet in packets]
    if any(stop <= start for start, stop in zip(points, points[1:])):
        raise MediaError("Video packets contain repeated or non-monotonic presentation timestamps.")
    keyframes = [frame for frame, packet in enumerate(packets) if "K" in packet[1]]
    last_duration = packets[-1][2]
    if not relaxed and any("D" in flags or "C" in flags for _, flags, _ in packets):
        raise MediaError("Video packet flags require decoder verification.")
    if not last_duration and len(points) > 1:
        last_duration = points[-1] - points[-2]
    if not last_duration:
        rate = Fraction(video.get("avg_frame_rate", "0/1"))
        if not rate:
            raise MediaError("The duration of the final frame is unavailable.")
        last_duration = max(1, round(1 / rate / Fraction(video["time_base"])))
    if not relaxed:
        reported_frames = video.get("nb_frames")
        if reported_frames and reported_frames.isdecimal() and int(reported_frames) != len(points):
            raise MediaError("Container packet count does not match its reported frame count.")
        duration = video.get("duration_ts")
        rate = Fraction(video.get("avg_frame_rate", "0/1"))
        if duration is not None and str(duration).isdecimal() and rate:
            expected_frames = round(int(duration) * float(Fraction(video["time_base"]) * rate))
            if expected_frames and abs(expected_frames - len(points)) > max(2, len(points) * 0.001):
                raise MediaError("Container packet count differs from its duration and frame rate.")
    return points, keyframes, points[-1] + last_duration


def decode_packet_index_pyav(
    source: Path, video: dict, *, relaxed: bool = False, progress=None,
) -> tuple[list[int], list[int], int]:
    """Index video packets via PyAV C bindings (5-10x faster than ffprobe JSON/compact pipe)."""
    try:
        import av
    except ImportError as exc:
        raise MediaError("PyAV is unavailable for fast packet indexing.") from exc

    from .progress import emit

    fps = _parse_fps(video)
    est_dur = 0.0
    try:
        v = float(video.get("duration") or 0)
        if v > 0:
            est_dur = v
    except (TypeError, ValueError):
        pass
    est_frames = max(1, int(round(est_dur * fps))) if est_dur > 0 else 0
    last_emit = monotonic()
    target_tb = Fraction(video["time_base"])

    packets: list[tuple[int, str, int]] = []
    try:
        with av.open(str(source)) as container:
            v_index = int(video["index"])
            stream = next((s for s in container.streams if s.index == v_index), None)
            if stream is None:
                raise MediaError(f"Video stream {v_index} not found in container.")
            stream_tb = Fraction(stream.time_base) if stream.time_base is not None else target_tb
            scale_num = stream_tb / target_tb
            for packet in container.demux(stream):
                if packet.dts is None and packet.pts is None and packet.size == 0:
                    continue
                if packet.pts is None:
                    if relaxed:
                        continue
                    raise MediaError(
                        f"Video stream {video['index']} packet {len(packets)} has no presentation timestamp."
                    )
                pts = int(round(packet.pts * scale_num)) if scale_num != 1 else int(packet.pts)
                dur_raw = int(packet.duration or 0)
                dur = int(round(dur_raw * scale_num)) if (dur_raw and scale_num != 1) else dur_raw
                flags = ("K" if packet.is_keyframe else "") + ("C" if getattr(packet, "is_corrupt", False) else "") + ("D" if getattr(packet, "is_discard", False) else "")
                packets.append((pts, flags, dur))
                if progress is not None and len(packets) % 3000 == 0:
                    now = monotonic()
                    if now - last_emit >= 0.4:
                        last_emit = now
                        pct = min(14.0, 2.0 + 12.0 * (len(packets) / est_frames)) if est_frames > 0 else 6.0
                        emit(progress, "index", "running", percent=round(pct, 1),
                             processed_frames=len(packets), total_frames=est_frames)
    except MediaError:
        raise
    except Exception as exc:
        raise MediaError(f"PyAV packet indexing failed: {exc}") from exc

    return _finalize_packet_index(packets, video, relaxed=relaxed)


def decode_packet_index(
    source: Path, video: dict, *, relaxed: bool = False, progress=None,
) -> tuple[list[int], list[int], int]:
    """Index one-frame-per-packet video without decoding compressed picture data."""
    from .progress import emit

    args = [
        "ffprobe", "-v", "error", "-select_streams", str(video["index"]),
        "-show_packets", "-show_entries", "packet=pts,duration,flags",
        "-of", "compact=p=0:nk=0", str(source),
    ]
    fps = _parse_fps(video)
    est_dur = 0.0
    for key in ("duration",):
        try:
            v = float(video.get(key) or 0)
            if v > 0:
                est_dur = v
                break
        except (TypeError, ValueError):
            pass
    est_frames = max(1, int(round(est_dur * fps))) if est_dur > 0 else 0
    last_emit = monotonic()

    packets = []
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True) as process:
        try:
            for line in process.stdout:
                fields = dict(item.split("=", 1) for item in line.strip().split("|") if "=" in item)
                if not fields:
                    continue
                if "pts" not in fields:
                    if relaxed:
                        continue
                    raise MediaError(
                        f"Video stream {video['index']} packet {len(packets)} has no presentation timestamp."
                    )
                try:
                    pts = int(fields["pts"])
                except (KeyError, ValueError) as exc:
                    if relaxed:
                        continue
                    raise MediaError(
                        f"Video stream {video['index']} packet {len(packets)} has no presentation timestamp."
                    ) from exc
                duration = fields.get("duration", "")
                packet_duration = int(duration) if duration.isdecimal() else 0
                packets.append((pts, fields.get("flags", ""), packet_duration))
                if progress is not None and len(packets) % 1500 == 0:
                    now = monotonic()
                    if now - last_emit >= 0.4:
                        last_emit = now
                        pct = min(14.0, 2.0 + 12.0 * (len(packets) / est_frames)) if est_frames > 0 else 6.0
                        emit(progress, "index", "running", percent=round(pct, 1),
                             processed_frames=len(packets), total_frames=est_frames)
        except BaseException:
            process.terminate()
            raise
        if process.wait():
            raise MediaError("FFprobe failed while reading the packet index.")
    return _finalize_packet_index(packets, video, relaxed=relaxed)


def decode_index(source: Path, video: dict, *, progress=None) -> tuple[list[int], list[int], int]:
    from time import monotonic

    from .progress import emit

    args = [
        "ffprobe", "-v", "error", "-threads", "2", "-select_streams", str(video["index"]),
        "-show_frames", "-show_entries", "frame=best_effort_timestamp,duration,key_frame",
        "-of", "compact=p=0:nk=0", str(source),
    ]
    fps = _parse_fps(video)
    est_dur = 0.0
    try:
        est_dur = float(video.get("duration") or 0)
    except (TypeError, ValueError):
        est_dur = 0.0
    est_frames = max(1, int(round(est_dur * fps))) if est_dur > 0 else 0
    last_emit = monotonic()

    points, keyframes = [], []
    last_duration = 0
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True) as process:
        try:
            for line in process.stdout:
                fields = dict(item.split("=", 1) for item in line.strip().split("|") if "=" in item)
                if "key_frame" not in fields:
                    continue
                try:
                    pts = int(fields["best_effort_timestamp"])
                except (KeyError, ValueError) as exc:
                    raise MediaError("A decoded frame has no presentation timestamp.") from exc
                if points and pts <= points[-1]:
                    raise MediaError("Decoded frame timestamps are repeated or non-monotonic.")
                if fields["key_frame"] == "1":
                    keyframes.append(len(points))
                points.append(pts)
                duration = fields.get("duration", "")
                last_duration = int(duration) if duration.isdecimal() else 0
                if progress is not None and len(points) % 300 == 0:
                    now = monotonic()
                    if now - last_emit >= 0.5:
                        last_emit = now
                        pct = min(14.5, 2.0 + 12.5 * (len(points) / est_frames)) if est_frames > 0 else 8.0
                        emit(progress, "index", "running", percent=round(pct, 1),
                             processed_frames=len(points), total_frames=est_frames)
        except BaseException:
            process.terminate()
            raise
        if process.wait():
            raise MediaError("FFprobe failed while decoding the frame index.")
    if not points:
        raise MediaError("The selected video stream has no decodable frames.")
    if not last_duration and len(points) > 1:
        last_duration = points[-1] - points[-2]
    if not last_duration:
        rate = Fraction(video.get("avg_frame_rate", "0/1"))
        if not rate:
            raise MediaError("The duration of the final frame is unavailable.")
        last_duration = max(1, round(1 / rate / Fraction(video["time_base"])))
    return points, keyframes, points[-1] + last_duration


def _parse_fps(video: dict) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = str(video.get(key, "") or "")
        if "/" in raw:
            try:
                rate = Fraction(raw)
                if 1 <= float(rate) <= 240:
                    return float(rate)
            except (ValueError, ZeroDivisionError):
                pass
    return 30.0


def quick_probe(source: Path, video_stream: int | None = None) -> dict:
    """Header-only media probe (~50 ms). Zero frame decoding or full-file packet scanning."""
    info = ffprobe("-show_streams", "-show_format", str(source))
    video = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"
         and not s.get("disposition", {}).get("attached_pic")
         and (video_stream is None or s.get("index") == video_stream)),
        None,
    )
    if video is None:
        raise MediaError("No matching video stream.")
    audio = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    fmt = info.get("format", {})
    video["source_origin"] = fmt.get("start_time", video.get("start_time", "0"))

    fps = _parse_fps(video)
    duration = 0.0
    for cand in (video.get("duration"), fmt.get("duration")):
        try:
            val = float(cand)
            if val > 0:
                duration = val
                break
        except (TypeError, ValueError):
            pass

    nb_frames_raw = str(video.get("nb_frames") or "")
    if nb_frames_raw.isdecimal() and int(nb_frames_raw) > 0:
        frame_count = int(nb_frames_raw)
        if duration <= 0:
            duration = frame_count / fps
    else:
        frame_count = max(1, round(duration * fps)) if duration > 0 else 1

    tb_str = str(video.get("time_base") or "1/90000")
    try:
        tb = Fraction(tb_str)
        if tb <= 0:
            tb = Fraction(1, 90000)
    except (ValueError, ZeroDivisionError):
        tb = Fraction(1, 90000)
    end_pts = max(1, round(duration / float(tb))) if duration > 0 else frame_count

    return {
        "media": source_identity(source),
        "video": video,
        "audio": audio,
        "fps": fps,
        "duration": round(duration, 6),
        "frame_count": frame_count,
        "first_pts": 0,
        "end_pts": end_pts,
        "time_base": str(tb),
    }


def extract_waveform_fast(source: Path, probe: dict, *, bins: int = 1200) -> dict:
    """Fast audio-only (-vn) waveform peak extraction without video decoding or numpy."""
    bins = max(32, min(8192, int(bins)))
    if not probe.get("audio"):
        return {
            "schema": "autocut.waveform.v1",
            "source_fingerprint": fingerprint(source),
            "duration": probe["duration"],
            "bins": 0,
            "peaks": [],
        }
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-vn", "-sn", "-dn", "-i", str(source),
        "-map", f"0:{probe['audio'][0]['index']}",
        "-ac", "1", "-ar", "4000", "-f", "s16le", "-",
    ]
    raw = subprocess.check_output(cmd)
    samples = array.array("h")
    samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
    total = len(samples)
    if total == 0:
        peaks: list[float] = []
    else:
        step = max(1, total // bins)
        peaks_raw: list[int] = []
        for i in range(0, total, step):
            chunk = samples[i : i + step]
            if chunk:
                peaks_raw.append(max(abs(min(chunk)), abs(max(chunk))))
        max_val = max(peaks_raw) or 1
        peaks = [round(v / max_val, 4) for v in peaks_raw[:bins]]
    return {
        "schema": "autocut.waveform.v1",
        "source_fingerprint": fingerprint(source),
        "duration": probe["duration"],
        "bins": len(peaks),
        "peaks": peaks,
    }


def extract_filmstrip_fast(
    source: Path, probe: dict, workspace: Path, *, count: int = 24, width: int = 240,
) -> dict:
    """Extract evenly spaced JPEG thumbnails via fast input-seeking without full frame indexing."""
    count = max(1, min(120, int(count)))
    width = max(64, min(640, int(width)))
    frame_count = max(1, int(probe["frame_count"]))
    duration = max(0.0, float(probe["duration"]))
    fps = float(probe["fps"]) or 30.0

    if count == 1 or frame_count <= 1:
        frames = [0]
    else:
        step = (frame_count - 1) / (count - 1)
        frames = sorted({min(frame_count - 1, max(0, int(round(i * step)))) for i in range(count)})

    strip_dir = workspace / f"filmstrip-{width}"
    strip_dir.mkdir(parents=True, exist_ok=True)
    interlaced = probe["video"].get("field_order") in {"tt", "bb", "tb", "bt"}
    vidx = probe["video"]["index"]

    hw_args = hardware_accel_input_args(probe["video"])

    def build_one(frame: int) -> dict:
        out_path = strip_dir / f"f-{frame:08d}.jpg"
        max_seek = max(0.0, duration - 0.25) if duration > 0.3 else 0.0
        sec = min(max_seek, frame / fps) if duration > 0 else 0.0
        if not out_path.is_file():
            filters = []
            if interlaced:
                filters.append("yadif=mode=send_frame")
            filters.append(f"scale=w='min({width},iw)':h=-2")
            try:
                ffmpeg(
                    *hw_args, "-ss", f"{sec:.3f}", "-i", str(source),
                    "-map", f"0:{vidx}", "-frames:v", "1", "-an", "-sn",
                    "-vf", ",".join(filters), "-q:v", "4", "-y", str(out_path),
                )
            except (MediaError, subprocess.CalledProcessError):
                ffmpeg(
                    "-ss", f"{max(0.0, sec - 1.0):.3f}", "-i", str(source),
                    "-map", f"0:{vidx}", "-frames:v", "1", "-an", "-sn",
                    "-vf", ",".join(filters), "-q:v", "4", "-y", str(out_path),
                )
        return {
            "frame": frame,
            "seconds": round(sec, 3),
            "path": str(out_path.resolve()),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        tiles = list(pool.map(build_one, frames))

    return {
        "schema": "autocut.filmstrip.v1",
        "source_fingerprint": fingerprint(source),
        "frame_count": frame_count,
        "duration": duration,
        "tiles": tiles,
    }


def read_frame_png_fast(
    source: Path, probe: dict, frame: int, *, width: int = 960, deinterlace: bool = True,
) -> tuple[bytes, float]:
    """Extract a single preview frame PNG via fast input-seeking without full-video indexing."""
    fps = float(probe["fps"]) or 30.0
    duration = max(0.0, float(probe["duration"]))
    sec = min(max(0.0, duration - 0.02), max(0, frame) / fps) if duration > 0 else 0.0
    filters = []
    if deinterlace and probe["video"].get("field_order") in {"tt", "bb", "tb", "bt"}:
        filters.append("yadif=mode=send_frame")
    if width:
        filters.append(f"scale=w='min({width},iw)':h=-2")
    args = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{sec:.6f}", "-i", str(source),
        "-map", f"0:{probe['video']['index']}", "-frames:v", "1", "-an", "-sn",
    ]
    if filters:
        args.extend(("-vf", ",".join(filters)))
    args.extend(("-f", "image2pipe", "-vcodec", "png", "-"))
    return subprocess.check_output(args), sec


def load_index(
    source: Path, cache: Path, video_stream: int | None = None, *, progress=None,
) -> FrameIndex:
    identity = source_identity(source)
    if cache.exists():
        stored = json.loads(cache.read_text(encoding="utf-8-sig"))
        if (stored.get("version") in (1, 3) and stored["index"]["media"] == identity
                and stored.get("video_stream") == video_stream):
            return FrameIndex(**stored["index"])
    info = ffprobe("-show_streams", "-show_format", str(source))
    video = next(
        (s for s in info["streams"] if s.get("codec_type") == "video"
         and not s.get("disposition", {}).get("attached_pic")
         and (video_stream is None or s["index"] == video_stream)),
        None,
    )
    if video is None:
        raise MediaError("No matching video stream.")
    audio = [s for s in info["streams"] if s.get("codec_type") == "audio"]
    video["source_origin"] = info.get("format", {}).get("start_time", video.get("start_time", "0"))
    if not video.get("duration") and info.get("format", {}).get("duration"):
        video["duration"] = info["format"]["duration"]
    indexed = None
    formats = set(info.get("format", {}).get("format_name", "").split(","))
    codec_name = video.get("codec_name")
    if (formats & {"matroska", "mp4", "mov"}) and codec_name in {"hevc", "h264", "av1", "mpeg2video"}:
        for indexer in (decode_packet_index_pyav, decode_packet_index):
            try:
                indexed = indexer(source, video, relaxed=False, progress=progress)
                break
            except MediaError:
                pass
    elif (formats & {"mpegts"}) and codec_name in {"hevc", "h264", "av1", "mpeg2video"}:
        # Fast packet-header scan for broadcast transport streams (avoids multi-minute CPU full-decode).
        for indexer in (decode_packet_index_pyav, decode_packet_index):
            try:
                indexed = indexer(source, video, relaxed=True, progress=progress)
                break
            except MediaError:
                pass
    pts, keyframes, end_pts = indexed if indexed is not None else decode_index(source, video, progress=progress)
    if source_identity(source) != identity:
        raise MediaError("Source changed during frame indexing.")
    result = FrameIndex(identity, video, audio, pts, keyframes, end_pts)
    write_json(cache, {
        "version": 3, "video_stream": video_stream, "index": vars(result),
        "method": "packet" if indexed is not None else "decoded",
    })
    return result


def ensure_toolchain_on_path() -> None:
    """Enrich PATH for GUI-launched bundles (e.g. macOS Finder omits /opt/homebrew/bin)
    and common Windows FFmpeg install locations (WinGet, Scoop, Chocolatey, C:\\ffmpeg\\bin)."""
    sep = os.pathsep
    current_raw = os.environ.get("PATH", "")
    existing = [p for p in current_raw.split(sep) if p]
    seen = {os.path.normcase(p) for p in existing}

    repo_root = Path(__file__).resolve().parents[1]
    candidates: list[Path] = [repo_root / "bin", repo_root]

    if sys.platform == "darwin":
        candidates.extend([
            Path("/opt/homebrew/bin"),
            Path("/opt/homebrew/sbin"),
            Path("/usr/local/bin"),
            Path("/opt/miniconda3/bin"),
            Path("/opt/local/bin"),
            Path.home() / ".local" / "bin",
        ])
    elif os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        user_prof = Path(os.environ.get("USERPROFILE", ""))
        candidates.extend([
            Path(r"C:\ffmpeg\bin"),
            Path(r"C:\Program Files\ffmpeg\bin"),
            Path(r"C:\ProgramData\chocolatey\bin"),
            local_app / "Microsoft" / "WinGet" / "Links",
            user_prof / "scoop" / "shims",
        ])
        winget_pkgs = local_app / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.is_dir():
            for pkg in winget_pkgs.glob("*FFmpeg*"):
                for bin_dir in pkg.glob("**/bin"):
                    if (bin_dir / "ffmpeg.exe").is_file():
                        candidates.append(bin_dir)
    else:
        candidates.extend([
            Path("/usr/local/bin"),
            Path("/usr/bin"),
            Path.home() / ".local" / "bin",
        ])

    added: list[str] = []
    for cand in candidates:
        cand_str = str(cand)
        if cand_str and cand.is_dir() and os.path.normcase(cand_str) not in seen:
            added.append(cand_str)
            seen.add(os.path.normcase(cand_str))

    if added:
        os.environ["PATH"] = sep.join(added + existing)


ensure_toolchain_on_path()


def prepare_toolchain() -> None:
    ensure_toolchain_on_path()
    for name in ("ffmpeg", "ffprobe"):
        if shutil.which(name) is None:
            raise MediaError(f"{name} is required on PATH.")


def bounded_input(source: Path, index: FrameIndex, start: int, end: int, *, preroll: float = 12.0) -> list[str]:
    absolute_start = float(index.timestamp(start) * index.time_base)
    absolute_end = float(index.timestamp(end) * index.time_base)
    source_origin = float(index.video.get("source_origin") or 0.0)
    # Snap seek to preceding keyframe when available so decoder preroll doesn't read excessive earlier GOPs.
    seek = max(0.0, absolute_start - source_origin - preroll)
    if index.keyframes:
        pos = bisect.bisect_right(index.keyframes, start) - 1
        kf_frame = index.keyframes[max(0, pos)]
        kf_abs = float(index.timestamp(kf_frame) * index.time_base)
        if 0.0 <= absolute_start - kf_abs <= max(preroll + 10.0, 16.0):
            seek = max(0.0, kf_abs - source_origin - 0.05)
    input_time = max(0.2, absolute_end - source_origin - seek + 2.0)
    return [
        "-copyts", "-threads", "4", "-ss", f"{seek:.9f}", "-t", f"{input_time:.9f}",
        "-i", str(source),
    ]


def read_frame_png(
    source: Path, index: FrameIndex, frame: int, *, width: int = 960, deinterlace: bool = True,
) -> bytes:
    if type(frame) is not int or not 0 <= frame < len(index.pts):
        raise MediaError("Preview frame is outside the source.")
    if type(width) is not int or not 32 <= width <= 4096:
        raise MediaError("Preview width must be between 32 and 4096 pixels.")
    if source_identity(source) != index.media:
        raise MediaError("Source changed since indexing.")
    filters = []
    if deinterlace and index.video.get("field_order") in {"tt", "bb", "tb", "bt"}:
        filters.append("yadif=mode=send_frame")
    filters.extend((
        f"settb={index.time_base},trim=start_pts={index.pts[frame]}:end_pts={index.timestamp(frame + 1)}",
        f"scale=w='min({width},iw)':h=-2",
    ))
    output = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin",
        *bounded_input(source, index, frame, frame + 1),
        "-map", f"0:{index.video['index']}", "-an", "-vf", ",".join(filters),
        "-fps_mode", "passthrough", "-threads:v", "1", "-c:v", "png", "-f", "image2pipe", "-",
    ])
    if not output or source_identity(source) != index.media:
        raise MediaError("Could not read the requested source frame.")
    return output


def select_audio_tracks(index: FrameIndex, streams: list[int] | None) -> list[dict]:
    available = {track["index"]: track for track in index.audio}
    if streams is None:
        return [available[number] for number in sorted(available)]
    if (any(type(number) is not int or number not in available for number in streams)
            or len(set(streams)) != len(streams)):
        raise MediaError("Invalid audio stream selection.")
    return [available[number] for number in streams]


def audio_filters(
    index: FrameIndex, start: int, end: int, streams: list[int],
) -> tuple[list[str], list[str]]:
    first = float(index.timestamp(start) * index.time_base)
    stop = float(index.timestamp(end) * index.time_base)
    filters, maps = [], []
    for number, stream in enumerate(streams):
        filters.append(
            f"[0:{stream}]atrim=start={first:.9f}:end={stop:.9f},"
            f"asetpts=PTS-{first:.9f}/TB[a{number}]"
        )
        maps.extend(("-map", f"[a{number}]"))
    return filters, maps


def audio_encoder(codec: str) -> list[str]:
    if codec not in AUDIO_CODECS:
        raise MediaError(f"Unsupported audio codec: {codec}")
    options = ["-c:a", codec]
    if codec == "aac":
        options.extend(("-q:a", "2"))
    return options


def probe_videotoolbox_export(path: Path) -> dict:
    output = ffprobe(
        "-count_frames", "-select_streams", "a", "-show_streams", "-show_format", str(path),
    )
    video = ffprobe("-select_streams", "v:0", "-show_streams", str(path))["streams"][0]
    pixel_format = "p010le" if video["pix_fmt"] == "yuv420p10le" else "nv12"
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-nostats", "-xerror", "-nostdin",
        "-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld",
        "-i", str(path), "-map", "0:v:0", "-an", "-vf",
        f"scale_vt=96:54,hwdownload,format={pixel_format},showinfo=checksum=0",
        "-fps_mode", "passthrough", "-f", "null", "-",
    ], capture_output=True, text=True, check=True)
    frames = []
    next_frame = None
    pattern = r"config in time_base: (\d+/\d+)|\bn:\s*(\d+)\s+pts:\s*(-?\d+).*?\bi:([PTB])\b"
    for time_base, number, pts, field in re.findall(pattern, result.stderr):
        if time_base:
            if Fraction(time_base) != Fraction(video["time_base"]):
                raise MediaError("Hardware validation returned an unexpected video time base.")
            next_frame = 0
            continue
        if int(number) != next_frame:
            raise MediaError("Hardware validation returned a discontinuous frame sequence.")
        next_frame += 1
        frames.append({"media_type": "video", "best_effort_timestamp": int(pts),
                       "interlaced_frame": int(field != "P"), "top_field_first": int(field == "T")})
    output["streams"].append(video)
    output["frames"] = frames
    return output


def validate_export(
    path: Path, index: FrameIndex, start: int, end: int, tracks: int, audio_codec: str,
    *, hardware: bool = False, decode: bool = False,
) -> dict:
    if not hardware and not decode:
        # Fast packet-level verification by default (full pixel decode via --verify-decode or hardware=True).
        info = ffprobe("-show_streams", "-show_format", str(path))
        video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
        if video is None:
            raise MediaError("Export produced no video stream.")
        pkt_probe = ffprobe("-select_streams", "v:0", "-show_entries", "packet=pts", str(path))
        pts_list = sorted(int(p["pts"]) for p in pkt_probe.get("packets", []) if "pts" in p)
        expected_frames = end - start
        if len(pts_list) != expected_frames:
            raise MediaError(f"Export expected {expected_frames} frames, found {len(pts_list)} video packets.")
        source_tb = index.time_base
        output_tb = Fraction(video["time_base"])
        output_unit = output_tb.numerator * source_tb.denominator
        source_unit = source_tb.numerator * output_tb.denominator
        origin = index.pts[start]
        previous = -1
        largest_delta = 0
        for position, pts in enumerate(pts_list):
            if pts <= previous:
                raise MediaError(f"Missing or non-monotonic output timestamp at frame {position}.")
            previous = pts
            delta = abs(pts * output_unit - (index.pts[start + position] - origin) * source_unit)
            if delta > output_unit:
                raise MediaError(f"Output time differs from source frame {start + position}.")
            largest_delta = max(largest_delta, delta)
        audio = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
        if len(audio) != tracks or any(audio_codec != "copy" and s.get("codec_name") != audio_codec for s in audio):
            raise MediaError("Output audio track count or codec does not match the plan.")
        expected_duration = index.seconds(end) - index.seconds(start)
        actual_duration = float(info.get("format", {}).get("duration") or 0.0)
        if abs(actual_duration - expected_duration) > (0.15 if audio_codec == "copy" else 0.045):
            raise MediaError("Output duration differs from the requested frame range.")
        return {
            "video_codec": video["codec_name"], "audio_codecs": [s["codec_name"] for s in audio],
            "decoded_frames": len(pts_list), "field_order": video.get("field_order"),
            "max_video_timestamp_error_seconds": largest_delta / (source_tb.denominator * output_tb.denominator),
        }

    if hardware:
        output = probe_videotoolbox_export(path)
    else:
        output = ffprobe(
            "-threads", "4", "-count_frames", "-show_streams", "-show_format", "-show_frames",
            "-show_entries", "stream:format:frame=media_type,best_effort_timestamp,interlaced_frame,top_field_first",
            str(path),
        )
    video = next((s for s in output["streams"] if s.get("codec_type") == "video"), {})
    frames = [frame for frame in output.get("frames", []) if frame.get("media_type") == "video"]
    actual = len(frames)
    if actual != end - start:
        raise MediaError(f"Export expected {end - start} frames, decoded {actual}.")
    source_tb = index.time_base
    output_tb = Fraction(video["time_base"])
    # Compare in integer units so a difference of one output tick is exact.
    output_unit = output_tb.numerator * source_tb.denominator
    source_unit = source_tb.numerator * output_tb.denominator
    origin = index.pts[start]
    previous = -1
    largest_delta = 0
    for position, frame in enumerate(frames):
        pts = frame.get("best_effort_timestamp")
        if type(pts) is not int or pts <= previous:
            raise MediaError(f"Missing or non-monotonic output timestamp at frame {position}.")
        previous = pts
        delta = abs(pts * output_unit - (index.pts[start + position] - origin) * source_unit)
        if delta > output_unit:
            raise MediaError(f"Output time differs from source frame {start + position}.")
        largest_delta = max(largest_delta, delta)
    field_order = index.video.get("field_order", "unknown")
    if field_order in {"tt", "bb", "tb", "bt"}:
        expected_top = int(field_order in {"tt", "bt"})
        if any(
            frame.get("interlaced_frame") != 1 or frame.get("top_field_first") != expected_top
            for frame in frames
        ):
            raise MediaError(f"Output did not preserve source field order ({field_order}).")
    audio = [s for s in output["streams"] if s.get("codec_type") == "audio"]
    if len(audio) != tracks or any(
        (audio_codec != "copy" and s["codec_name"] != audio_codec) or int(s.get("nb_read_frames", 0)) == 0
        for s in audio
    ):
        raise MediaError("Output audio track count, codec or decoded data does not match the plan.")
    expected_duration = index.seconds(end) - index.seconds(start)
    if abs(float(output["format"]["duration"]) - expected_duration) > (0.15 if audio_codec == "copy" else 0.045):
        raise MediaError("Output duration differs from the requested frame range.")
    return {
        "video_codec": video["codec_name"], "audio_codecs": [s["codec_name"] for s in audio],
        "decoded_frames": actual, "field_order": video.get("field_order"),
        "max_video_timestamp_error_seconds": largest_delta / (source_tb.denominator * output_tb.denominator),
    }


def validate_smart_export(
    path: Path, index: FrameIndex, start: int, end: int, tracks: int, audio_codec: str,
) -> dict:
    """Fast packet-level validation for smart-rendered outputs (avoids multi-minute full 4K pixel decode)."""
    info = ffprobe("-show_streams", "-show_format", str(path))
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        raise MediaError("Smart export produced no video stream.")
    pkt_probe = ffprobe(
        "-select_streams", "v:0", "-show_entries", "packet=pts", str(path),
    )
    pts_list = sorted(int(p["pts"]) for p in pkt_probe.get("packets", []) if "pts" in p)
    expected_frames = end - start
    if len(pts_list) != expected_frames:
        raise MediaError(f"Export expected {expected_frames} frames, found {len(pts_list)} video packets.")
    source_tb = index.time_base
    output_tb = Fraction(video["time_base"])
    output_unit = output_tb.numerator * source_tb.denominator
    source_unit = source_tb.numerator * output_tb.denominator
    origin = index.pts[start]
    largest_delta = 0
    for pos, pts in enumerate(pts_list):
        delta = abs(pts * output_unit - (index.pts[start + pos] - origin) * source_unit)
        if delta > output_unit:
            raise MediaError(f"Output time differs from source frame {start + pos}.")
        largest_delta = max(largest_delta, delta)
    audio = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if len(audio) != tracks or any(audio_codec != "copy" and s.get("codec_name") != audio_codec for s in audio):
        raise MediaError("Output audio track count or codec does not match the plan.")
    expected_duration = index.seconds(end) - index.seconds(start)
    actual_duration = float(info.get("format", {}).get("duration") or 0.0)
    if abs(actual_duration - expected_duration) > (0.20 if audio_codec == "copy" else 0.08):
        raise MediaError("Output duration differs from the requested frame range.")
    return {
        "video_codec": video["codec_name"],
        "audio_codecs": [s["codec_name"] for s in audio],
        "decoded_frames": len(pts_list),
        "field_order": video.get("field_order"),
        "max_video_timestamp_error_seconds": largest_delta / (source_tb.denominator * output_tb.denominator),
    }


def export_exact(
    source: Path, index: FrameIndex, start: int, end: int, destination: Path,
    *, codec: str = "ffv1", audio_streams: list[int] | None = None, audio_codec: str = "flac",
    metadata: dict | None = None, chapters: list[dict] | None = None,
    progress: Callable[[dict], None] | None = None,
    verify_decode: bool = False,
) -> dict:
    report = index.span(start, end)
    if source_identity(source) != index.media:
        raise MediaError("Source does not match the frame index.")
    if destination.exists() or destination.suffix.lower() not in {".mkv", ".mp4", ".ts", ".mov"}:
        raise MediaError("The export requires an unused .mkv, .mp4, .ts, or .mov path.")
    audio_streams = [track["index"] for track in select_audio_tracks(index, audio_streams)]
    effective_audio_codec = "aac" if (audio_codec == "flac" and destination.suffix.lower() in {".mp4", ".ts", ".mov"}) else audio_codec
    audio_options = audio_encoder(effective_audio_codec)

    scale = str(index.time_base)
    first, stop = report["start_pts"], report["end_pts"]
    filters = [
        f"[0:{index.video['index']}]settb={scale},trim=start_pts={first}:end_pts={stop},"
        f"setpts=PTS-{first}[v]"
    ]
    maps = ["-map", "[v]"]
    audio_copy = effective_audio_codec == "copy" and bool(audio_streams)
    audio_copy_inputs: list[str] = []
    if audio_copy:
        audio_plan = []
        audio_maps = [arg for a_idx in range(len(audio_streams)) for arg in ("-map", f"1:a:{a_idx}")]
    else:
        audio_plan, audio_maps = audio_filters(index, start, end, audio_streams)

    field_order = index.video.get("field_order", "unknown")
    interlaced = field_order in {"tt", "bb", "tb", "bt"}
    hdr_flags, target_bitrate = resolve_hdr_and_bitrate(index.video)
    input_options = []
    used_hw_encoder: str | None = None
    explicit_gpu_map = {
        "hevc-nvenc": "hevc_nvenc",
        "h264-nvenc": "h264_nvenc",
        "hevc-qsv": "hevc_qsv",
        "h264-qsv": "h264_qsv",
        "hevc-amf": "hevc_amf",
        "h264-amf": "h264_amf",
    }
    if codec == "ffv1":
        encode = ["-c:v", "ffv1", "-level", "3", "-slicecrc", "1"]
    elif codec == "h264":
        hw_h264 = None if interlaced else select_best_hardware_encoder("h264")
        if hw_h264 is not None:
            input_options, encode = build_hardware_encoder_args(hw_h264, index.video)
            used_hw_encoder = hw_h264
        else:
            encode = ["-c:v", "libx264", "-crf", "16", "-preset", "fast", *hdr_flags]
            if interlaced:
                encode.extend(("-x264-params", "tff=1" if field_order[-1] == "t" else "bff=1"))
    elif codec == "h264-hw":
        hw_h264 = None if interlaced else select_best_hardware_encoder("h264")
        if hw_h264 is not None:
            input_options, encode = build_hardware_encoder_args(hw_h264, index.video)
            used_hw_encoder = hw_h264
        else:
            encode = ["-c:v", "libx264", "-crf", "16", "-preset", "fast", *hdr_flags]
            if interlaced:
                encode.extend(("-x264-params", "tff=1" if field_order[-1] == "t" else "bff=1"))
    elif codec in {"hevc-videotoolbox", "hevc-hw"}:
        hw_hevc = select_best_hardware_encoder("hevc")
        if sys.platform == "darwin":
            if interlaced or index.video.get("pix_fmt") not in {"yuv420p", "yuv420p10le"}:
                raise MediaError("VideoToolbox HEVC export requires macOS and progressive 8-bit or 10-bit 4:2:0 video.")
            input_options, encode = build_hardware_encoder_args("hevc_videotoolbox", index.video)
            used_hw_encoder = "hevc_videotoolbox"
        elif hw_hevc:
            input_options, encode = build_hardware_encoder_args(hw_hevc, index.video)
            used_hw_encoder = hw_hevc
        else:
            raise MediaError("Hardware HEVC encoder requires macOS VideoToolbox or Windows/Linux GPU encoder (NVENC / QSV / AMF).")
    elif codec in explicit_gpu_map:
        target_enc = explicit_gpu_map[codec]
        if target_enc not in probe_hardware_encoders() or not _can_use_encoder(target_enc):
            raise MediaError(f"Requested GPU encoder '{target_enc}' is unavailable on this machine.")
        input_options, encode = build_hardware_encoder_args(target_enc, index.video)
        used_hw_encoder = target_enc
    else:
        raise MediaError(f"Unsupported output codec: {codec}")
    if interlaced:
        encode.extend(("-field_order", field_order))

    destination.parent.mkdir(parents=True, exist_ok=True)
    ext = destination.suffix.lower()
    mux_flags = ["-movflags", "+faststart"] if ext in {".mp4", ".mov"} else []
    meta_input_idx = 2 if audio_copy else 1
    total_dur_sec = max(0.01, float(report["end_seconds"] - report["start_seconds"]))
    source_origin = float(index.video.get("source_origin") or 0.0)
    with tempfile.TemporaryDirectory(prefix=".autocut-export-", dir=destination.parent) as directory:
        if audio_copy:
            abs_start_sec = float(index.timestamp(start) * index.time_base)
            rel_start_sec = max(0.0, abs_start_sec - source_origin)
            dur_sec = max(0.01, index.seconds(end) - index.seconds(start))
            preroll = min(1.0, rel_start_sec)
            audio_tmp = Path(directory) / "audio.mkv"
            extract_maps = [arg for s_idx in audio_streams for arg in ("-map", f"0:{s_idx}")]
            ffmpeg(
                "-ss", f"{rel_start_sec - preroll:.6f}", "-i", str(source),
                "-ss", f"{preroll:.6f}", "-t", f"{dur_sec:.6f}",
                "-vn", *extract_maps, "-c:a", "copy",
                "-avoid_negative_ts", "make_non_negative", str(audio_tmp),
                strict=False,
            )
            audio_copy_inputs = ["-i", str(audio_tmp)]
        temporary = Path(directory) / f"export{ext}"
        meta_inputs: list[str] = []
        meta_maps: list[str] = ["-map_metadata", "-1"]
        if metadata or chapters:
            from .metadata_export import build_ffmetadata

            meta_path = Path(directory) / "ffmetadata.txt"
            seg_stub = {**(metadata or {}), **report}
            meta_path.write_text(
                build_ffmetadata(seg_stub, chapters=chapters), encoding="utf-8",
            )
            meta_inputs = ["-i", str(meta_path)]
            meta_maps = ["-map_metadata", str(meta_input_idx), "-map_chapters", str(meta_input_idx)]
        ffmpeg(
            *input_options, *bounded_input(source, index, start, end), *audio_copy_inputs, *meta_inputs,
            "-filter_complex_threads", "2", "-filter_complex", ";".join(filters + audio_plan),
            *maps, *audio_maps, *encode, *(audio_options if audio_maps else []),
            "-threads:v", "4", "-fps_mode:v", "passthrough",
            "-enc_time_base:v", "filter", *meta_maps, *mux_flags,
            "-avoid_negative_ts", "disabled", "-max_muxing_queue_size", "4096", str(temporary),
            strict=not audio_copy, progress=progress, total_seconds=total_dur_sec,
        )
        details = validate_export(
            temporary, index, start, end, len(audio_streams), effective_audio_codec,
            hardware=(used_hw_encoder == "hevc_videotoolbox" and sys.platform == "darwin"),
            decode=verify_decode,
        )
        if source_identity(source) != index.media:
            raise MediaError("Source changed during export.")
        publish_file(temporary, destination)
    return {
        **report, **details, "output": str(destination.resolve()), "mode": f"exact-{codec}",
        "audio_source_streams": audio_streams,
    }


def preview_stream_copy_range(index: FrameIndex, start: int, end: int) -> dict:
    """Compute actual keyframe-aligned boundaries and frame/second offsets for stream copy."""
    if not index.keyframes:
        raise MediaError("Stream copy requires indexed keyframes.")
    left_pos = bisect.bisect_right(index.keyframes, start) - 1
    actual_start = index.keyframes[max(0, left_pos)]
    right_pos = bisect.bisect_left(index.keyframes, end)
    actual_end = index.keyframes[right_pos] if right_pos < len(index.keyframes) else len(index.pts)
    if actual_end <= actual_start:
        actual_end = len(index.pts)
    return {
        "requested_start_frame": start,
        "requested_end_frame": end,
        "actual_start_frame": actual_start,
        "actual_end_frame": actual_end,
        "start_offset_frames": actual_start - start,
        "end_offset_frames": actual_end - end,
        "start_offset_seconds": round(index.seconds(actual_start) - index.seconds(start), 6),
        "end_offset_seconds": round(index.seconds(actual_end) - index.seconds(end), 6),
        **index.span(actual_start, actual_end),
    }


def _find_ts_pts_packet(
    fp,
    sync_offset: int,
    total_packets: int,
    video_pid: int,
    target_pts: int,
    first_pts: int,
    *,
    exact_match: bool = True,
) -> int | None:
    """Locate the 188-byte packet index for a video PES PTS using binary search + linear refine."""
    from .bml import TS_PACKET_SIZE, TS_SYNC_BYTE, _parse_pes_pts, _pid, PTS_WRAP

    def rel(pts: int) -> int:
        d = (pts - first_pts) % PTS_WRAP
        return d - PTS_WRAP if d > PTS_WRAP // 2 else d

    target_rel = rel(target_pts)

    def probe_after(pkt_idx: int, limit_pkts: int = 16000) -> tuple[int, int] | None:
        fp.seek(sync_offset + pkt_idx * TS_PACKET_SIZE)
        scanned = 0
        while scanned < limit_pkts:
            chunk = fp.read(TS_PACKET_SIZE * 256)
            if not chunk:
                break
            usable = len(chunk) - (len(chunk) % TS_PACKET_SIZE)
            if usable <= 0:
                break
            for i in range(0, usable, TS_PACKET_SIZE):
                pkt = chunk[i : i + TS_PACKET_SIZE]
                if pkt[0] == TS_SYNC_BYTE and _pid(pkt) == video_pid and (pkt[1] & 0x40):
                    afc = (pkt[3] >> 4) & 3
                    if afc & 1:
                        pos = 4 + (1 + pkt[4] if (afc & 2) else 0)
                        if pos < TS_PACKET_SIZE:
                            pts = _parse_pes_pts(pkt[pos:])
                            if pts is not None:
                                return pkt_idx + scanned + (i // TS_PACKET_SIZE), pts
            scanned += usable // TS_PACKET_SIZE
        return None

    lo, hi = 0, max(0, total_packets - 1)
    while hi - lo > 4000:
        mid = (lo + hi) // 2
        hit = probe_after(mid, limit_pkts=4000)
        if hit is None:
            hi = mid
            continue
        _, pts = hit
        if rel(pts) < target_rel:
            lo = hit[0]
        else:
            hi = mid

    scan_from = max(0, lo - 1024)
    fp.seek(sync_offset + scan_from * TS_PACKET_SIZE)
    best_idx: int | None = None
    best_dist = 10**18
    idx = scan_from
    max_scan = min(total_packets, hi + 16000)
    while idx < max_scan:
        chunk = fp.read(TS_PACKET_SIZE * 512)
        if not chunk:
            break
        usable = len(chunk) - (len(chunk) % TS_PACKET_SIZE)
        if usable <= 0:
            break
        for i in range(0, usable, TS_PACKET_SIZE):
            pkt = chunk[i : i + TS_PACKET_SIZE]
            if pkt[0] == TS_SYNC_BYTE and _pid(pkt) == video_pid and (pkt[1] & 0x40):
                afc = (pkt[3] >> 4) & 3
                if afc & 1:
                    pos = 4 + (1 + pkt[4] if (afc & 2) else 0)
                    if pos < TS_PACKET_SIZE:
                        pts = _parse_pes_pts(pkt[pos:])
                        if pts is not None:
                            cur_rel = rel(pts)
                            cur_idx = idx + (i // TS_PACKET_SIZE)
                            if exact_match and cur_rel == target_rel:
                                return cur_idx
                            dist = abs(cur_rel - target_rel)
                            if not exact_match and cur_rel >= target_rel:
                                return cur_idx
                            if dist < best_dist:
                                best_dist = dist
                                best_idx = cur_idx
                            if cur_rel > target_rel + 90000:
                                return best_idx if (exact_match and best_dist <= 9000) else None
        idx += usable // TS_PACKET_SIZE
    return best_idx if (exact_match and best_dist <= 9000) else None


def export_ts_packet_slice(
    source: Path, index: FrameIndex, actual_start: int, actual_end: int, destination: Path,
) -> dict | None:
    """Lossless 188-byte packet-level MPEG-TS slice preserving video, audio, ARIB captions, BML, EIT, and PSI/SI."""
    from .bml import TS_PACKET_SIZE, TS_SYNC_BYTE, _pid, parse_ts_pat_pmt

    pmt = parse_ts_pat_pmt(source)
    if not pmt["is_ts"] or pmt["video_pid"] is None:
        return None
    sync = int(pmt["sync_offset"])
    video_pid = int(pmt["video_pid"])
    pmt_pid = pmt.get("pmt_pid")
    file_size = source.stat().st_size
    total_packets = max(0, (file_size - sync) // TS_PACKET_SIZE)
    if total_packets <= 0:
        return None

    first_pts = index.timestamp(0)
    start_pts = index.timestamp(actual_start)
    with source.open("rb") as fp:
        start_pkt = (
            0
            if actual_start <= 0
            else _find_ts_pts_packet(fp, sync, total_packets, video_pid, start_pts, first_pts, exact_match=True)
        )
        if start_pkt is None:
            return None
        if actual_end >= len(index.pts):
            end_pkt = total_packets
        else:
            end_pts = index.timestamp(actual_end)
            found_end = _find_ts_pts_packet(
                fp, sync, total_packets, video_pid, end_pts, first_pts, exact_match=False
            )
            end_pkt = total_packets if found_end is None else min(total_packets, found_end)
        if end_pkt <= start_pkt:
            return None

        # Gather the latest PSI/SI preamble packets shortly before start_pkt so the slice starts cleanly.
        preamble_pids = {0x00, 0x10, 0x11, 0x12, 0x14, 0x24}
        if pmt_pid is not None:
            preamble_pids.add(int(pmt_pid))
        lookback_pkts = min(start_pkt, (4 * 1024 * 1024) // TS_PACKET_SIZE)
        preamble_by_pid: dict[int, list[bytes]] = {}
        if lookback_pkts > 0:
            fp.seek(sync + (start_pkt - lookback_pkts) * TS_PACKET_SIZE)
            raw_pre = fp.read(lookback_pkts * TS_PACKET_SIZE)
            # Keep only the latest packet for PAT/PMT/NIT/SDT/TOT/BIT and last few EIT packets.
            eit_ring: list[bytes] = []
            for i in range(0, len(raw_pre) - (len(raw_pre) % TS_PACKET_SIZE), TS_PACKET_SIZE):
                pkt = raw_pre[i : i + TS_PACKET_SIZE]
                if pkt[0] != TS_SYNC_BYTE:
                    continue
                p = _pid(pkt)
                if p == 0x12:
                    eit_ring.append(pkt)
                    if len(eit_ring) > 32:
                        eit_ring.pop(0)
                elif p in preamble_pids:
                    preamble_by_pid[p] = [pkt]
            if eit_ring:
                preamble_by_pid[0x12] = eit_ring

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".autocut-ts-", dir=destination.parent) as directory:
            temporary = Path(directory) / "slice.ts"
            with temporary.open("wb") as out:
                for p in sorted(preamble_by_pid):
                    for pkt in preamble_by_pid[p]:
                        out.write(pkt)
                fp.seek(sync + start_pkt * TS_PACKET_SIZE)
                remaining = (end_pkt - start_pkt) * TS_PACKET_SIZE
                while remaining > 0:
                    chunk = fp.read(min(262144, remaining))
                    if not chunk:
                        break
                    out.write(chunk)
                    remaining -= len(chunk)

            probed = ffprobe("-show_streams", "-show_format", str(temporary))
            video = next((s for s in probed.get("streams", []) if s.get("codec_type") == "video"), None)
            if video is None:
                return None
            if source_identity(source) != index.media:
                raise MediaError("Source changed during export.")
            publish_file(temporary, destination)

    return {
        "output": str(destination.resolve()),
        "mode": "stream-copy-ts-raw",
        "video_codec": video.get("codec_name"),
        "audio_codecs": [
            s.get("codec_name") for s in probed.get("streams", []) if s.get("codec_type") == "audio"
        ],
        "preserved_streams": len(probed.get("streams", [])),
        "metadata_preserved": True,
        "decoded_frames": actual_end - actual_start,
        "audio_source_streams": [t["index"] for t in index.audio],
        "ts_packets": end_pkt - start_pkt,
    }


def export_stream_copy(
    source: Path, index: FrameIndex, start: int, end: int, destination: Path,
    *, audio_streams: list[int] | None = None, metadata: dict | None = None,
    chapters: list[dict] | None = None,
) -> dict:
    """Fast lossless keyframe-aligned stream copy without video/audio re-encoding."""
    if source_identity(source) != index.media:
        raise MediaError("Source does not match the frame index.")
    if destination.exists() or destination.suffix.lower() not in {".mkv", ".mp4", ".ts", ".mov"}:
        raise MediaError("The export requires an unused .mkv, .mp4, .ts, or .mov path.")
    aligned = preview_stream_copy_range(index, start, end)
    actual_start = aligned["actual_start_frame"]
    actual_end = aligned["actual_end_frame"]
    audio_ids = [track["index"] for track in select_audio_tracks(index, audio_streams)]

    ext = destination.suffix.lower()
    all_audio_selected = (
        audio_streams is None
        or len(audio_ids) >= len(index.audio)
    )
    if source.suffix.lower() in {".ts", ".m2ts"} and ext == ".ts" and all_audio_selected:
        raw_res = export_ts_packet_slice(source, index, actual_start, actual_end, destination)
        if raw_res is not None:
            return {**aligned, **raw_res}

    start_sec = index.seconds(actual_start)
    duration_sec = max(0.01, index.seconds(actual_end) - start_sec)
    maps = ["-map", f"0:{index.video['index']}"]
    for stream_id in audio_ids:
        maps.extend(("-map", f"0:{stream_id}"))
    if ext == ".ts":
        maps.extend(("-map", "0:s?", "-map", "0:d?", "-copy_unknown"))
    elif ext == ".mkv":
        maps.extend(("-map", "0:s?"))

    destination.parent.mkdir(parents=True, exist_ok=True)
    mux_flags = ["-movflags", "+faststart"] if ext in {".mp4", ".mov"} else []
    with tempfile.TemporaryDirectory(prefix=".autocut-copy-", dir=destination.parent) as directory:
        temporary = Path(directory) / f"copy{ext}"
        meta_inputs: list[str] = []
        meta_maps: list[str] = ["-map_metadata", "0"]
        if metadata or chapters:
            from .metadata_export import build_ffmetadata

            meta_path = Path(directory) / "ffmetadata.txt"
            seg_stub = {**(metadata or {}), **aligned}
            meta_path.write_text(build_ffmetadata(seg_stub, chapters=chapters), encoding="utf-8")
            meta_inputs = ["-i", str(meta_path)]
            meta_maps = ["-map_metadata", "0", "-map_metadata", "1", "-map_chapters", "1"]
        ffmpeg(
            "-ss", f"{start_sec:.6f}", "-i", str(source), *meta_inputs,
            "-t", f"{duration_sec:.6f}", *maps, "-c", "copy", *meta_maps, *mux_flags,
            "-avoid_negative_ts", "make_zero", "-max_muxing_queue_size", "4096", str(temporary),
            strict=False,
        )
        probed = ffprobe("-show_streams", "-show_format", str(temporary))
        video = next((s for s in probed.get("streams", []) if s.get("codec_type") == "video"), None)
        if video is None:
            raise MediaError("Stream copy produced a file with no readable video stream.")
        if source_identity(source) != index.media:
            raise MediaError("Source changed during export.")
        publish_file(temporary, destination)
    return {
        **aligned,
        "output": str(destination.resolve()),
        "mode": "stream-copy",
        "video_codec": video.get("codec_name"),
        "audio_codecs": [
            s.get("codec_name") for s in probed.get("streams", []) if s.get("codec_type") == "audio"
        ],
        "preserved_streams": len(probed.get("streams", [])),
        "metadata_preserved": True,
        "decoded_frames": actual_end - actual_start,
        "audio_source_streams": audio_ids,
    }


def extract_filmstrip(
    source: Path, index: FrameIndex, workspace: Path, *, count: int = 24, width: int = 240,
) -> dict:
    """Extract evenly spaced JPEG thumbnails across the source for timeline scrubbing."""
    if source_identity(source) != index.media:
        raise MediaError("Source changed since indexing.")
    count = max(1, min(120, int(count)))
    width = max(64, min(640, int(width)))
    frame_count = len(index.pts)
    if count == 1 or frame_count <= 1:
        frames = [0]
    else:
        step = (frame_count - 1) / (count - 1)
        frames = sorted({min(frame_count - 1, max(0, int(round(i * step)))) for i in range(count)})

    strip_dir = workspace / f"filmstrip-{width}"
    strip_dir.mkdir(parents=True, exist_ok=True)
    interlaced = index.video.get("field_order") in {"tt", "bb", "tb", "bt"}

    hw_args = hardware_accel_input_args(index.video)

    def build_one(frame: int) -> dict:
        out_path = strip_dir / f"f-{frame:08d}.jpg"
        if not out_path.is_file():
            filters = []
            if interlaced:
                filters.append("yadif=mode=send_frame")
            filters.append(f"scale=w='min({width},iw)':h=-2")
            sec = index.seconds(frame)
            try:
                ffmpeg(
                    *hw_args, "-ss", f"{max(0.0, sec):.3f}", "-i", str(source),
                    "-map", f"0:{index.video['index']}", "-frames:v", "1", "-an", "-sn",
                    "-vf", ",".join(filters), "-q:v", "4", "-y", str(out_path),
                )
            except (MediaError, subprocess.CalledProcessError):
                ffmpeg(
                    "-ss", f"{max(0.0, sec - 1.0):.3f}", "-i", str(source),
                    "-map", f"0:{index.video['index']}", "-frames:v", "1", "-an", "-sn",
                    "-vf", ",".join(filters), "-q:v", "4", "-y", str(out_path),
                )
        return {
            "frame": frame,
            "seconds": round(index.seconds(frame), 3),
            "path": str(out_path.resolve()),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        tiles = list(pool.map(build_one, frames))

    return {
        "schema": "autocut.filmstrip.v1",
        "source_fingerprint": fingerprint(source),
        "frame_count": frame_count,
        "duration": index.duration,
        "tiles": tiles,
    }
