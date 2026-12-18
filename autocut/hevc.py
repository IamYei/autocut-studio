"""Frame-accurate HEVC smart rendering for progressive Matroska sources."""

from __future__ import annotations

import bisect
import os
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Callable

import av

from .media import FrameIndex, MediaError, audio_encoder, audio_filters, bounded_input, ffmpeg
from .media import build_hardware_encoder_args, publish_file, select_audio_tracks
from .media import select_best_hardware_encoder, source_identity


PARAMETER_SETS = {32, 33, 34}
RANDOM_ACCESS = {19, 20, 21}


def nal_units(data: bytes):
    offset = 0
    while offset < len(data):
        size = int.from_bytes(data[offset:offset + 4], "big")
        stop = offset + 4 + size
        if size < 2 or stop > len(data):
            raise MediaError("Invalid HEVC length-prefixed unit.")
        yield (data[offset + 4] >> 1) & 63, data[offset:stop]
        offset = stop


def parameter_sets(extra: bytes) -> bytes:
    if len(extra) < 23 or extra[0] != 1 or extra[21] & 3 != 3:
        raise MediaError("HEVC smart rendering requires four-byte NAL lengths.")
    units = []
    kinds = set()
    offset = 23
    for _ in range(extra[22]):
        if offset + 3 > len(extra):
            raise MediaError("Truncated HEVC configuration.")
        kind = extra[offset] & 63
        count = int.from_bytes(extra[offset + 1:offset + 3], "big")
        offset += 3
        for _ in range(count):
            size = int.from_bytes(extra[offset:offset + 2], "big")
            offset += 2
            if size < 2 or offset + size > len(extra):
                raise MediaError("Truncated HEVC configuration unit.")
            if kind in PARAMETER_SETS:
                kinds.add(kind)
                units.append(size.to_bytes(4, "big") + extra[offset:offset + size])
            offset += size
    if kinds != PARAMETER_SETS or offset != len(extra):
        raise MediaError("HEVC configuration is missing parameter sets.")
    return b"".join(units)


def smart_layout(index: FrameIndex, start: int, end: int) -> tuple[int, int]:
    index.span(start, end)
    if (index.video["codec_name"] != "hevc"
            or index.video.get("pix_fmt") not in {"yuv420p", "yuv420p10le"}
            or index.video.get("field_order") not in {"progressive", "unknown", None}
            or index.time_base != Fraction(1, 1000)
            or select_best_hardware_encoder("hevc") is None):
        raise MediaError(
            "HEVC smart rendering requires progressive HEVC with a 1 ms clock and a hardware HEVC encoder (VideoToolbox / NVENC / QSV / AMF)."
        )
    first = bisect.bisect_left(index.keyframes, start)
    last = bisect.bisect_left(index.keyframes, end) - 1
    if first >= last:
        raise MediaError("This range has no complete HEVC GOP for smart rendering.")
    return index.keyframes[first], index.keyframes[last]


def copy_body(media, index: FrameIndex, first: int, limit: int, mux=None) -> int:
    formats = set(media.format.name.split(","))
    if not (formats & {"matroska", "mp4", "mov", "mpegts"}):
        raise MediaError("HEVC smart rendering requires Matroska, MP4, MOV, or MPEG-TS input.")
    stream = media.streams[index.video["index"]]
    parameter_sets(stream.codec_context.extradata or b"")
    first_pts, limit_pts = index.timestamp(first), index.timestamp(limit)
    media.seek(first_pts, stream=stream, backward=True)
    copying = reached_limit = False
    seen = set()
    for packet in media.demux(stream):
        pts = packet.pts
        if pts == limit_pts:
            reached_limit = True
            break
        if pts == first_pts:
            kinds = {kind for kind, _ in nal_units(bytes(packet))}
            if (not packet.is_keyframe or not kinds & RANDOM_ACCESS
                    or not PARAMETER_SETS.issubset(kinds)):
                raise MediaError("The first copied picture needs an HEVC random-access point and in-band parameter sets.")
            copying = True
        if not copying or pts is None:
            continue
        # A CRA can precede pictures displayed before it. The re-encoded head
        # already covers those pictures.
        if pts < first_pts:
            continue
        if pts in seen or pts >= limit_pts or packet.is_corrupt:
            raise MediaError("HEVC copy packets contain an invalid timestamp or corrupt data.")
        seen.add(pts)
        if mux is not None:
            mux(packet, pts)
    stop = first + len(seen)
    if not reached_limit or not seen or seen != set(index.pts[first:stop]):
        raise MediaError("HEVC copy packets do not cover a contiguous source range.")
    return stop


def preview_smart_range(source: Path, index: FrameIndex, start: int, end: int) -> tuple[int, int]:
    if source_identity(source) != index.media:
        raise MediaError("Source does not match the frame index.")
    first, limit = smart_layout(index, start, end)
    with av.open(str(source)) as media:
        stop = copy_body(media, index, first, limit)
    return first, stop


def render_edge(source: Path, index: FrameIndex, start: int, end: int, path: Path, mux) -> None:
    if start == end:
        return
    first, stop = index.timestamp(start), index.timestamp(end)
    enc = select_best_hardware_encoder("hevc")
    if enc is None:
        raise MediaError("HEVC smart rendering requires a working hardware HEVC encoder.")
    in_opts, enc_args = build_hardware_encoder_args(enc, index.video, no_bframes=True)
    trim_expr = f"settb={index.time_base},trim=start_pts={first}:end_pts={stop},setpts=PTS-{first}"
    try:
        ffmpeg(
            *in_opts, *bounded_input(source, index, start, end, preroll=2),
            "-map", f"0:{index.video['index']}", "-an",
            "-vf", trim_expr, *enc_args,
            "-fps_mode:v", "passthrough", "-enc_time_base:v", "filter", str(path),
        )
    except MediaError:
        if not in_opts:
            raise
        path.unlink(missing_ok=True)
        ffmpeg(
            *bounded_input(source, index, start, end, preroll=2),
            "-map", f"0:{index.video['index']}", "-an",
            "-vf", trim_expr, *enc_args,
            "-fps_mode:v", "passthrough", "-enc_time_base:v", "filter", str(path),
        )
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        if stream.time_base != index.time_base:
            raise MediaError("HEVC boundary encoder changed the video time base.")
        headers = parameter_sets(stream.codec_context.extradata or b"")
        count = 0
        for packet in clip.demux(stream):
            if packet.pts is None:
                continue
            if count >= end - start or packet.pts != index.timestamp(start + count) - first:
                raise MediaError("HEVC boundary encoder changed the source frame timestamps.")
            if count == 0:
                if not packet.is_keyframe:
                    raise MediaError("The first rendered HEVC picture must be independently decodable.")
                payload = av.Packet(headers + bytes(packet))
                payload.is_keyframe = True
                payload.duration = packet.duration
                packet = payload
            mux(packet, index.timestamp(start + count))
            count += 1
    if count != end - start:
        raise MediaError("HEVC boundary encoder returned an unexpected frame count.")


def export_smart(
    source: Path, index: FrameIndex, start: int, end: int, destination: Path, *,
    audio_streams: list[int] | None = None, audio_codec: str = "flac",
    metadata: dict | None = None, chapters: list[dict] | None = None,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    from .media import validate_smart_export

    if source_identity(source) != index.media:
        raise MediaError("Source does not match the frame index.")
    ext = destination.suffix.lower()
    if destination.exists() or ext not in {".mkv", ".mp4"}:
        raise MediaError("The export requires an unused .mkv or .mp4 path.")
    first, limit = smart_layout(index, start, end)
    tracks = [stream["index"] for stream in select_audio_tracks(index, audio_streams)]
    audio_options = audio_encoder(audio_codec)
    origin = index.timestamp(start)
    frame_tick = (index.pts[1] - index.pts[0]) if len(index.pts) > 1 else max(
        1, round(float(1 / Fraction(index.video.get("avg_frame_rate") or "60000/1001") / index.time_base))
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".autocut-export-", dir=destination.parent) as folder:
        temp = Path(folder)
        video, result = temp / "video.mkv", temp / f"export{ext}"
        with av.open(str(source)) as media, av.open(str(video), "w", format="matroska") as output:
            target = output.add_stream_from_template(media.streams[index.video["index"]])
            order = 0

            def mux(packet, pts):
                nonlocal order
                packet.pts = pts - origin
                # Allow decode-order lead across the encoded and open-GOP portions.
                frame = order - 12
                packet.dts = (index.timestamp(start + frame) - origin) if frame >= 0 else frame * frame_tick
                if packet.dts > packet.pts:
                    raise MediaError("HEVC reordering exceeds the supported decode lead.")
                packet.time_base = index.time_base
                packet.stream = target
                output.mux(packet)
                order += 1

            render_edge(source, index, start, first, temp / "head.mkv", mux)
            stop = copy_body(media, index, first, limit, mux)
            render_edge(source, index, stop, end, temp / "tail.mkv", mux)
            if order != end - start:
                raise MediaError("HEVC assembly returned an unexpected picture count.")

        meta_inputs: list[str] = []
        meta_maps: list[str] = ["-map_metadata", "-1"]
        mux_flags = ["-movflags", "+faststart"] if ext == ".mp4" else []

        def prepare_meta(meta_idx: int) -> None:
            nonlocal meta_inputs, meta_maps
            if metadata or chapters:
                from .metadata_export import build_ffmetadata

                meta_path = temp / "ffmetadata.txt"
                seg_stub = {**(metadata or {}), **index.span(start, end)}
                meta_path.write_text(build_ffmetadata(seg_stub, chapters=chapters), encoding="utf-8")
                meta_inputs = ["-i", str(meta_path)]
                meta_maps = ["-map_metadata", str(meta_idx), "-map_chapters", str(meta_idx)]

        source_origin = float(index.video.get("source_origin") or 0.0)
        total_dur_sec = max(0.01, index.seconds(end) - index.seconds(start))
        if audio_codec == "copy" and tracks:
            abs_start_sec = float(index.timestamp(start) * index.time_base)
            rel_start_sec = max(0.0, abs_start_sec - source_origin)
            dur_sec = max(0.01, index.seconds(end) - index.seconds(start))
            preroll = min(1.0, rel_start_sec)
            audio_tmp = temp / "audio.mkv"
            audio_extract_maps: list[str] = []
            audio_out_maps: list[str] = []
            for a_idx, s_idx in enumerate(tracks):
                audio_extract_maps.extend(("-map", f"0:{s_idx}"))
                audio_out_maps.extend(("-map", f"1:a:{a_idx}"))
            # Extract trimmed audio with non-negative PTS first so muxing NEVER shifts the frame-accurate video PTS.
            ffmpeg(
                "-ss", f"{rel_start_sec - preroll:.6f}", "-i", str(source),
                "-ss", f"{preroll:.6f}", "-t", f"{dur_sec:.6f}",
                "-vn", *audio_extract_maps, "-c:a", "copy",
                "-avoid_negative_ts", "make_non_negative", str(audio_tmp),
                strict=False,
            )
            prepare_meta(2)
            ffmpeg(
                "-i", str(video), "-i", str(audio_tmp), *meta_inputs,
                "-map", "0:v:0", *audio_out_maps, "-c", "copy",
                *meta_maps, *mux_flags, "-avoid_negative_ts", "disabled",
                "-max_muxing_queue_size", "4096", str(result), strict=False,
                progress=progress, total_seconds=total_dur_sec,
            )
        elif tracks:
            filters, maps = audio_filters(index, start, end, tracks)
            prepare_meta(2)
            ffmpeg(
                *bounded_input(source, index, start, end, preroll=2), "-i", str(video), *meta_inputs,
                "-filter_complex", ";".join(filters),
                "-map", "1:v:0", "-c:v", "copy", *maps, *audio_options,
                *meta_maps, *mux_flags, "-avoid_negative_ts", "disabled", str(result),
                progress=progress, total_seconds=total_dur_sec,
            )
        else:
            prepare_meta(1)
            ffmpeg(
                "-i", str(video), *meta_inputs,
                "-map", "0:v:0", "-c:v", "copy", "-an",
                *meta_maps, *mux_flags, "-avoid_negative_ts", "disabled", str(result),
                progress=progress, total_seconds=total_dur_sec,
            )
        details = validate_smart_export(result, index, start, end, len(tracks), audio_codec)
        if source_identity(source) != index.media:
            raise MediaError("Source changed during export.")
        publish_file(result, destination)
    return {
        **index.span(start, end), **details, "output": str(destination.resolve()), "mode": "hevc-smart",
        "audio_source_streams": tracks, "copied_start_frame": first, "copied_end_frame": stop,
        "copied_frames": stop - first, "encoded_frames": end - start - (stop - first),
    }
