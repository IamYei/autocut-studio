"""Boundary-only rendering for the tested constant-rate KBS MPEG-2 layout."""

from __future__ import annotations

import bisect
import os
import tempfile
from fractions import Fraction
from pathlib import Path

from .media import FrameIndex, MediaError, audio_encoder, audio_filters, bounded_input, ffmpeg
from .media import publish_file, select_audio_tracks, source_identity, validate_export


def render_edge(source: Path, index: FrameIndex, first: int, stop: int, path: Path) -> None:
    start_pts, end_pts = index.timestamp(first), index.timestamp(stop)
    ffmpeg(
        *bounded_input(source, index, first, stop),
        "-map", f"0:{index.video['index']}", "-an",
        "-vf", f"settb=1/90000,trim=start_pts={start_pts}:end_pts={end_pts},setpts=PTS-{start_pts}",
        "-fps_mode", "passthrough", "-c:v", "mpeg2video", "-flags:v", "+ildct+ilme+cgop",
        "-g", "12", "-bf", "0", "-sc_threshold", "1000000000", "-q:v", "2",
        "-field_order", "tt", "-threads:v", "4", "-muxpreload", "0", "-muxdelay", "0", str(path),
    )


def smart_layout(index: FrameIndex, start: int, end: int) -> tuple[int, int]:
    index.span(start, end)
    video = index.video
    supported = (
        video["codec_name"], video.get("field_order"), video.get("pix_fmt"),
        video["width"], video["height"], index.time_base, video.get("avg_frame_rate"),
    )
    if supported != ("mpeg2video", "tt", "yuv420p", 1920, 1080, Fraction(1, 90000), "30000/1001"):
        raise MediaError("MPEG-2 smart rendering is available for the tested 1080i TFF layout.")
    if any(index.timestamp(i + 1) - index.timestamp(i) != 3003 for i in range(start, end)):
        raise MediaError("Smart rendering requires a continuous 30000/1001 clock in this range.")
    first_key = bisect.bisect_left(index.keyframes, start)
    last_key = bisect.bisect_left(index.keyframes, end) - 1
    if first_key >= last_key:
        raise MediaError("This range has no complete interior GOP. Select FFV1 or H.264.")
    return index.keyframes[first_key], index.keyframes[last_key]


def scan_copy_range(media, index: FrameIndex, start: int, body_start: int, body_limit: int, mux=None) -> int:
    """Check the packets in decode order and return the first frame requiring tail encoding."""
    stream = media.streams[index.video["index"]]
    origin = index.timestamp(start)
    first_pts, limit_pts = index.timestamp(body_start), index.timestamp(body_limit)
    media.seek(max(0, origin - 900000), stream=stream, backward=True)
    copied: set[int] = set()
    copying = reached_limit = False
    for packet in media.demux(stream):
        pts = packet.pts
        if pts == limit_pts:
            reached_limit = True
            break
        if pts == first_pts:
            if not packet.is_keyframe:
                raise MediaError("First copied MPEG-2 picture is not a random access picture.")
            copying = True
        if copying and pts is not None and pts >= first_pts:
            if pts in copied or pts >= limit_pts:
                raise MediaError("Interior MPEG-2 packet timestamps overlap.")
            order = body_start - start + len(copied)
            if (order - 3) * 3003 > pts - origin:
                raise MediaError("Source GOP reordering exceeds the tested MPEG-2 layout.")
            copied.add(pts)
            if mux is not None:
                mux(packet, pts)
    body_stop = body_start + len(copied)
    if not reached_limit or not copied or copied != set(index.pts[body_start:body_stop]):
        raise MediaError("The copied GOPs do not cover a continuous source frame range.")
    return body_stop


def preview_smart_range(source: Path, index: FrameIndex, start: int, end: int) -> tuple[int, int]:
    import av

    if source_identity(source) != index.media:
        raise MediaError("Source does not match the frame index.")
    body_start, body_limit = smart_layout(index, start, end)
    with av.open(str(source)) as media:
        body_stop = scan_copy_range(media, index, start, body_start, body_limit)
    if source_identity(source) != index.media:
        raise MediaError("Source changed during export planning.")
    return body_start, body_stop


def export_smart(
    source: Path, index: FrameIndex, start: int, end: int, destination: Path,
    *, audio_streams: list[int] | None = None, audio_codec: str = "flac",
    metadata: dict | None = None, chapters: list[dict] | None = None,
) -> dict:
    import av

    report = index.span(start, end)
    if source_identity(source) != index.media:
        raise MediaError("Source does not match the frame index.")
    if destination.exists() or destination.suffix.lower() != ".mkv":
        raise MediaError("The export requires an unused .mkv path.")
    video = index.video
    step = 3003
    body_start, body_limit = smart_layout(index, start, end)
    streams = [track["index"] for track in select_audio_tracks(index, audio_streams)]
    audio_options = audio_encoder(audio_codec)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".autocut-export-", dir=destination.parent) as folder:
        directory = Path(folder)
        video_path, output_path = directory / "video.mkv", directory / "export.mkv"
        with av.open(str(source)) as media:
            stream = media.streams[video["index"]]
            with av.open(str(video_path), mode="w", format="matroska") as output:
                target = output.add_stream_from_template(stream)
                order = 0

                def mux(packet: av.Packet, pts: int) -> None:
                    nonlocal order
                    packet.pts = pts - index.timestamp(start)
                    # Three frames of decode lead cover this format's reorder depth.
                    packet.dts = (order - 3) * step
                    if packet.dts > packet.pts:
                        raise MediaError("Source GOP reordering exceeds the tested MPEG-2 layout.")
                    packet.duration = step
                    packet.time_base = index.time_base
                    packet.stream = target
                    output.mux(packet)
                    order += 1

                def add_edge(first: int, stop: int, label: str) -> None:
                    if first == stop:
                        return
                    path = directory / f"{label}.ts"
                    render_edge(source, index, first, stop, path)
                    count = 0
                    with av.open(str(path)) as edge:
                        for packet in edge.demux(video=0):
                            if packet.pts is not None:
                                if first + count >= stop:
                                    raise MediaError("Encoder produced extra edge frames.")
                                mux(packet, index.timestamp(first + count))
                                count += 1
                    if count != stop - first:
                        raise MediaError("Encoder did not produce all expected edge frames.")

                add_edge(start, body_start, "head")
                body_stop = scan_copy_range(media, index, start, body_start, body_limit, mux)
                add_edge(body_stop, end, "tail")

        meta_inputs: list[str] = []
        meta_maps: list[str] = ["-map_metadata", "-1"]
        if metadata or chapters:
            from .metadata_export import build_ffmetadata

            meta_path = directory / "ffmetadata.txt"
            meta_path.write_text(build_ffmetadata({**(metadata or {}), **report}, chapters=chapters), encoding="utf-8")

        if audio_codec == "copy" and streams:
            start_sec = index.seconds(start)
            dur_sec = max(0.01, index.seconds(end) - start_sec)
            preroll = min(1.0, start_sec)
            audio_tmp = directory / "audio.mkv"
            audio_extract_maps: list[str] = []
            audio_out_maps: list[str] = []
            for a_idx, s_idx in enumerate(streams):
                audio_extract_maps.extend(("-map", f"0:{s_idx}"))
                audio_out_maps.extend(("-map", f"1:a:{a_idx}"))
            ffmpeg(
                "-ss", f"{start_sec - preroll:.6f}", "-i", str(source),
                "-ss", f"{preroll:.6f}", "-t", f"{dur_sec:.6f}",
                "-vn", *audio_extract_maps, "-c:a", "copy",
                "-avoid_negative_ts", "make_non_negative", str(audio_tmp),
                strict=False,
            )
            if metadata or chapters:
                meta_inputs = ["-i", str(directory / "ffmetadata.txt")]
                meta_maps = ["-map_metadata", "2", "-map_chapters", "2"]
            ffmpeg(
                "-i", str(video_path), "-i", str(audio_tmp), *meta_inputs,
                "-map", "0:v:0", *audio_out_maps, "-c", "copy",
                *meta_maps, "-avoid_negative_ts", "disabled",
                "-max_muxing_queue_size", "4096", str(output_path), strict=False,
            )
        elif streams:
            filters, maps = audio_filters(index, start, end, streams)
            if metadata or chapters:
                meta_inputs = ["-i", str(directory / "ffmetadata.txt")]
                meta_maps = ["-map_metadata", "2", "-map_chapters", "2"]
            ffmpeg(
                *bounded_input(source, index, start, end),
                "-i", str(video_path), *meta_inputs, "-filter_complex", ";".join(filters),
                "-map", "1:v:0", "-c:v", "copy", *maps, *audio_options,
                *meta_maps, "-avoid_negative_ts", "disabled", str(output_path),
            )
        else:
            if metadata or chapters:
                meta_inputs = ["-i", str(directory / "ffmetadata.txt")]
                meta_maps = ["-map_metadata", "1", "-map_chapters", "1"]
            ffmpeg(
                "-i", str(video_path), *meta_inputs, "-map", "0:v:0", "-c:v", "copy", "-an",
                *meta_maps, "-avoid_negative_ts", "disabled", str(output_path),
            )
        details = validate_export(output_path, index, start, end, len(streams), audio_codec)
        if source_identity(source) != index.media:
            raise MediaError("Source changed during export.")
        publish_file(output_path, destination)
    return {
        **report, **details, "output": str(destination.resolve()), "mode": "mpeg2-smart",
        "audio_source_streams": streams,
        "copied_start_frame": body_start, "copied_end_frame": body_stop,
        "copied_frames": body_stop - body_start,
        "encoded_frames": (body_start - start) + (end - body_stop),
    }
