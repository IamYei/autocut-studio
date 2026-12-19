"""Local media API shared by the CLI and desktop clients."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Callable
from unicodedata import normalize

from .media import (
    FrameIndex,
    MediaError,
    active_hardware_decoder_label,
    audio_encoder,
    export_exact,
    export_stream_copy,
    extract_filmstrip,
    extract_filmstrip_fast,
    extract_waveform_fast,
    ffmpeg,
    ffprobe,
    fingerprint,
    list_verified_hardware_encoders,
    load_index,
    preview_stream_copy_range,
    publish_file,
    quick_probe,
    read_frame_png,
    read_frame_png_fast,
    select_audio_tracks,
    select_best_hardware_encoder,
    source_identity,
    write_json,
)
from .metadata_export import build_ffmetadata, export_cmx3600_edl, export_mkv_chapters_xml, export_timeline_csv
from .metadata_export import parse_setlist_csv, reconcile_setlist
from .naming import MNET_TEMPLATE, SUPPORTED_CONTAINERS, broadcast_prefix as infer_broadcast_prefix
from .naming import parse_source_metadata, render_filename
from .progress import Progress, emit

CODECS = (
    "ffv1", "h264", "h264-hw", "h264-nvenc", "h264-qsv", "h264-amf",
    "hevc-videotoolbox", "hevc-hw", "hevc-nvenc", "hevc-qsv", "hevc-amf",
    "mpeg2-smart", "hevc-smart", "stream-copy",
)
PROGRAM_PRESET_NAMES = (
    "auto", "inkigayo", "music-bank", "weekly-music",
    "gayo-festival", "award-show", "concert-festival", "generic",
)


class LocalBackend:
    def __init__(
        self, source: Path, workspace: Path, *, video_stream: int | None = None,
    ) -> None:
        self.source = source.resolve(strict=True)
        self.workspace = workspace.resolve()
        self._video_stream = video_stream
        self._index: FrameIndex | None = None
        self._probe: dict | None = None

    @property
    def probe(self) -> dict:
        if self._probe is None:
            self._probe = quick_probe(self.source, self._video_stream)
        return self._probe

    @property
    def index(self) -> FrameIndex:
        if self._index is None:
            self._index = load_index(self.source, self.workspace / "index.json", self._video_stream)
        return self._index

    def ensure_index(self, *, progress: Progress | None = None) -> FrameIndex:
        if self._index is None:
            self._index = load_index(
                self.source, self.workspace / "index.json", self._video_stream, progress=progress,
            )
        return self._index

    @property
    def has_cached_index(self) -> bool:
        return self._index is not None or (self.workspace / "index.json").is_file()

    def inspect(self) -> dict:
        if self.has_cached_index:
            index = self.index
            return {
                "schema": "autocut.inspect.v1", "source": index.media,
                "source_fingerprint": fingerprint(self.source),
                "video": index.video, "audio": index.audio,
                "frame_count": len(index.pts), "duration": index.duration,
                "first_pts": index.pts[0], "end_pts": index.end_pts,
                "keyframes": len(index.keyframes), "time_base": str(index.time_base),
                "inferred_metadata": parse_source_metadata(self.source),
            }
        info = self.probe
        return {
            "schema": "autocut.inspect.v1", "source": info["media"],
            "source_fingerprint": fingerprint(self.source),
            "video": info["video"], "audio": info["audio"],
            "frame_count": info["frame_count"], "duration": info["duration"],
            "first_pts": info["first_pts"], "end_pts": info["end_pts"],
            "keyframes": 0, "time_base": info["time_base"],
            "inferred_metadata": parse_source_metadata(self.source),
        }

    def analyze(
        self, *, ocr_command: str | None = None, speech_model: Path | None = None,
        vision_backend: str = "auto", events: Progress | None = None, performance_references: Path | None = None,
        audio_backend: str = "auto", ocr_backend: str = "auto", merge_references: bool = False,
        program_preset: str = "auto", face_library: Path | None = None,
    ) -> dict:
        if merge_references and performance_references is None:
            raise MediaError("Combining reference and programme recognition requires a reference manifest.")
        if program_preset not in PROGRAM_PRESET_NAMES:
            raise MediaError(f"Unsupported program preset: {program_preset}")
        started = perf_counter()
        # Unified show-agnostic analysis: all presets share universal multi-modal detection
        # instead of forking per TV program layout.
        universal_preset = "generic" if program_preset == "generic" else "auto"
        detector = "audio-reference" if (performance_references and not merge_references) else f"universal:{universal_preset}"
        probe_video = self.probe["video"]
        accel_label = active_hardware_decoder_label(probe_video)
        emit(events, "analysis", "started", detector=detector, program_preset=program_preset,
             duration_seconds=self.probe["duration"], frame_count=self.probe["frame_count"],
             merge_references=merge_references, percent=5.0, accel=accel_label)
        self.ensure_index(progress=events)
        accel_label = active_hardware_decoder_label(self.index.video)
        emit(events, "analysis", "running", detector=detector, program_preset=program_preset,
             duration_seconds=self.index.duration, frame_count=len(self.index.pts),
             merge_references=merge_references, percent=15.0, accel=accel_label)
        references = None
        if performance_references:
            from .performance import analyze_performances

            references = analyze_performances(self.source, self.index, performance_references, events)
        if references is None or merge_references:
            from .ocr import OCR
            from .universal import analyze_universal

            ocr = OCR(self.workspace, ocr_backend, ocr_command)
            result = analyze_universal(
                self.source, self.index, self.workspace,
                preset=universal_preset, ocr=ocr, vision_backend=vision_backend,
                audio_backend=audio_backend, progress=events, face_library=face_library,
            )
            result["ocr_backend"] = ocr.backend
            result["program_preset"] = program_preset
            if references is not None:
                from .performance import merge_performance_references

                result = merge_performance_references(self.index, result, references)
                emit(events, "reference_integration", "finished", references=result["reference_matches"])
        else:
            result = references
        result["analysis_seconds"] = round(perf_counter() - started, 3)
        result["source_fingerprint"] = fingerprint(self.source)
        result["video_stream"] = self.index.video["index"]
        result["inferred_metadata"] = parse_source_metadata(self.source)
        write_json(self.workspace / "detections.json", result)
        emit(events, "analysis", "finished", elapsed_seconds=result["analysis_seconds"],
             percent=100.0, accel=accel_label,
             detections=str(self.workspace / "detections.json"),
             candidates=[{key: item.get(key) for key in (
                 "id", "kind", "title", "artist", "suggested_start_frame", "suggested_end_frame",
                 "start_note", "end_note", "source_ends_during_clip", "chapters",
                 "related_stage_id", "performance_reference_id",
             )} for item in result["candidates"]])
        return result

    def _analyze_broadcast(
        self, inkigayo: bool, ocr: OCR, speech_model: Path | None,
        vision_backend: str, audio_backend: str, events: Progress | None,
    ) -> dict:
        from .vision import load_stage_card_model

        vision = load_stage_card_model(vision_backend)
        vision_info = vision.info if vision else {
            "requested_backend": vision_backend, "mode": "legacy",
            **({"reason": "onnxruntime_unavailable"} if vision_backend == "auto" else {}),
        }
        emit(events, "vision", "finished", **vision_info)
        if inkigayo:
            from .inkigayo import analyze_inkigayo

            result = analyze_inkigayo(
                self.source, self.index, self.workspace, ocr=ocr, vision=vision, progress=events,
                audio_backend=audio_backend,
            )
        else:
            from .music_bank import analyze_music_bank

            result = analyze_music_bank(
                self.source, self.index, self.workspace, ocr=ocr,
                speech_model=speech_model, vision=vision, progress=events,
            )
        result["vision"] = vision_info
        return result

    def preview(self, frame: int, *, width: int = 960, deinterlace: bool = True) -> dict:
        if self.has_cached_index:
            png = read_frame_png(self.source, self.index, frame, width=width, deinterlace=deinterlace)
            return {
                "schema": "autocut.frame-preview.v1", "video_stream": self.index.video["index"],
                "frame": frame, "pts": self.index.timestamp(frame), "time_base": str(self.index.time_base),
                "seconds": round(self.index.seconds(frame), 6), "mime_type": "image/png",
                "image_base64": base64.b64encode(png).decode("ascii"),
            }
        png, sec = read_frame_png_fast(self.source, self.probe, frame, width=width, deinterlace=deinterlace)
        return {
            "schema": "autocut.frame-preview.v1", "video_stream": self.probe["video"]["index"],
            "frame": frame, "pts": 0, "time_base": self.probe["time_base"],
            "seconds": round(sec, 6), "mime_type": "image/png",
            "image_base64": base64.b64encode(png).decode("ascii"),
        }

    def draft(self, *, manual: bool = False) -> dict:
        """Place usable detections on a continuous timeline for manual review."""
        if manual:
            return self._draft([], fingerprint(self.source))
        path = self.workspace / "detections.json"
        if not path.is_file():
            raise MediaError("Analyze the source before creating a review draft.")
        detections = json.loads(path.read_text(encoding="utf-8-sig"))
        frame_count = len(self.index.pts)
        source_fingerprint = fingerprint(self.source)
        video_stream = self.index.video["index"]
        if (source_identity(self.source) != self.index.media
                or detections.get("source") != self.index.media
                or detections.get("source_fingerprint") != source_fingerprint
                or detections.get("frame_count") != frame_count
                or detections.get("video_stream", video_stream) != video_stream):
            raise MediaError("Detection results do not match the current source index.")

        return self._draft(detections["candidates"], source_fingerprint)

    def _draft(self, candidates: list[dict], source_fingerprint: str) -> dict:
        if source_identity(self.source) != self.index.media:
            raise MediaError("Source changed since indexing.")
        frame_count = len(self.index.pts)
        segments, unresolved, ranges = [], [], []
        used_ids = {candidate["id"] for candidate in candidates}
        if len(used_ids) != len(candidates):
            raise MediaError("Detection candidate IDs must be unique.")
        for candidate in candidates:
            start, end = candidate.get("suggested_start_frame"), candidate.get("suggested_end_frame")
            if type(start) is int and type(end) is int and 0 <= start < end <= frame_count:
                ranges.append((start, end, candidate))
            else:
                unresolved.append({**candidate, "review_issue": "invalid_or_missing_boundary"})

        def add_gap(start: int, end: int) -> None:
            gap_id = f"unclassified-{start}"
            while gap_id in used_ids:
                gap_id += "-gap"
            segments.append({
                "id": gap_id, "kind": "unclassified", "state": "needs_review",
                **self.index.span(start, end),
            })

        ranges.sort(key=lambda item: item[:2])
        cursor = position = 0
        while position < len(ranges):
            start, end, candidate = ranges[position]
            following = position + 1
            group_end = end
            while following < len(ranges) and ranges[following][0] < group_end:
                group_end = max(group_end, ranges[following][1])
                following += 1
            if following > position + 1:
                for _, _, conflict in ranges[position:following]:
                    unresolved.append({**conflict, "review_issue": "overlapping_candidate"})
            else:
                if start > cursor:
                    add_gap(cursor, start)
                segments.append({
                    "id": candidate["id"], "kind": candidate["kind"],
                    "title": candidate.get("title"), "state": "needs_review",
                    **{key: candidate[key] for key in ("artist", "filename_label", "start_note", "end_note",
                                                       "source_ends_during_clip", "chapters", "evidence", "roles",
                                                       "pad_before_seconds", "pad_after_seconds",
                                                       "related_stage_id", "performance_reference_id")
                       if key in candidate},
                    "end_search_near_source_end": candidate.get("end_search_near_source_end", False),
                    **self.index.span(start, end),
                })
                cursor = end
            position = following
        if cursor < frame_count:
            add_gap(cursor, frame_count)
        return {
            "schema": "autocut.review-draft.v1", "source": self.index.media,
            "source_fingerprint": source_fingerprint, "frame_count": frame_count,
            "video_stream": self.index.video["index"], "segments": segments,
            "unresolved_candidates": unresolved,
        }

    def review(self, segments: list[dict], *, broadcast_prefix: str | None = None) -> dict:
        """Validate caller-confirmed edits and bind them to this source."""
        if source_identity(self.source) != self.index.media:
            raise MediaError("Source changed since indexing.")
        if not isinstance(segments, list):
            raise MediaError("Reviewed segments must be a JSON array.")
        if broadcast_prefix is not None and (
            not isinstance(broadcast_prefix, str) or not broadcast_prefix.strip()
        ):
            raise MediaError("Broadcast filename prefix must be nonempty text.")
        previous = 0
        seen_ids = set()
        ranges = []
        for segment in segments:
            try:
                identifier, kind = segment["id"], segment["kind"]
                start, end = segment["start_frame"], segment["end_frame"]
            except (KeyError, TypeError) as exc:
                raise MediaError("Every segment needs an ID, kind, and frame range.") from exc
            if (not isinstance(identifier, str) or not identifier.strip() or identifier in seen_ids
                    or not isinstance(kind, str) or not kind.strip()):
                raise MediaError("Segments must have unique IDs and a nonempty kind.")
            if type(start) is not int or type(end) is not int or start != previous:
                raise MediaError("Timeline must use continuous integer frame ranges in source order.")
            normalized = {**segment, **self.index.span(start, end)}
            previous = end
            seen_ids.add(identifier)
            if "chapters" in segment:
                chapters = segment["chapters"]
                if not isinstance(chapters, list):
                    raise MediaError(f"Chapters of {identifier} must be a JSON array.")
                normalized["chapters"] = []
                for chapter in chapters:
                    if not isinstance(chapter, dict):
                        raise MediaError(f"Each chapter of {identifier} must be an object.")
                    cid, ckind = chapter.get("id"), chapter.get("kind")
                    first, stop = chapter.get("start_frame"), chapter.get("end_frame")
                    if (not isinstance(cid, str) or not cid.strip() or cid in seen_ids
                            or not isinstance(ckind, str) or not ckind.strip()):
                        raise MediaError("Chapters need a globally unique ID and a nonempty kind.")
                    if type(first) is not int or type(stop) is not int or not start <= first < stop <= end:
                        raise MediaError(f"Chapter {cid} is outside its parent segment {identifier}.")
                    seen_ids.add(cid)
                    normalized["chapters"].append({
                        **chapter, "parent_id": identifier, **self.index.span(first, stop),
                    })
                normalized["chapters"].sort(key=lambda chapter: chapter["start_frame"])
            ranges.append(normalized)
        if previous != len(self.index.pts):
            raise MediaError("Timeline does not cover the end of the source.")
        return {
            "schema": "autocut.reviewed-timeline.v1", "source_size": self.index.media["size"],
            "source_fingerprint": fingerprint(self.source), "frame_count": len(self.index.pts),
            "first_pts": self.index.pts[0], "video_time_base": str(self.index.time_base),
            "video_stream": self.index.video["index"],
            "segments": ranges,
            **({"broadcast_prefix": broadcast_prefix} if broadcast_prefix is not None else {}),
        }

    def cut(
        self, start: int, end: int, destination: Path, *, codec: str = "ffv1",
        audio_streams: list[int] | None = None, audio_codec: str = "flac",
        metadata: dict | None = None, chapters: list[dict] | None = None,
        progress: Callable[[dict], None] | None = None,
        verify_decode: bool = False,
    ) -> dict:
        if codec == "stream-copy":
            return export_stream_copy(
                self.source, self.index, start, end, destination,
                audio_streams=audio_streams, metadata=metadata, chapters=chapters,
            )
        if codec in {"mpeg2-smart", "hevc-smart"}:
            if codec == "mpeg2-smart":
                from .mpeg2 import export_smart

                return export_smart(
                    self.source, self.index, start, end, destination, audio_streams=audio_streams,
                    audio_codec=audio_codec, metadata=metadata, chapters=chapters,
                )
            from .hevc import export_smart

            try:
                return export_smart(
                    self.source, self.index, start, end, destination, audio_streams=audio_streams,
                    audio_codec=audio_codec, metadata=metadata, chapters=chapters,
                    progress=progress,
                )
            except MediaError as exc:
                reason = str(exc)
                if not any(tok in reason for tok in (
                    "no complete HEVC GOP", "requires progressive HEVC", "Matroska input",
                    "Matroska, MP4, MOV, or MPEG-TS", "missing parameter sets",
                    "four-byte NAL lengths", "in-band parameter sets",
                    "hardware HEVC encoder",
                )):
                    raise
                field_order = self.index.video.get("field_order", "unknown")
                interlaced = field_order in {"tt", "bb", "tb", "bt"}
                hevc_hw = None if interlaced else select_best_hardware_encoder("hevc")
                h264_hw = None if interlaced else select_best_hardware_encoder("h264")
                fallback = "hevc-hw" if hevc_hw else ("h264-hw" if h264_hw else "h264")
                return export_exact(
                    self.source, self.index, start, end, destination, codec=fallback,
                    audio_streams=audio_streams, audio_codec=audio_codec,
                    metadata=metadata, chapters=chapters, progress=progress, verify_decode=verify_decode,
                )
        try:
            return export_exact(
                self.source, self.index, start, end, destination, codec=codec, audio_streams=audio_streams,
                audio_codec=audio_codec, metadata=metadata, chapters=chapters,
                progress=progress, verify_decode=verify_decode,
            )
        except MediaError as exc:
            reason = str(exc)
            if "Requested GPU encoder" not in reason and "Hardware HEVC encoder requires" not in reason:
                raise
            field_order = self.index.video.get("field_order", "unknown")
            interlaced = field_order in {"tt", "bb", "tb", "bt"}
            target_family = "hevc" if "hevc" in codec else "h264"
            best_hw = None if interlaced else select_best_hardware_encoder(target_family)
            fallback = f"{target_family}-hw" if best_hw else "h264"
            res = export_exact(
                self.source, self.index, start, end, destination, codec=fallback,
                audio_streams=audio_streams, audio_codec=audio_codec,
                metadata=metadata, chapters=chapters, progress=progress, verify_decode=verify_decode,
            )
            res.setdefault("warnings", []).append(f"{reason}; fell back to {fallback}")
            return res

    def waveform(self, *, bins: int = 1200) -> dict:
        if not self.has_cached_index:
            return extract_waveform_fast(self.source, self.probe, bins=bins)
        from .audio import read_envelope

        bins = max(32, min(8192, int(bins)))
        rms = read_envelope(self.source, self.index, self.workspace)
        if rms.size == 0:
            peaks = []
        else:
            max_val = float(rms.max()) or 1.0
            norm = rms / max_val
            if len(norm) <= bins:
                peaks = [round(float(v), 4) for v in norm]
            else:
                edges = [int(round(i * len(norm) / bins)) for i in range(bins + 1)]
                peaks = [
                    round(float(norm[a:max(a + 1, b)].max()), 4)
                    for a, b in zip(edges, edges[1:])
                ]
        return {
            "schema": "autocut.waveform.v1",
            "source_fingerprint": fingerprint(self.source),
            "duration": self.index.duration,
            "bins": len(peaks),
            "peaks": peaks,
        }

    def filmstrip(self, *, count: int = 24, width: int = 240) -> dict:
        if not self.has_cached_index:
            return extract_filmstrip_fast(self.source, self.probe, self.workspace, count=count, width=width)
        return extract_filmstrip(self.source, self.index, self.workspace, count=count, width=width)

    def frame_at(self, seconds: float) -> dict:
        if not self.has_cached_index:
            fps = float(self.probe["fps"]) or 30.0
            fc = max(1, int(self.probe["frame_count"]))
            frame = min(fc - 1, max(0, int(round(max(0.0, seconds) * fps))))
            return {
                "schema": "autocut.frame-query.v1",
                "requested_seconds": seconds,
                "frame": frame,
                "pts": 0,
                "seconds": round(frame / fps, 6),
            }
        frame = self.index.frame_at(seconds)
        return {
            "schema": "autocut.frame-query.v1",
            "requested_seconds": seconds,
            "frame": frame,
            "pts": self.index.timestamp(frame),
            "seconds": round(self.index.seconds(frame), 6),
        }

    def collage(
        self, destination: Path, *, grid: str = "4x4", tile_width: int = 480,
        theme: str = "studio-dark", title: str | None = None, artist: str | None = None,
        subtitle: str | None = None, show_timestamps: bool = True, show_header: bool = True,
    ) -> dict:
        from .collage import CollageOptions, generate_collage, parse_grid

        cols, rows = parse_grid(grid)
        opts = CollageOptions(
            cols=cols, rows=rows, tile_width=tile_width, theme=theme,
            title=title, artist=artist, subtitle=subtitle,
            show_timestamps=show_timestamps, show_header=show_header,
        )
        return generate_collage(self.source, destination, opts)

    def export_metadata(self, timeline: dict, destination: Path, *, fmt: str = "csv") -> dict:
        validated = self._validated_timeline(timeline)
        segments = validated["segments"]
        normalized_fmt = "chapters-xml" if fmt == "xml" else fmt
        if normalized_fmt == "csv":
            path = export_timeline_csv(segments, destination)
        elif normalized_fmt == "chapters-xml":
            path = export_mkv_chapters_xml(segments, destination)
        elif normalized_fmt == "edl":
            rate = self.index.video.get("avg_frame_rate", "30/1")
            try:
                num, den = (int(x) for x in str(rate).split("/"))
                fps = num / max(1, den)
            except Exception:
                fps = 30.0
            path = export_cmx3600_edl(segments, destination, title=self.source.stem, fps=fps)
        else:
            raise MediaError(f"Unsupported metadata export format: {fmt}")
        return {"schema": "autocut.metadata-export.v1", "format": normalized_fmt, "output": str(path.resolve())}

    def reconcile_setlist(self, timeline: dict, setlist_csv: Path) -> dict:
        validated = self._validated_timeline(timeline)
        rows = parse_setlist_csv(setlist_csv)
        return reconcile_setlist(rows, validated["segments"])

    def export_dataset(self, timeline: dict, destination: Path, *, samples_per_segment: int = 5) -> dict:
        from .scene_model import export_training_dataset

        validated = self._validated_timeline(timeline)
        return export_training_dataset(
            self.source, self.index, validated, destination,
            samples_per_segment=samples_per_segment,
        )

    def _validated_timeline(self, timeline: dict) -> dict:
        if timeline.get("schema") != "autocut.reviewed-timeline.v1":
            raise MediaError("A reviewed timeline is required.")
        validated = self.review(timeline["segments"], broadcast_prefix=timeline.get("broadcast_prefix"))
        source_fields = ("source_size", "source_fingerprint", "frame_count", "first_pts", "video_time_base")
        if (any(timeline.get(key) != validated[key] for key in source_fields)
                or timeline.get("video_stream", validated["video_stream"]) != validated["video_stream"]):
            raise MediaError("Timeline does not match the source index.")
        return validated

    def save_performance_reference(self, timeline: dict, clip_id: str, directory: Path) -> dict:
        from .performance import save_reference

        segments = self._validated_timeline(timeline)["segments"]
        segment = next((item for item in segments if item["id"] == clip_id and item["kind"] == "stage"), None)
        if segment is None:
            raise MediaError("Select a stage ID from the reviewed timeline.")
        path = save_reference(self.source, self.index, segment, directory)
        return {"references": str(path), "clip_id": clip_id}

    def plan(
        self, timeline: dict, directory: Path, *, kinds: list[str],
        clip_ids: list[str] | None = None, codec: str = "ffv1", unit: str = "segment",
        audio_streams: list[int] | None = None, audio_codec: str = "flac",
        filename_template: str | None = None, release_tag: str | None = None,
        date: str | None = None, container: str = "auto",
    ) -> dict:
        if unit not in ("segment", "chapter"):
            raise MediaError(f"Unsupported export unit: {unit}")
        validated = self._validated_timeline(timeline)
        requested_ids = set(clip_ids or [])
        entries = validated["segments"]
        if unit == "chapter":
            entries = [chapter for parent in entries for chapter in parent.get("chapters", [])]
        segments = [
            item for item in entries
            if item["kind"] in kinds and (not requested_ids or item["id"] in requested_ids)
        ]
        if not segments or requested_ids - {item["id"] for item in segments}:
            raise MediaError("No matching segments or one or more requested clip IDs are missing.")
        jobs = self._plan_segments(
            segments, directory, codec=codec, audio_streams=audio_streams, audio_codec=audio_codec,
            prefix=validated.get("broadcast_prefix"), template=filename_template, date=date,
            release_tag=release_tag, container=container,
        )
        return {"schema": "autocut.export-plan.v1", "jobs": jobs}

    def _plan_segments(
        self, segments: list[dict], directory: Path, *, codec: str, audio_streams: list[int] | None,
        audio_codec: str, prefix: str | None, template: str | None,
        date: str | None, release_tag: str | None, container: str = "auto",
    ) -> list[dict]:
        if codec not in CODECS:
            raise MediaError(f"Unsupported output codec: {codec}")
        audio_encoder(audio_codec)
        audio_tracks = select_audio_tracks(self.index, audio_streams)
        jobs = []
        names = set()
        existing = {normalize("NFC", item.name).casefold() for item in directory.iterdir()} if directory.exists() else set()
        for segment in segments:
            audio_label = (
                (audio_tracks[0].get("codec_name") or "copy") if (audio_codec == "copy" and audio_tracks)
                else (audio_codec if audio_tracks else None)
            )
            name = render_filename(
                self.source, segment, self.index.video, codec, audio_label,
                prefix=prefix, template=template, date=date, release_tag=release_tag, container=container,
            )
            destination = directory / name
            if name.casefold() in existing:
                raise MediaError(f"Output already exists: {destination}")
            if destination.name.casefold() in names:
                raise MediaError("Multiple segments would have the same output path.")
            names.add(destination.name.casefold())
            raw_start, raw_end = segment["start_frame"], segment["end_frame"]
            pad_before = max(0.0, float(segment.get("pad_before_seconds") or 0.0))
            pad_after = max(0.0, float(segment.get("pad_after_seconds") or 0.0))
            start = max(0, self.index.frame_at(max(0.0, self.index.seconds(raw_start) - pad_before))) if pad_before > 0 else raw_start
            end = min(len(self.index.pts), self.index.frame_at(min(self.index.duration, self.index.seconds(raw_end) + pad_after))) if pad_after > 0 else raw_end
            end = min(len(self.index.pts), max(start + 1, end))
            spans = [("encode", start, end)]
            extra_job_fields: dict = {}
            video_codec = "hevc" if codec.startswith("hevc") else ("h264" if codec.startswith("h264") else codec)
            if codec == "stream-copy":
                aligned = preview_stream_copy_range(self.index, start, end)
                spans = [("copy", aligned["actual_start_frame"], aligned["actual_end_frame"])]
                video_codec = self.index.video.get("codec_name", "copy")
                extra_job_fields = {
                    "actual_start_frame": aligned["actual_start_frame"],
                    "actual_end_frame": aligned["actual_end_frame"],
                    "start_offset_frames": aligned["start_offset_frames"],
                    "end_offset_frames": aligned["end_offset_frames"],
                    "start_offset_seconds": aligned["start_offset_seconds"],
                    "end_offset_seconds": aligned["end_offset_seconds"],
                }
            elif codec in {"mpeg2-smart", "hevc-smart"}:
                if codec == "mpeg2-smart":
                    from .mpeg2 import preview_smart_range
                else:
                    from .hevc import preview_smart_range

                body_start, body_stop = preview_smart_range(self.source, self.index, start, end)
                spans = [("encode", start, body_start), ("copy", body_start, body_stop),
                         ("encode", body_stop, end)]
                video_codec = "mpeg2video" if codec == "mpeg2-smart" else "hevc"
            jobs.append({
                **segment, **self.index.span(start, end), **extra_job_fields,
                "output": str(destination.resolve()), "codec": codec,
                "video_codec": video_codec, "video_stream": self.index.video["index"],
                "video_ranges": [
                    {"action": action, **self.index.span(first, stop)}
                    for action, first, stop in spans if first < stop
                ],
                "audio_tracks": [
                    {"source_stream": track["index"], "source_codec": track["codec_name"],
                     "codec": track["codec_name"] if (codec == "stream-copy" or audio_codec == "copy") else audio_codec,
                     "action": "copy" if (codec == "stream-copy" or audio_codec == "copy") else "encode"}
                    for track in audio_tracks
                ],
            })
        return jobs

    def auto_export(
        self, directory: Path, *, kinds: list[str], codec: str = "ffv1",
        clip_ids: list[str] | None = None,
        audio_streams: list[int] | None = None, audio_codec: str = "flac",
        filename_template: str | None = None, release_tag: str | None = "buguibgi",
        date: str | None = None, ocr_command: str | None = None, speech_model: Path | None = None,
        progress: Callable[[dict], None] | None = None, vision_backend: str = "auto", events: Progress | None = None,
        performance_references: Path | None = None, unit: str = "segment",
        audio_backend: str = "auto", ocr_backend: str = "auto", merge_references: bool = False,
        program_preset: str = "auto", generate_collages: bool = False,
        collage_grid: str = "4x4", collage_theme: str = "studio-dark", container: str = "auto",
        verify_decode: bool = False, face_library: Path | None = None,
    ) -> dict:
        if unit not in ("segment", "chapter"):
            raise MediaError(f"Unsupported export unit: {unit}")
        detections = self.analyze(
            ocr_command=ocr_command, speech_model=speech_model, vision_backend=vision_backend, events=events,
            performance_references=performance_references,
            audio_backend=audio_backend, ocr_backend=ocr_backend, merge_references=merge_references,
            program_preset=program_preset, face_library=face_library,
        )
        requested_ids = set(clip_ids or [])
        candidates = detections["candidates"]
        if unit == "chapter":
            parents = self._draft(candidates, detections["source_fingerprint"])
            candidates = [chapter for parent in parents["segments"] for chapter in parent.get("chapters", [])]
        selected = [candidate for candidate in candidates
                    if candidate["kind"] in kinds and (not requested_ids or candidate["id"] in requested_ids)]
        selected_ids = {candidate["id"] for candidate in selected}
        if requested_ids - selected_ids:
            raise MediaError("One or more requested clip IDs are missing.")
        if unit == "chapter":
            entries = selected
            unresolved = parents["unresolved_candidates"]
        else:
            draft = self._draft(selected, detections["source_fingerprint"])
            entries = draft["segments"]
            unresolved = draft["unresolved_candidates"]
        segments = []
        naming_issues = []
        for segment in entries:
            if segment["id"] not in selected_ids:
                continue
            if not (segment.get("title") or segment.get("filename_label")):
                naming_issues.append({"id": segment["id"], "issue": "missing_clip_name"})
            segments.append({**segment, "state": "automatically_selected"})
        prefix = infer_broadcast_prefix(self.source)
        if filename_template is None:
            name = normalize("NFC", self.source.stem).casefold()
            if "mnet plus" in name and "web-dl" in name:
                filename_template = MNET_TEMPLATE
        jobs = self._plan_segments(
            segments, directory, codec=codec, audio_streams=audio_streams, audio_codec=audio_codec,
            prefix=prefix, template=filename_template, date=date, release_tag=release_tag, container=container,
        )
        failures = []
        started = perf_counter()
        emit(events, "export", "started", total_jobs=len(jobs), unresolved_candidates=unresolved,
             naming_issues=naming_issues)
        outputs = self._export_jobs(
            jobs, audio_codec=audio_codec, progress=progress, failures=failures, events=events,
            generate_collages=generate_collages, collage_grid=collage_grid, collage_theme=collage_theme,
            verify_decode=verify_decode,
        )
        export_seconds = round(perf_counter() - started, 3)
        emit(events, "export", "finished", elapsed_seconds=export_seconds, outputs=len(outputs), failures=len(failures))
        return {
            "schema": "autocut.auto-export.v1", "detections": str(self.workspace / "detections.json"),
            "vision": detections.get("vision"),
            **({"audio_backend": detections["audio_backend"]} if "audio_backend" in detections else {}),
            **({"ocr_backend": detections["ocr_backend"]} if "ocr_backend" in detections else {}),
            **({"reference_matches": detections["reference_matches"]} if "reference_matches" in detections else {}),
            "analysis_seconds": detections.get("analysis_seconds"), "export_seconds": export_seconds,
            "requested_kinds": list(dict.fromkeys(kinds)),
            "kinds_without_candidates": sorted(set(kinds) - {item["kind"] for item in selected}),
            "unsupported_kinds": sorted(set(kinds) - set(detections["supported_kinds"]))
            if "supported_kinds" in detections else [],
            "unresolved_candidates": unresolved,
            "naming_issues": naming_issues,
            "failed_jobs": failures, "outputs": outputs,
        }

    def export(
        self, timeline: dict, directory: Path, *, kinds: list[str],
        clip_ids: list[str] | None = None, codec: str = "ffv1", unit: str = "segment",
        audio_streams: list[int] | None = None, audio_codec: str = "flac",
        filename_template: str | None = None, release_tag: str | None = None,
        date: str | None = None,
        progress: Callable[[dict], None] | None = None,
        events: Progress | None = None,
        generate_collages: bool = False, collage_grid: str = "4x4", collage_theme: str = "studio-dark",
        container: str = "auto", verify_decode: bool = False,
    ) -> dict:
        plan = self.plan(
            timeline, directory, kinds=kinds, clip_ids=clip_ids, codec=codec,
            unit=unit, audio_streams=audio_streams, audio_codec=audio_codec,
            filename_template=filename_template, release_tag=release_tag, date=date, container=container,
        )
        return {
            "schema": "autocut.exports.v1",
            "outputs": self._export_jobs(
                plan["jobs"], audio_codec=audio_codec, progress=progress, events=events,
                generate_collages=generate_collages, collage_grid=collage_grid, collage_theme=collage_theme,
                verify_decode=verify_decode, emit_ffmpeg_progress=True,
            ),
        }

    def _export_jobs(
        self, jobs: list[dict], *, audio_codec: str, progress: Callable[[dict], None] | None,
        failures: list[dict] | None = None, events: Progress | None = None,
        generate_collages: bool = False, collage_grid: str = "4x4", collage_theme: str = "studio-dark",
        verify_decode: bool = False, emit_ffmpeg_progress: bool = False,
    ) -> list[dict]:
        outputs = []
        total_jobs = max(1, len(jobs))
        for number, segment in enumerate(jobs, 1):
            details = {key: segment[key] for key in ("kind", "output", "start_frame", "end_frame")}
            emit(events, "export_clip", "started", clip_id=segment["id"], job=number, **details)
            if progress:
                progress(segment)
            try:
                has_meta = any(
                    segment.get(k) for k in ("artist", "title", "award", "event", "notes", "roles", "custom_metadata")
                )

                def _emit_ffmpeg_progress(info: dict, _cid: str = segment["id"], _num: int = number) -> None:
                    clip_pct = float(info.get("percent") or 0.0)
                    overall_pct = round(100.0 * ((_num - 1) + clip_pct / 100.0) / total_jobs, 1)
                    emit(
                        events, "export_progress", "running",
                        clip_id=_cid, job=_num, total_jobs=total_jobs,
                        percent=overall_pct, clip_percent=clip_pct,
                        speed=info.get("speed") or "", eta_seconds=info.get("eta_seconds"),
                        frame=info.get("frame"),
                    )

                item = self.cut(
                    segment["start_frame"], segment["end_frame"], Path(segment["output"]), codec=segment["codec"],
                    audio_streams=[track["source_stream"] for track in segment["audio_tracks"]],
                    audio_codec=audio_codec,
                    metadata=segment if has_meta else None,
                    chapters=segment.get("chapters"),
                    progress=_emit_ffmpeg_progress if (events is not None and emit_ffmpeg_progress) else None,
                    verify_decode=verify_decode,
                )
            except (MediaError, OSError, subprocess.CalledProcessError) as exc:
                if failures is None:
                    raise
                failures.append({
                    "id": segment["id"], "kind": segment["kind"], "output": segment["output"],
                    "start_frame": segment["start_frame"], "end_frame": segment["end_frame"], "error": str(exc),
                })
                emit(events, "export_clip", "failed", clip_id=segment["id"], job=number, error=str(exc))
                continue
            record = {"id": segment["id"], "kind": segment["kind"], **item}
            if generate_collages:
                from .collage import CollageOptions, generate_collage, parse_grid

                cols, rows = parse_grid(collage_grid)
                collage_path = Path(segment["output"]).with_suffix(".collage.jpg")
                try:
                    collage_info = generate_collage(
                        Path(segment["output"]),
                        collage_path,
                        CollageOptions(
                            cols=cols, rows=rows, theme=collage_theme,
                            title=segment.get("filename_label") or segment.get("title"),
                            artist=segment.get("artist"),
                        ),
                    )
                    record["collage"] = collage_info["output"]
                except Exception as exc:
                    record["collage_error"] = str(exc)
            outputs.append(record)
            if segment.get("source_ends_during_clip") and segment["end_frame"] == len(self.index.pts):
                outputs[-1]["source_ends_during_clip"] = True
            emit(events, "export_clip", "finished", clip_id=segment["id"], job=number,
                 decoded_frames=item.get("decoded_frames"),
                 collage=record.get("collage"),
                 source_ends_during_clip=outputs[-1].get("source_ends_during_clip", False), **details)
        return outputs

    def merge_export(
        self, timeline: dict, directory: Path, *,
        clip_ids: list[str] | None = None, kinds: list[str] | None = None,
        label: str = "MC Cut", codec: str = "hevc-smart",
        audio_streams: list[int] | None = None, audio_codec: str = "copy",
        filename_template: str | None = None, release_tag: str | None = None,
        date: str | None = None, container: str = "auto",
        events: Progress | None = None,
        generate_collages: bool = False, collage_grid: str = "4x4", collage_theme: str = "studio-dark",
        verify_decode: bool = False,
    ) -> dict:
        """Cut multiple non-contiguous segments and concatenate them losslessly into one file with chapters."""
        validated = self._validated_timeline(timeline)
        requested_ids = set(clip_ids or [])
        requested_kinds = {k.lower() for k in (kinds or []) if k}
        candidates = []
        for item in validated["segments"]:
            if requested_ids and item["id"] not in requested_ids:
                continue
            if requested_kinds and str(item.get("kind", "")).lower() not in requested_kinds:
                continue
            candidates.append(item)
        if not candidates:
            raise MediaError("No matching segments were found to merge.")
        candidates.sort(key=lambda item: item["start_frame"])

        audio_encoder(audio_codec)
        audio_tracks = select_audio_tracks(self.index, audio_streams)
        audio_ids = [track["index"] for track in audio_tracks]
        audio_label = (
            (audio_tracks[0].get("codec_name") or "copy") if (audio_codec == "copy" and audio_tracks)
            else (audio_codec if audio_tracks else None)
        )

        distinct_kinds = {str(c.get("kind") or "stage") for c in candidates}
        merged_kind = next(iter(distinct_kinds)) if len(distinct_kinds) == 1 else "merged"
        clean_label = (label or "Merged Cut").strip() or "Merged Cut"
        stub = {
            "id": f"merged-{merged_kind}",
            "kind": merged_kind,
            "title": clean_label,
            "filename_label": clean_label,
            "event": candidates[0].get("event"),
            "start_frame": candidates[0]["start_frame"],
            "end_frame": candidates[-1]["end_frame"],
            "start_seconds": 0.0,
            "end_seconds": sum(max(0.0, c["end_seconds"] - c["start_seconds"]) for c in candidates),
        }
        directory.mkdir(parents=True, exist_ok=True)
        base_name = render_filename(
            self.source, stub, self.index.video, codec, audio_label,
            prefix=validated.get("broadcast_prefix"), template=filename_template,
            date=date, release_tag=release_tag, container=container,
        )
        destination = directory / base_name
        if destination.exists():
            stem, ext_dot = destination.stem, destination.suffix
            suffix_num = 2
            while (directory / f"{stem}-{suffix_num}{ext_dot}").exists():
                suffix_num += 1
            destination = directory / f"{stem}-{suffix_num}{ext_dot}"

        ext = destination.suffix.lower()
        part_ext = ".mkv" if codec in {"hevc-smart", "mpeg2-smart", "ffv1"} else ext
        mux_flags = ["-movflags", "+faststart"] if ext in {".mp4", ".mov"} else []

        with tempfile.TemporaryDirectory(prefix=".autocut-merge-", dir=directory) as folder:
            temp = Path(folder)
            part_paths: list[Path] = []
            chapters: list[dict] = []
            cursor_sec = 0.0
            total_frames = 0
            effective_codec = codec
            resolved_spans: list[tuple[dict, int, int]] = []
            for seg in candidates:
                pad_b = max(0.0, float(seg.get("pad_before_seconds") or 0.0))
                pad_a = max(0.0, float(seg.get("pad_after_seconds") or 0.0))
                sf = max(0, self.index.frame_at(max(0.0, self.index.seconds(seg["start_frame"]) - pad_b))) if pad_b > 0 else seg["start_frame"]
                ef = min(len(self.index.pts), self.index.frame_at(min(self.index.duration, self.index.seconds(seg["end_frame"]) + pad_a))) if pad_a > 0 else seg["end_frame"]
                ef = min(len(self.index.pts), max(sf + 1, ef))
                resolved_spans.append((seg, sf, ef))
            if effective_codec == "hevc-smart":
                from .hevc import preview_smart_range

                for _, sf, ef in resolved_spans:
                    try:
                        preview_smart_range(self.source, self.index, sf, ef)
                    except MediaError:
                        field_order = self.index.video.get("field_order", "unknown")
                        interlaced = field_order in {"tt", "bb", "tb", "bt"}
                        hevc_hw = None if interlaced else select_best_hardware_encoder("hevc")
                        h264_hw = None if interlaced else select_best_hardware_encoder("h264")
                        effective_codec = "hevc-hw" if hevc_hw else ("h264-hw" if h264_hw else "h264")
                        break

            total_parts = max(1, len(resolved_spans))
            for idx, (seg, sf, ef) in enumerate(resolved_spans, 1):
                part_path = temp / f"part-{idx:03d}{part_ext}"

                def _emit_part_progress(info: dict, _idx: int = idx, _cid: str = seg["id"]) -> None:
                    p_pct = float(info.get("percent") or 0.0)
                    overall = round(100.0 * ((_idx - 1) + p_pct / 100.0) / total_parts, 1)
                    emit(
                        events, "export_progress", "running",
                        clip_id=_cid, job=_idx, total_jobs=total_parts,
                        percent=overall, clip_percent=p_pct,
                        speed=info.get("speed") or "", eta_seconds=info.get("eta_seconds"),
                        frame=info.get("frame"),
                    )

                item_res = self.cut(
                    sf, ef, part_path,
                    codec=effective_codec, audio_streams=audio_ids, audio_codec=audio_codec,
                    progress=_emit_part_progress if events is not None else None,
                    verify_decode=verify_decode,
                )
                total_frames += int(item_res.get("decoded_frames") or (ef - sf))
                probed = ffprobe("-show_format", str(part_path))
                part_dur = float(probed.get("format", {}).get("duration") or max(0.01, seg["end_seconds"] - seg["start_seconds"]))
                ch_title = seg.get("title") or seg.get("artist") or seg["id"]
                chapters.append({
                    "id": seg["id"],
                    "title": ch_title,
                    "start_seconds": round(cursor_sec, 6),
                    "end_seconds": round(cursor_sec + part_dur, 6),
                })
                cursor_sec += part_dur
                part_paths.append(part_path)

            concat_list = temp / "concat.txt"
            concat_lines = [
                f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
                for p in part_paths
            ]
            concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

            meta_path = temp / "ffmetadata.txt"
            meta_stub = {**stub, "end_seconds": cursor_sec}
            meta_path.write_text(build_ffmetadata(meta_stub, chapters=chapters), encoding="utf-8")

            merged_tmp = temp / f"merged{ext}"
            ffmpeg(
                "-f", "concat", "-safe", "0", "-i", str(concat_list), "-i", str(meta_path),
                "-map", "0", "-c", "copy", "-map_metadata", "1", "-map_chapters", "1",
                *mux_flags, "-fflags", "+genpts", "-avoid_negative_ts", "make_zero",
                "-max_muxing_queue_size", "4096", str(merged_tmp),
                strict=False,
            )
            check = ffprobe("-show_streams", "-show_format", str(merged_tmp))
            if not any(s.get("codec_type") == "video" for s in check.get("streams", [])):
                raise MediaError("Merged output has no readable video stream.")
            if source_identity(self.source) != self.index.media:
                raise MediaError("Source changed during merge export.")
            publish_file(merged_tmp, destination)

        collage_path_str: str | None = None
        if generate_collages:
            from .collage import CollageOptions, generate_collage, parse_grid

            cols, rows = parse_grid(collage_grid)
            c_path = destination.with_suffix(".collage.jpg")
            try:
                c_info = generate_collage(
                    destination, c_path,
                    CollageOptions(cols=cols, rows=rows, theme=collage_theme, title=clean_label),
                )
                collage_path_str = c_info["output"]
            except Exception:
                pass

        return {
            "schema": "autocut.merge-export.v1",
            "output": str(destination.resolve()),
            "merged_count": len(candidates),
            "clip_ids": [s["id"] for s in candidates],
            "decoded_frames": total_frames,
            "duration_seconds": round(cursor_sec, 3),
            "chapters": chapters,
            **({"collage": collage_path_str} if collage_path_str else {}),
        }
