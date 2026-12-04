"""Local media API shared by the CLI and desktop clients."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from time import perf_counter
from typing import Callable
from unicodedata import normalize

from .media import FrameIndex, MediaError, audio_encoder, export_exact, fingerprint, load_index
from .media import read_frame_png, select_audio_tracks, source_identity, write_json
from .naming import MNET_TEMPLATE, broadcast_prefix as infer_broadcast_prefix, render_filename
from .ocr import OCR
from .progress import Progress, emit

CODECS = ("ffv1", "h264", "hevc-videotoolbox", "mpeg2-smart", "hevc-smart")


class LocalBackend:
    def __init__(
        self, source: Path, workspace: Path, *, video_stream: int | None = None,
    ) -> None:
        self.source = source.resolve(strict=True)
        self.workspace = workspace.resolve()
        self.index: FrameIndex = load_index(self.source, self.workspace / "index.json", video_stream)

    def inspect(self) -> dict:
        index = self.index
        return {
            "schema": "autocut.inspect.v1", "source": index.media,
            "source_fingerprint": fingerprint(self.source),
            "video": index.video, "audio": index.audio,
            "frame_count": len(index.pts), "duration": index.duration,
            "first_pts": index.pts[0], "end_pts": index.end_pts,
            "keyframes": len(index.keyframes), "time_base": str(index.time_base),
        }

    def analyze(
        self, *, ocr_command: str | None = None, speech_model: Path | None = None,
        vision_backend: str = "auto", events: Progress | None = None, performance_references: Path | None = None,
        audio_backend: str = "auto", ocr_backend: str = "auto", merge_references: bool = False,
    ) -> dict:
        if merge_references and performance_references is None:
            raise MediaError("Combining reference and programme recognition requires a reference manifest.")
        started = perf_counter()
        name = normalize("NFC", self.source.stem).casefold()
        inkigayo = "인기가요" in name or "inkigayo" in name
        detector = "inkigayo" if inkigayo else "music-bank"
        if performance_references and not merge_references:
            detector = "audio-reference"
        emit(events, "analysis", "started", detector=detector,
             duration_seconds=self.index.duration, frame_count=len(self.index.pts), merge_references=merge_references)
        references = None
        if performance_references:
            from .performance import analyze_performances

            references = analyze_performances(self.source, self.index, performance_references, events)
        if references is None or merge_references:
            ocr = OCR(self.workspace, ocr_backend, ocr_command)
            result = self._analyze_broadcast(inkigayo, ocr, speech_model, vision_backend, audio_backend, events)
            result["ocr_backend"] = ocr.backend
            if references is not None:
                from .performance import merge_performance_references

                result = merge_performance_references(self.index, result, references)
                emit(events, "reference_integration", "finished", references=result["reference_matches"])
        else:
            result = references
        result["analysis_seconds"] = round(perf_counter() - started, 3)
        result["source_fingerprint"] = fingerprint(self.source)
        result["video_stream"] = self.index.video["index"]
        write_json(self.workspace / "detections.json", result)
        emit(events, "analysis", "finished", elapsed_seconds=result["analysis_seconds"],
             detections=str(self.workspace / "detections.json"),
             candidates=[{key: item.get(key) for key in (
                 "id", "kind", "title", "artist", "suggested_start_frame", "suggested_end_frame",
                 "source_ends_during_clip", "chapters", "related_stage_id", "performance_reference_id",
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
        png = read_frame_png(self.source, self.index, frame, width=width, deinterlace=deinterlace)
        return {
            "schema": "autocut.frame-preview.v1", "video_stream": self.index.video["index"],
            "frame": frame, "pts": self.index.timestamp(frame), "time_base": str(self.index.time_base),
            "seconds": round(self.index.seconds(frame), 6), "mime_type": "image/png",
            "image_base64": base64.b64encode(png).decode("ascii"),
        }

    def draft(self, *, manual: bool = False) -> dict:
        """Place usable detections on a continuous timeline for manual review."""
        if manual:
            return self._draft([], fingerprint(self.source))
        path = self.workspace / "detections.json"
        if not path.is_file():
            raise MediaError("Analyze the source before creating a review draft.")
        detections = json.loads(path.read_text(encoding="utf-8"))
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
                    **{key: candidate[key] for key in ("artist", "filename_label", "source_ends_during_clip", "chapters",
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
    ) -> dict:
        if codec in {"mpeg2-smart", "hevc-smart"}:
            if codec == "mpeg2-smart":
                from .mpeg2 import export_smart
            else:
                from .hevc import export_smart

            return export_smart(
                self.source, self.index, start, end, destination, audio_streams=audio_streams,
                audio_codec=audio_codec,
            )
        return export_exact(
            self.source, self.index, start, end, destination, codec=codec, audio_streams=audio_streams,
            audio_codec=audio_codec,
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
        date: str | None = None,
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
            release_tag=release_tag,
        )
        return {"schema": "autocut.export-plan.v1", "jobs": jobs}

    def _plan_segments(
        self, segments: list[dict], directory: Path, *, codec: str, audio_streams: list[int] | None,
        audio_codec: str, prefix: str | None, template: str | None,
        date: str | None, release_tag: str | None,
    ) -> list[dict]:
        if codec not in CODECS:
            raise MediaError(f"Unsupported output codec: {codec}")
        audio_encoder(audio_codec)
        audio_tracks = select_audio_tracks(self.index, audio_streams)
        jobs = []
        names = set()
        existing = {normalize("NFC", item.name).casefold() for item in directory.iterdir()} if directory.exists() else set()
        for segment in segments:
            name = render_filename(
                self.source, segment, self.index.video, codec, audio_codec if audio_tracks else None,
                prefix=prefix, template=template, date=date, release_tag=release_tag,
            )
            destination = directory / name
            if name.casefold() in existing:
                raise MediaError(f"Output already exists: {destination}")
            if destination.name.casefold() in names:
                raise MediaError("Multiple segments would have the same output path.")
            names.add(destination.name.casefold())
            start, end = segment["start_frame"], segment["end_frame"]
            spans = [("encode", start, end)]
            video_codec = "hevc" if codec == "hevc-videotoolbox" else codec
            if codec in {"mpeg2-smart", "hevc-smart"}:
                if codec == "mpeg2-smart":
                    from .mpeg2 import preview_smart_range
                else:
                    from .hevc import preview_smart_range

                body_start, body_stop = preview_smart_range(self.source, self.index, start, end)
                spans = [("encode", start, body_start), ("copy", body_start, body_stop),
                         ("encode", body_stop, end)]
                video_codec = "mpeg2video" if codec == "mpeg2-smart" else "hevc"
            jobs.append({
                **segment, "output": str(destination.resolve()), "codec": codec,
                "video_codec": video_codec, "video_stream": self.index.video["index"],
                "video_ranges": [
                    {"action": action, **self.index.span(first, stop)}
                    for action, first, stop in spans if first < stop
                ],
                "audio_tracks": [
                    {"source_stream": track["index"], "source_codec": track["codec_name"],
                     "codec": audio_codec, "action": "encode"}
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
    ) -> dict:
        if unit not in ("segment", "chapter"):
            raise MediaError(f"Unsupported export unit: {unit}")
        detections = self.analyze(
            ocr_command=ocr_command, speech_model=speech_model, vision_backend=vision_backend, events=events,
            performance_references=performance_references,
            audio_backend=audio_backend, ocr_backend=ocr_backend, merge_references=merge_references,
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
            prefix=prefix, template=filename_template, date=date, release_tag=release_tag,
        )
        failures = []
        started = perf_counter()
        emit(events, "export", "started", total_jobs=len(jobs), unresolved_candidates=unresolved,
             naming_issues=naming_issues)
        outputs = self._export_jobs(jobs, audio_codec=audio_codec, progress=progress, failures=failures, events=events)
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
    ) -> dict:
        plan = self.plan(
            timeline, directory, kinds=kinds, clip_ids=clip_ids, codec=codec,
            unit=unit, audio_streams=audio_streams, audio_codec=audio_codec,
            filename_template=filename_template, release_tag=release_tag, date=date,
        )
        return {"schema": "autocut.exports.v1",
                "outputs": self._export_jobs(plan["jobs"], audio_codec=audio_codec, progress=progress)}

    def _export_jobs(
        self, jobs: list[dict], *, audio_codec: str, progress: Callable[[dict], None] | None,
        failures: list[dict] | None = None, events: Progress | None = None,
    ) -> list[dict]:
        outputs = []
        for number, segment in enumerate(jobs, 1):
            details = {key: segment[key] for key in ("kind", "output", "start_frame", "end_frame")}
            emit(events, "export_clip", "started", clip_id=segment["id"], job=number, **details)
            if progress:
                progress(segment)
            try:
                item = self.cut(
                    segment["start_frame"], segment["end_frame"], Path(segment["output"]), codec=segment["codec"],
                    audio_streams=[track["source_stream"] for track in segment["audio_tracks"]],
                    audio_codec=audio_codec,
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
            outputs.append({"id": segment["id"], "kind": segment["kind"], **item})
            if segment.get("source_ends_during_clip") and segment["end_frame"] == len(self.index.pts):
                outputs[-1]["source_ends_during_clip"] = True
            emit(events, "export_clip", "finished", clip_id=segment["id"], job=number,
                 decoded_frames=item.get("decoded_frames"),
                 source_ends_during_clip=outputs[-1].get("source_ends_during_clip", False), **details)
        return outputs
