from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from .media import AUDIO_CODECS, MediaError, active_hardware_decoder_label, list_verified_hardware_encoders, prepare_toolchain
from .naming import MNET_TEMPLATE, SUPPORTED_CONTAINERS
from .progress import Progress, emit
from .service import CODECS, PROGRAM_PRESET_NAMES, LocalBackend

AUDIO_BACKENDS = ("auto", "apple", "yamnet")
OCR_BACKENDS = ("auto", "apple", "portable")
BACKENDS = ("auto", "cpu", "coreml", "cuda", "legacy")
COLLAGE_THEMES = ("studio-dark", "studio-light", "cinema")


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(prog="python3 -m autocut")
    command.add_argument("--work", type=Path, help="Per-source index and analysis folder")
    command.add_argument("--video-stream", type=int, help="Global stream index from FFprobe")
    actions = command.add_subparsers(dest="action", required=True)
    actions.add_parser("presets", help="List supported program presets, codecs, and collage themes")
    rx_list = actions.add_parser("recordx-list", help="List Record X recordings safe for live cutting")
    rx_list.add_argument("--server", default="http://127.0.0.1:8765")
    rx_list.add_argument("--token")
    rx_sync = actions.add_parser("recordx-sync", help="Incrementally mirror a Record X recording locally")
    rx_sync.add_argument("job_id")
    rx_sync.add_argument("destination", type=Path)
    rx_sync.add_argument("--server", default="http://127.0.0.1:8765")
    rx_sync.add_argument("--node")
    rx_sync.add_argument("--token")
    rx_watch = actions.add_parser("recordx-watch", help="Continuously mirror a live Record X recording")
    rx_watch.add_argument("job_id")
    rx_watch.add_argument("destination", type=Path)
    rx_watch.add_argument("--server", default="http://127.0.0.1:8765")
    rx_watch.add_argument("--node")
    rx_watch.add_argument("--interval", type=float, default=20.0)
    rx_watch.add_argument("--token")
    rx_watch.add_argument("--max-cycles", type=int, default=0)
    bml_cmd = actions.add_parser("bml-inspect", help="Inspect ISDB-T BML, EIT, Stream Event, and caption cues")
    bml_cmd.add_argument("source", type=Path)
    bml_cmd.add_argument("--max-bytes", type=int, default=0)
    for name in (
        "inspect", "analyze", "draft", "preview", "review", "cut", "plan", "export", "merge-export", "auto", "reference",
        "waveform", "filmstrip", "frame-at", "collage", "export-metadata", "reconcile-setlist", "export-dataset",
    ):
        actions.add_parser(name).add_argument("source", type=Path)
    reference = actions.choices["reference"]
    reference.add_argument("manifest", type=Path)
    reference.add_argument("directory", type=Path, help="New folder for the audio and reference manifest")
    reference.add_argument("--clip", required=True, help="Reviewed stage ID")
    for name in ("analyze", "auto"):
        action = actions.choices[name]
        ocr = action.add_mutually_exclusive_group()
        ocr.add_argument("--ocr-command", help="External JSONL OCR executable")
        ocr.add_argument("--ocr-backend", choices=OCR_BACKENDS, default="auto", help="Title and winner OCR engine")
        action.add_argument("--speech-model", type=Path, help="Local multilingual whisper.cpp model for award speech")
        action.add_argument("--vision-backend", choices=BACKENDS, default="auto")
        action.add_argument("--audio-backend", choices=AUDIO_BACKENDS, default="auto", help="Audio classifier backend")
        action.add_argument("--program-preset", choices=PROGRAM_PRESET_NAMES, default="auto",
                            help="Explicit programme archetype or broadcaster profile")
        action.add_argument("--progress-jsonl", type=Path, help="Write live events to a new JSON Lines file")
        action.add_argument("--performance-references", type=Path, help="Align known performances from a local JSON manifest")
        action.add_argument("--merge-references", action="store_true", help="Run programme recognition alongside audio references")
        action.add_argument("--face-library", type=Path, help="Optional local FaceLibrary SQLite database for automatic artist/member matching")
    actions.choices["draft"].add_argument("--manual", action="store_true", help="Start with an unclassified source")
    actions.choices["review"].add_argument("segments", type=Path, help="JSON array of confirmed ranges")
    actions.choices["review"].add_argument("--broadcast-prefix", help="Broadcast date, channel and show for filenames")
    preview = actions.choices["preview"]
    preview.add_argument("frame", type=int, help="Zero-based source display frame")
    preview.add_argument("--width", type=int, default=960, help="Maximum preview width in pixels")
    preview.add_argument("--keep-fields", action="store_true", help="Keep interlaced fields in the preview")
    waveform = actions.choices["waveform"]
    waveform.add_argument("--bins", type=int, default=1200)
    filmstrip = actions.choices["filmstrip"]
    filmstrip.add_argument("--count", type=int, default=24)
    filmstrip.add_argument("--width", type=int, default=240)
    frame_at = actions.choices["frame-at"]
    frame_at.add_argument("seconds", type=float)
    collage = actions.choices["collage"]
    collage.add_argument("destination", type=Path)
    collage.add_argument("--grid", default="4x4")
    collage.add_argument("--tile-width", type=int, default=480)
    collage.add_argument("--theme", choices=tuple(COLLAGE_THEMES), default="studio-dark")
    collage.add_argument("--title")
    collage.add_argument("--artist")
    collage.add_argument("--subtitle")
    collage.add_argument("--no-timestamps", action="store_true")
    collage.add_argument("--no-header", action="store_true")
    exp_meta = actions.choices["export-metadata"]
    exp_meta.add_argument("manifest", type=Path)
    exp_meta.add_argument("destination", type=Path)
    exp_meta.add_argument("--format", choices=("csv", "chapters-xml", "xml", "edl"), default="csv")
    reconcile = actions.choices["reconcile-setlist"]
    reconcile.add_argument("manifest", type=Path)
    reconcile.add_argument("setlist", type=Path)
    dataset = actions.choices["export-dataset"]
    dataset.add_argument("manifest", type=Path)
    dataset.add_argument("directory", type=Path)
    dataset.add_argument("--samples-per-segment", type=int, default=5)
    cut = actions.choices["cut"]
    cut.add_argument("destination", type=Path)
    cut.add_argument("--start-frame", required=True, type=int)
    cut.add_argument("--end-frame", required=True, type=int, help="First excluded frame")
    cut.add_argument("--codec", choices=CODECS, default="ffv1")
    for name in ("plan", "export", "merge-export", "auto"):
        action = actions.choices[name]
        if name != "auto":
            action.add_argument("manifest", type=Path)
        if name != "merge-export":
            action.add_argument("--unit", choices=("segment", "chapter"), default="segment")
        else:
            action.add_argument("--label", default="MC Cut", help="Output clip title for merged output")
        action.add_argument("directory", type=Path)
        action.add_argument("--kind", action="append", required=(name != "merge-export"))
        action.add_argument("--clip", action="append", help="Only the listed segment IDs")
        action.add_argument("--codec", choices=CODECS, default="ffv1")
        action.add_argument("--container", choices=SUPPORTED_CONTAINERS, default="auto",
                            help="Output container extension (auto matches source file)")
        naming = action.add_mutually_exclusive_group()
        naming.add_argument("--filename-template", help="Filename template without the container extension")
        naming.add_argument("--mnet-plus-name", action="store_true", help="Use the Mnet Plus WEB-DL naming template")
        action.add_argument("--date", help="Override the release date (YYMMDD)")
        action.add_argument("--release-tag", default="buguibgi" if name == "auto" else None)
        if name in ("export", "merge-export", "auto"):
            action.add_argument("--collage", action="store_true", help="Auto-generate thumbnail collage per exported clip")
            action.add_argument("--collage-grid", default="4x4")
            action.add_argument("--collage-theme", choices=tuple(COLLAGE_THEMES), default="studio-dark")
    for name in ("export", "merge-export"):
        actions.choices[name].add_argument("--progress-jsonl", type=Path, help="Write live events to a new JSON Lines file")
    for name in ("cut", "export", "merge-export", "auto"):
        actions.choices[name].add_argument("--verify-decode", action="store_true",
                                           help="Force full pixel-by-pixel decode validation after export")
    for name in ("cut", "plan", "export", "merge-export", "auto"):
        action = actions.choices[name]
        action.add_argument("--audio-codec", choices=AUDIO_CODECS, default="flac")
        audio = action.add_mutually_exclusive_group()
        audio.add_argument("--audio-stream", type=int, action="append",
                           help="FFprobe stream index. Repeat to choose multiple audio tracks.")
        audio.add_argument("--no-audio", action="store_true")
    return command


def report_progress(segment: dict) -> None:
    print(f"Exporting {segment['id']} — {Path(segment['output']).name}", file=sys.stderr)


def run(args: argparse.Namespace, events: Progress | None = None) -> dict:
    if args.action == "recordx-list":
        from .recordx_bridge import list_live_jobs

        return list_live_jobs(args.server, token=args.token)
    if args.action == "recordx-sync":
        from .recordx_bridge import sync_live_snapshot

        return sync_live_snapshot(args.server, args.job_id, args.destination, node=args.node, token=args.token)
    if args.action == "recordx-watch":
        from .recordx_bridge import watch_live_snapshot

        return watch_live_snapshot(
            args.server, args.job_id, args.destination,
            node=args.node, token=args.token, interval=args.interval, max_cycles=args.max_cycles,
        )
    if args.action == "bml-inspect":
        from .bml import inspect_ts_bml

        return inspect_ts_bml(args.source, max_bytes=args.max_bytes)
    if args.action == "presets":
        return {
            "schema": "autocut.presets.v1",
            "program_presets": list(PROGRAM_PRESET_NAMES),
            "ui_program_presets": ["auto", "generic"],
            "all_program_presets": list(PROGRAM_PRESET_NAMES),
            "codecs": list(CODECS),
            "hardware_encoders": list_verified_hardware_encoders(),
            "gpu_label": active_hardware_decoder_label(),
            "containers": list(SUPPORTED_CONTAINERS),
            "audio_codecs": list(AUDIO_CODECS),
            "collage_themes": list(COLLAGE_THEMES),
            "vision_backends": list(BACKENDS),
            "audio_backends": list(AUDIO_BACKENDS),
            "ocr_backends": list(OCR_BACKENDS),
        }
    if args.work is None:
        raise MediaError("--work is required for media commands.")
    prepare_toolchain()
    backend = LocalBackend(args.source, args.work, video_stream=args.video_stream)
    if args.action == "inspect":
        return backend.inspect()
    if args.action == "waveform":
        return backend.waveform(bins=args.bins)
    if args.action == "filmstrip":
        return backend.filmstrip(count=args.count, width=args.width)
    if args.action == "frame-at":
        return backend.frame_at(args.seconds)
    if args.action == "collage":
        return backend.collage(
            args.destination, grid=args.grid, tile_width=args.tile_width, theme=args.theme,
            title=args.title, artist=args.artist, subtitle=args.subtitle,
            show_timestamps=not args.no_timestamps, show_header=not args.no_header,
        )
    if args.action == "preview":
        return backend.preview(args.frame, width=args.width, deinterlace=not args.keep_fields)
    emit(events, "index", "started", percent=2.0)
    idx = backend.ensure_index(progress=events)
    emit(events, "index", "finished", percent=15.0, frame_count=len(idx.pts), duration_seconds=idx.duration)
    if args.action == "export-metadata":
        return backend.export_metadata(
            json.loads(args.manifest.read_text(encoding="utf-8-sig")), args.destination, fmt=args.format,
        )
    if args.action == "reconcile-setlist":
        return backend.reconcile_setlist(
            json.loads(args.manifest.read_text(encoding="utf-8-sig")), args.setlist,
        )
    if args.action == "export-dataset":
        return backend.export_dataset(
            json.loads(args.manifest.read_text(encoding="utf-8-sig")), args.directory,
            samples_per_segment=args.samples_per_segment,
        )
    if args.action == "analyze":
        return backend.analyze(ocr_command=args.ocr_command, speech_model=args.speech_model,
                               vision_backend=args.vision_backend, events=events,
                               performance_references=args.performance_references, audio_backend=args.audio_backend,
                               ocr_backend=args.ocr_backend, merge_references=args.merge_references,
                               program_preset=args.program_preset, face_library=args.face_library)
    if args.action == "draft":
        return backend.draft(manual=args.manual)
    if args.action == "review":
        return backend.review(
            json.loads(args.segments.read_text(encoding="utf-8-sig")), broadcast_prefix=args.broadcast_prefix,
        )
    if args.action == "reference":
        return backend.save_performance_reference(
            json.loads(args.manifest.read_text(encoding="utf-8-sig")), args.clip, args.directory,
        )
    audio_streams = [] if args.no_audio else args.audio_stream
    verify_decode = bool(getattr(args, "verify_decode", False))
    if args.action == "cut":
        return backend.cut(
            args.start_frame, args.end_frame, args.destination, codec=args.codec, audio_streams=audio_streams,
            audio_codec=args.audio_codec, verify_decode=verify_decode,
        )
    options = {
        "kinds": args.kind, "audio_streams": audio_streams, "audio_codec": args.audio_codec,
        "filename_template": MNET_TEMPLATE if args.mnet_plus_name else args.filename_template,
        "date": args.date, "release_tag": args.release_tag, "container": args.container,
    }
    if args.action == "auto":
        return backend.auto_export(
            args.directory, **options, codec=args.codec, clip_ids=args.clip, ocr_command=args.ocr_command,
            speech_model=args.speech_model, progress=report_progress, vision_backend=args.vision_backend, events=events,
            performance_references=args.performance_references, unit=args.unit,
            audio_backend=args.audio_backend, ocr_backend=args.ocr_backend, merge_references=args.merge_references,
            program_preset=args.program_preset, generate_collages=args.collage,
            collage_grid=args.collage_grid, collage_theme=args.collage_theme,
            verify_decode=verify_decode, face_library=args.face_library,
        )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if args.action == "plan":
        return backend.plan(
            manifest, args.directory, **options, clip_ids=args.clip, codec=args.codec, unit=args.unit,
        )
    if args.action == "merge-export":
        return backend.merge_export(
            manifest, args.directory, clip_ids=args.clip, kinds=args.kind, label=args.label,
            codec=args.codec, audio_streams=audio_streams, audio_codec=args.audio_codec,
            filename_template=options["filename_template"], release_tag=options["release_tag"],
            date=options["date"], container=options["container"], events=events,
            generate_collages=args.collage, collage_grid=args.collage_grid, collage_theme=args.collage_theme,
            verify_decode=verify_decode,
        )
    return backend.export(
        manifest, args.directory, **options, clip_ids=args.clip, codec=args.codec, unit=args.unit,
        progress=report_progress, events=events, generate_collages=args.collage,
        collage_grid=args.collage_grid, collage_theme=args.collage_theme,
        verify_decode=verify_decode,
    )


def main() -> int:
    try:
        args = parser().parse_args()
        path = getattr(args, "progress_jsonl", None)
        if path is None:
            result = run(args)
        else:
            with path.open("x", encoding="utf-8", buffering=1) as stream:
                started = perf_counter()

                def events(event: dict) -> None:
                    row = {**event, "run_seconds": round(perf_counter() - started, 3)}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

                try:
                    result = run(args, events)
                except Exception as exc:
                    emit(events, "run", "failed", error=str(exc))
                    raise
                emit(events, "run", "finished", failed_jobs=len(result.get("failed_jobs", [])))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, MediaError, subprocess.CalledProcessError) as exc:
        print(f"AutoCut: {exc}", file=sys.stderr)
        return 1
    return int(bool(result.get("failed_jobs")))


if __name__ == "__main__":
    sys.exit(main())
