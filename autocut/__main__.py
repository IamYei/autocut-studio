from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from .audio import AUDIO_BACKENDS
from .media import AUDIO_CODECS, MediaError, prepare_toolchain
from .naming import MNET_TEMPLATE
from .ocr import BACKENDS as OCR_BACKENDS
from .progress import Progress, emit
from .service import CODECS, LocalBackend
from .vision import BACKENDS


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(prog="python3 -m autocut")
    command.add_argument("--work", type=Path, required=True, help="Per-source index and analysis folder")
    command.add_argument("--video-stream", type=int, help="Global stream index from FFprobe")
    actions = command.add_subparsers(dest="action", required=True)
    for name in ("inspect", "analyze", "draft", "preview", "review", "cut", "plan", "export", "auto", "reference"):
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
        action.add_argument("--audio-backend", choices=AUDIO_BACKENDS, default="auto", help="Inkigayo audio classifier")
        action.add_argument("--progress-jsonl", type=Path, help="Write live events to a new JSON Lines file")
        action.add_argument("--performance-references", type=Path, help="Align known performances from a local JSON manifest")
        action.add_argument("--merge-references", action="store_true", help="Run programme recognition alongside audio references")
    actions.choices["draft"].add_argument("--manual", action="store_true", help="Start with an unclassified source")
    actions.choices["review"].add_argument("segments", type=Path, help="JSON array of confirmed ranges")
    actions.choices["review"].add_argument("--broadcast-prefix", help="Broadcast date, channel and show for filenames")
    preview = actions.choices["preview"]
    preview.add_argument("frame", type=int, help="Zero-based source display frame")
    preview.add_argument("--width", type=int, default=960, help="Maximum preview width in pixels")
    preview.add_argument("--keep-fields", action="store_true", help="Keep interlaced fields in the preview")
    cut = actions.choices["cut"]
    cut.add_argument("destination", type=Path)
    cut.add_argument("--start-frame", required=True, type=int)
    cut.add_argument("--end-frame", required=True, type=int, help="First excluded frame")
    cut.add_argument("--codec", choices=CODECS, default="ffv1")
    for name in ("plan", "export", "auto"):
        action = actions.choices[name]
        if name != "auto":
            action.add_argument("manifest", type=Path)
        action.add_argument("--unit", choices=("segment", "chapter"), default="segment")
        action.add_argument("directory", type=Path)
        action.add_argument("--kind", action="append", required=True)
        action.add_argument("--clip", action="append", help="Only the listed segment IDs")
        action.add_argument("--codec", choices=CODECS, default="ffv1")
        naming = action.add_mutually_exclusive_group()
        naming.add_argument("--filename-template", help="Filename template without the container extension")
        naming.add_argument("--mnet-plus-name", action="store_true", help="Use the Mnet Plus WEB-DL naming template")
        action.add_argument("--date", help="Override the release date (YYMMDD)")
        action.add_argument("--release-tag", default="buguibgi" if name == "auto" else None)
    for name in ("cut", "plan", "export", "auto"):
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
    prepare_toolchain()
    emit(events, "index", "started")
    backend = LocalBackend(args.source, args.work, video_stream=args.video_stream)
    emit(events, "index", "finished", frame_count=len(backend.index.pts), duration_seconds=backend.index.duration)
    if args.action == "inspect":
        return backend.inspect()
    if args.action == "analyze":
        return backend.analyze(ocr_command=args.ocr_command, speech_model=args.speech_model,
                               vision_backend=args.vision_backend, events=events,
                               performance_references=args.performance_references, audio_backend=args.audio_backend,
                               ocr_backend=args.ocr_backend, merge_references=args.merge_references)
    if args.action == "draft":
        return backend.draft(manual=args.manual)
    if args.action == "preview":
        return backend.preview(args.frame, width=args.width, deinterlace=not args.keep_fields)
    if args.action == "review":
        return backend.review(
            json.loads(args.segments.read_text(encoding="utf-8")), broadcast_prefix=args.broadcast_prefix,
        )
    if args.action == "reference":
        return backend.save_performance_reference(
            json.loads(args.manifest.read_text(encoding="utf-8")), args.clip, args.directory,
        )
    audio_streams = [] if args.no_audio else args.audio_stream
    if args.action == "cut":
        return backend.cut(
            args.start_frame, args.end_frame, args.destination, codec=args.codec, audio_streams=audio_streams,
            audio_codec=args.audio_codec,
        )
    options = {
        "kinds": args.kind, "audio_streams": audio_streams, "audio_codec": args.audio_codec,
        "filename_template": MNET_TEMPLATE if args.mnet_plus_name else args.filename_template,
        "date": args.date, "release_tag": args.release_tag,
    }
    if args.action == "auto":
        return backend.auto_export(
            args.directory, **options, codec=args.codec, clip_ids=args.clip, ocr_command=args.ocr_command,
            speech_model=args.speech_model, progress=report_progress, vision_backend=args.vision_backend, events=events,
            performance_references=args.performance_references, unit=args.unit,
            audio_backend=args.audio_backend, ocr_backend=args.ocr_backend, merge_references=args.merge_references,
        )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.action == "plan":
        return backend.plan(
            manifest, args.directory, **options, clip_ids=args.clip, codec=args.codec, unit=args.unit,
        )
    return backend.export(
        manifest, args.directory, **options, clip_ids=args.clip, codec=args.codec, unit=args.unit,
        progress=report_progress,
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
