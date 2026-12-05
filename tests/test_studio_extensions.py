from __future__ import annotations

import errno
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from autocut.collage import CollageOptions, generate_collage, parse_grid
from autocut.media import MediaError, export_stream_copy, ffmpeg, ffprobe, publish_file
from autocut.metadata_export import (
    build_ffmetadata,
    export_cmx3600_edl,
    export_mkv_chapters_xml,
    export_timeline_csv,
    parse_setlist_csv,
    reconcile_setlist,
)
from autocut.scene_model import SCENE_MODEL_PATH, FastSceneClassifier
from autocut.service import LocalBackend


def make_synthetic_show(path: Path, *, duration: float = 8.0, fps: int = 24) -> None:
    """Create a synthetic H.264 + AAC MKV with music/quiet structure and embedded frame clock."""
    ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate={fps}:duration={duration}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-c:v", "libx264", "-g", str(fps), "-pix_fmt", "yuv420p", "-preset", "ultrafast",
        "-c:a", "aac", "-b:a", "96k", "-y", str(path),
    )


class StudioExtensionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="autocut-ext-test-")
        cls.root = Path(cls._tmp.name)
        cls.source = cls.root / "261204 MAMA Awards 1080p.mkv"
        make_synthetic_show(cls.source, duration=6.0, fps=24)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_waveform_filmstrip_and_frame_at(self) -> None:
        work = self.root / "work-media"
        backend = LocalBackend(self.source, work)
        wf = backend.waveform(bins=64)
        self.assertEqual(wf["schema"], "autocut.waveform.v1")
        self.assertGreater(wf["bins"], 0)
        self.assertLessEqual(max(wf["peaks"]), 1.0)

        strip = backend.filmstrip(count=6, width=160)
        self.assertEqual(strip["schema"], "autocut.filmstrip.v1")
        self.assertEqual(len(strip["tiles"]), 6)
        for tile in strip["tiles"]:
            self.assertTrue(Path(tile["path"]).is_file())

        q = backend.frame_at(2.5)
        self.assertEqual(q["schema"], "autocut.frame-query.v1")
        self.assertEqual(q["frame"], 60)

    def test_collage_generator_themes_and_cjk_title(self) -> None:
        out_dark = self.root / "collage-dark.jpg"
        info = generate_collage(
            self.source,
            out_dark,
            CollageOptions(
                cols=3, rows=2, tile_width=320, theme="studio-dark",
                title="에스파 (aespa) - Supernova / 超级新星",
                artist="aespa",
            ),
        )
        self.assertEqual(info["schema"], "autocut.collage.v1")
        self.assertEqual(info["tiles"], 6)
        self.assertTrue(out_dark.is_file())
        with Image.open(out_dark) as img:
            self.assertEqual(img.size, (info["width"], info["height"]))

        out_light = self.root / "collage-light.png"
        info2 = generate_collage(
            self.source, out_light,
            CollageOptions(cols=2, rows=2, tile_width=240, theme="studio-light", show_header=False),
        )
        self.assertTrue(out_light.is_file())
        self.assertEqual(info2["grid"], "2x2")
        self.assertEqual(parse_grid("4×3"), (4, 3))

    def test_stream_copy_metadata_chapters_and_auto_collage(self) -> None:
        work = self.root / "work-export"
        backend = LocalBackend(self.source, work)
        frame_count = len(backend.index.pts)
        segments = [
            {"id": "intro-01", "kind": "unclassified", "start_frame": 0, "end_frame": 24},
            {
                "id": "stage-01",
                "kind": "stage",
                "artist": "IVE (아이브)",
                "title": "HEYA (해야)",
                "event": "2026 MAMA Awards",
                "award": "Song of the Year",
                "notes": "Main medley cut",
                "roles": [{"name": "IVE", "role": "performer"}],
                "custom_metadata": {"BROADCAST_FEED": "4K-MAIN"},
                "start_frame": 24,
                "end_frame": frame_count,
                "chapters": [
                    {"id": "ch-01", "kind": "song", "title": "Intro", "start_frame": 24, "end_frame": 72},
                    {"id": "ch-02", "kind": "song", "title": "HEYA", "start_frame": 72, "end_frame": frame_count},
                ],
            },
        ]
        reviewed = backend.review(segments, broadcast_prefix="261204 Mnet MAMA")
        out_dir = self.root / "exports-exact"
        plan = backend.plan(reviewed, out_dir, kinds=["stage"], codec="h264", audio_codec="aac")
        self.assertEqual(len(plan["jobs"]), 1)

        exported = backend.export(
            reviewed, out_dir, kinds=["stage"], codec="h264", audio_codec="aac",
            generate_collages=True, collage_grid="2x2", collage_theme="cinema",
        )
        self.assertEqual(len(exported["outputs"]), 1)
        out_item = exported["outputs"][0]
        self.assertTrue(Path(out_item["output"]).is_file())
        self.assertTrue(Path(out_item["collage"]).is_file())

        # Verify MKV container metadata & chapters embedded cleanly
        probed = ffprobe("-show_format", "-show_chapters", out_item["output"])
        tags = {k.upper(): v for k, v in probed.get("format", {}).get("tags", {}).items()}
        self.assertEqual(tags.get("ARTIST"), "IVE (아이브)")
        self.assertEqual(tags.get("TITLE"), "HEYA (해야)")
        self.assertEqual(tags.get("BROADCAST_FEED"), "4K-MAIN")
        self.assertEqual(len(probed.get("chapters", [])), 2)

        # Verify stream-copy preflight and export
        copy_dir = self.root / "exports-copy"
        copy_plan = backend.plan(reviewed, copy_dir, kinds=["stage"], codec="stream-copy")
        self.assertEqual(copy_plan["jobs"][0]["video_ranges"][0]["action"], "copy")
        self.assertIn("start_offset_frames", copy_plan["jobs"][0])
        copy_out = backend.export(reviewed, copy_dir, kinds=["stage"], codec="stream-copy")
        self.assertTrue(Path(copy_out["outputs"][0]["output"]).is_file())

    def test_universal_detector_presets_and_sidecar_exports(self) -> None:
        work = self.root / "work-univ"
        backend = LocalBackend(self.source, work)
        det = backend.analyze(program_preset="generic", vision_backend="cpu", audio_backend="yamnet", ocr_backend="portable")
        self.assertEqual(det["detector"], "universal:generic")
        self.assertIn("stage", det["supported_kinds"])
        self.assertTrue((work / "detections.json").is_file())

        draft = backend.draft()
        reviewed = backend.review(draft["segments"])
        csv_path = backend.export_metadata(reviewed, self.root / "timeline.csv", fmt="csv")["output"]
        xml_path = backend.export_metadata(reviewed, self.root / "chapters.xml", fmt="chapters-xml")["output"]
        edl_path = backend.export_metadata(reviewed, self.root / "timeline.edl", fmt="edl")["output"]
        self.assertTrue(Path(csv_path).is_file())
        self.assertTrue(Path(xml_path).is_file())
        self.assertTrue(Path(edl_path).is_file())

        # Dataset export for Internal Edition model training
        ds = backend.export_dataset(reviewed, self.root / "dataset-out", samples_per_segment=2)
        self.assertEqual(ds["schema"], "autocut.training-dataset.v1")
        self.assertTrue((self.root / "dataset-out" / "dataset.json").is_file())

    def test_setlist_reconciliation(self) -> None:
        csv_file = self.root / "setlist.csv"
        csv_file.write_text(
            "order,artist,title,kind,notes\n"
            "1,aespa,Supernova,stage,Opening\n"
            "2,IVE,HEYA,stage,Main\n"
            "3,NewJeans,How Sweet,stage,Missing\n",
            encoding="utf-8",
        )
        rows = parse_setlist_csv(csv_file)
        self.assertEqual(len(rows), 3)
        segments = [
            {"id": "stage-01", "kind": "stage", "artist": "aespa (에스파)", "title": "Supernova", "start_frame": 0, "end_frame": 100},
            {"id": "stage-02", "kind": "stage", "artist": "IVE", "title": "HEYA", "start_frame": 100, "end_frame": 200},
            {"id": "stage-03", "kind": "stage", "artist": "Unknown", "title": "Bonus Stage", "start_frame": 200, "end_frame": 300},
        ]
        report = reconcile_setlist(rows, segments)
        self.assertEqual(report["matched_count"], 2)
        self.assertEqual(report["missing_count"], 1)
        self.assertEqual(report["extra_count"], 1)
        self.assertEqual(report["missing"][0]["artist"], "NewJeans")

    def test_publish_file_exfat_fallback(self) -> None:
        src = self.root / "src.bin"
        dst = self.root / "dst.bin"
        src.write_bytes(b"autocut-payload-test")
        with mock.patch("os.link", side_effect=OSError(errno.ENOTSUP, "Operation not supported")):
            publish_file(src, dst)
        self.assertEqual(dst.read_bytes(), b"autocut-payload-test")

    def test_cli_presets_command(self) -> None:
        out = subprocess.check_output(
            [sys.executable, "-m", "autocut", "presets"],
            cwd=str(Path(__file__).resolve().parents[1]),
            text=True,
        )
        data = json.loads(out)
        self.assertEqual(data["schema"], "autocut.presets.v1")
        self.assertIn("stream-copy", data["codecs"])
        self.assertIn("award-show", data["program_presets"])
        self.assertIn("studio-dark", data["collage_themes"])

    def test_auto_matched_container_and_filename_metadata_parsing(self) -> None:
        from autocut.naming import parse_source_metadata, resolve_container_ext

        meta_mb = parse_source_metadata(Path("261120 KBS2 뮤직뱅크 (1315회).ts"))
        self.assertEqual(meta_mb["date"], "261120")
        self.assertEqual(meta_mb["episode"], "1315")
        self.assertEqual(meta_mb["program_preset"], "music-bank")
        self.assertEqual(meta_mb["container"], "ts")

        meta_mnet = parse_source_metadata(Path("261204.Mnet Plus.IVE.WEB-DL.1080p.mp4"))
        self.assertEqual(meta_mnet["date"], "261204")
        self.assertEqual(meta_mnet["naming_preset"], "mnet-plus")
        self.assertEqual(meta_mnet["container"], "mp4")
        self.assertEqual(resolve_container_ext(Path("demo.mp4"), "auto", "h264"), "mp4")
        self.assertEqual(resolve_container_ext(Path("demo.ts"), "auto", "stream-copy"), "ts")
        self.assertEqual(resolve_container_ext(Path("demo.mp4"), "auto", "ffv1"), "mkv")

        # Real MP4 source -> auto container produces verified .mp4 output
        mp4_source = self.root / "261204 MAMA Test.mp4"
        make_synthetic_show(mp4_source, duration=3.0, fps=24)
        backend = LocalBackend(mp4_source, self.root / "work-mp4")
        reviewed = backend.review([
            {"id": "stage-01", "kind": "stage", "artist": "IVE", "title": "HEYA", "start_frame": 0, "end_frame": len(backend.index.pts)}
        ])
        out_dir = self.root / "exports-mp4"
        res = backend.export(reviewed, out_dir, kinds=["stage"], codec="h264", audio_codec="aac", container="auto")
        out_path = Path(res["outputs"][0]["output"])
        self.assertEqual(out_path.suffix.lower(), ".mp4")
        self.assertTrue(out_path.is_file())

    def test_audio_copy_codec_and_streaming_progress(self) -> None:
        out_copy = self.root / "audio-copy-export.mkv"
        work = self.root / "work-audio-copy"
        backend = LocalBackend(self.source, work)
        res = backend.cut(0, 48, out_copy, codec="h264", audio_codec="copy")
        self.assertTrue(out_copy.is_file())
        self.assertEqual(res["audio_codecs"], ["aac"])
        self.assertEqual(res["decoded_frames"], 48)

        events: list[dict] = []
        detections = backend.analyze(
            program_preset="generic", vision_backend="cpu", audio_backend="yamnet",
            events=events.append,
        )
        self.assertIn("candidates", detections)
        percents = [float(e["percent"]) for e in events if "percent" in e]
        self.assertTrue(percents, "Expected structured percent progress events")
        self.assertGreaterEqual(max(percents), 95.0)

    def test_music_core_ocr_cleaning_and_long_span_splitting(self) -> None:
        import shutil
        import numpy as np
        from autocut.ocr import OCR
        from autocut.universal import _audio_windows_from_scores, _parse_ocr_title_artist

        # 1. Broadcast noise + Music Core top-left stacked card parsing
        sample_lines = [
            {"text": "MBC UHD LIVE", "confidence": 0.92, "x": 0.85, "y": 0.85},
            {"text": "생방송 앱 투표", "confidence": 0.88, "x": 0.72, "y": 0.15},
            {"text": "TIII3E", "confidence": 0.30, "x": 0.38, "y": 0.73},
            {"text": "음중 Critical Love", "confidence": 0.45, "x": 0.10, "y": 0.62},
            {"text": "유⑥ 이예지", "confidence": 0.35, "x": 0.10, "y": 0.39},
        ]
        artist, title = _parse_ocr_title_artist(sample_lines)
        self.assertEqual(artist, "이예지")
        self.assertEqual(title, "Critical Love")

        # 2. Long 420s continuous music with an applause/speech dip at t=210s must split into 2 stages!
        rows = []
        for sec in range(0, 420, 1):
            t = float(sec) + 0.5
            if 207 <= sec <= 212:
                rows.append([t, 0.25, 0.65, 0.15, 0.70])
            else:
                rows.append([t, 0.85, 0.10, 0.80, 0.10])
        music, _, _ = _audio_windows_from_scores(np.array(rows), min_stage_seconds=35.0, min_mc_seconds=12.0)
        self.assertGreaterEqual(len(music), 2)

        # 3. Verify macOS Apple Vision OCR handles BOTH integer and string job IDs without error
        if sys.platform == "darwin" and shutil.which("swiftc"):
            img_path = self.root / "ocr_id_test.png"
            Image.new("RGB", (120, 60), (20, 30, 40)).save(img_path)
            ocr = OCR(self.root / "work-ocr", "apple")
            res_str = ocr.read([{"id": "stage-01", "path": str(img_path)}], allow_partial=True)
            res_int = ocr.read([{"id": 0, "path": str(img_path)}], allow_partial=True)
            self.assertIsInstance(res_str, dict)
            self.assertIsInstance(res_int, dict)

    def test_ocr_stage_grouping_and_xray_cliff_alignment(self) -> None:
        import numpy as np
        from autocut.universal import _group_ocr_stage_runs, _locate_xray_stage_edges

        # Split OCR detections of same song must merge into 1 anchor; distinct song separates cleanly
        parsed = {
            100: ("A2O SOUL", "Dancing in the Dark", []),
            132: ("A20 SOUL", "Dancing in the Dark", []),
            156: ("A2O SOUL", "Dancing in the Dark", []),
            260: ("LNGSHOT", "Beep Beep", []),
            290: ("LNGSHOT", "Beep Beep", []),
        }
        anchors = _group_ocr_stage_runs(parsed, [(80.0, 400.0)], min_stage_seconds=35.0)
        self.assertEqual(len(anchors), 2)
        self.assertEqual(anchors[0]["title"], "Dancing in the Dark")
        self.assertEqual(anchors[1]["title"], "Beep Beep")

        # Synthetic X-Ray plateau cliff: frames in [88..212] share visual stage vector v_stage, outside share v_studio
        rng = np.random.default_rng(7)
        v_stage = rng.standard_normal(192).astype(np.float32)
        v_stage /= np.linalg.norm(v_stage)
        v_studio = rng.standard_normal(192).astype(np.float32)
        v_studio -= v_stage * float(np.dot(v_stage, v_studio))
        v_studio /= np.linalg.norm(v_studio)

        secs = list(range(0, 260, 4))
        feats = np.stack([v_stage if 88 <= s <= 212 else v_studio for s in secs]).astype(np.float32)
        scores = np.array([[float(s), 0.85, 0.05, 0.80, 0.05] for s in secs], dtype=np.float64)
        single_anchor = [{
            "card_first": 100.0,
            "card_last": 160.0,
            "artist": "A2O SOUL",
            "title": "Dancing in the Dark",
            "ocr_lines": [],
            "anchor_type": "ocr",
        }]
        resolved = _locate_xray_stage_edges(single_anchor, secs, feats, scores, 260.0)
        self.assertEqual(len(resolved), 1)
        self.assertLessEqual(abs(resolved[0]["approx_start"] - 88.0), 8.0)
        self.assertLessEqual(abs(resolved[0]["approx_end"] - 212.0), 8.0)
        self.assertIn("Visual stage jump", resolved[0]["start_note"])
        self.assertIn("Visual stage drop", resolved[0]["end_note"])

    def test_scene_classifier_onnx_inference_if_present(self) -> None:
        if not SCENE_MODEL_PATH.is_file():
            self.skipTest("scene-classifier.onnx not trained yet")
        sample_img = self.root / "dummy_frame.png"
        Image.new("RGB", (320, 180), (40, 80, 160)).save(sample_img)
        clf = FastSceneClassifier("cpu")
        preds = clf.predict_images([sample_img])
        self.assertEqual(len(preds), 1)
        self.assertIn(preds[0]["label"], clf.info["labels"])
        self.assertAlmostEqual(sum(preds[0]["scores"].values()), 1.0, places=3)

    def test_utf8_bom_json_inputs_and_sidecar_no_bom_writer(self) -> None:
        sidecar_cs = (Path(__file__).resolve().parent.parent / "desktop" / "AutoCut.Media" / "Sidecar" / "SidecarClient.cs").read_text(encoding="utf-8")
        self.assertIn("encoderShouldEmitUTF8Identifier: false", sidecar_cs)
        self.assertNotIn("File.WriteAllTextAsync(editsPath, JsonSerializer.Serialize(segments.ToList(), AutoCutJsonContext.Default.ListSegmentItem), Encoding.UTF8", sidecar_cs)
        self.assertNotIn("File.WriteAllTextAsync(reviewedPath, res.StdOut, Encoding.UTF8", sidecar_cs)

        work = self.root / "work-bom"
        backend = LocalBackend(self.source, work)
        idx = backend.ensure_index()
        frame_count = len(idx.pts)

        edits = [{
            "id": "stage-01",
            "kind": "stage",
            "artist": "테스트 가수",
            "title": "Test Song 테스트 가수",
            "start_frame": 0,
            "end_frame": frame_count,
        }]
        edits_bom = self.root / "edits-bom.json"
        edits_bom.write_text(json.dumps(edits, ensure_ascii=False), encoding="utf-8-sig")
        self.assertTrue(edits_bom.read_bytes().startswith(b"\xef\xbb\xbf"))

        # Match the desktop sidecar's UTF-8 process streams on every platform.
        cli = [sys.executable, "-X", "utf8", "-m", "autocut", "--work", str(work)]

        def run_cli(action: str, *args: str) -> str:
            result = subprocess.run(
                [*cli, action, str(self.source), *args], capture_output=True, encoding="utf-8",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout

        review_json = run_cli("review", str(edits_bom))
        reviewed = json.loads(review_json)
        self.assertEqual(len(reviewed["segments"]), 1)

        reviewed_bom = self.root / "reviewed-bom.json"
        reviewed_bom.write_text(review_json, encoding="utf-8-sig")
        self.assertTrue(reviewed_bom.read_bytes().startswith(b"\xef\xbb\xbf"))

        out_dir = self.root / "out-bom"
        export_args = (str(reviewed_bom), str(out_dir), "--kind", "stage")
        plan_data = json.loads(run_cli("plan", *export_args))
        self.assertEqual(len(plan_data["jobs"]), 1)
        name = "stage-01 테스트 가수 - Test Song.mkv"
        self.assertEqual(Path(plan_data["jobs"][0]["output"]).name, name)
        output, = json.loads(run_cli("export", *export_args))["outputs"]
        self.assertEqual(output["decoded_frames"], frame_count)
        self.assertTrue((out_dir / name).is_file())

    def test_ffmpeg_strict_flag_stderr_error_and_stream_copy_args(self) -> None:
        recorded: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            recorded.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch("autocut.media.subprocess.run", side_effect=fake_run):
            ffmpeg("-i", "in.mkv", "out.mkv")
            ffmpeg("-i", "in.mkv", "out.mkv", strict=False)

        self.assertIn("-xerror", recorded[0])
        self.assertNotIn("-xerror", recorded[1])

        def fail_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, 234, stdout="",
                stderr="Non-monotonic DTS; Error submitting a packet to the muxer: Invalid argument\n",
            )

        with mock.patch("autocut.media.subprocess.run", side_effect=fail_run):
            with self.assertRaises(MediaError) as ctx:
                ffmpeg("-i", "in.mkv", "out.mkv")
        self.assertIn("FFmpeg failed (code 234)", str(ctx.exception))
        self.assertIn("Non-monotonic DTS", str(ctx.exception))

        work = self.root / "work-stream-copy-flags"
        idx = LocalBackend(self.source, work).ensure_index()
        out_copy = self.root / "copy-flags.mkv"
        captured_calls: list[tuple[tuple[str, ...], dict]] = []
        orig_ffmpeg = ffmpeg

        def spy_ffmpeg(*args: str, **kwargs):
            captured_calls.append((args, kwargs))
            return orig_ffmpeg(*args, **kwargs)

        with mock.patch("autocut.media.ffmpeg", side_effect=spy_ffmpeg):
            res = export_stream_copy(self.source, idx, 0, len(idx.pts), out_copy)

        self.assertEqual(res["mode"], "stream-copy")
        self.assertTrue(out_copy.is_file())
        self.assertEqual(len(captured_calls), 1)
        call_args, call_kwargs = captured_calls[0]
        self.assertFalse(call_kwargs.get("strict", True))
        self.assertIn("-max_muxing_queue_size", call_args)
        self.assertIn("4096", call_args)

    def test_merge_export_and_smart_cut_short_clip_fallback(self) -> None:
        work = self.root / "work-merge"
        backend = LocalBackend(self.source, work)
        idx = backend.ensure_index()
        fc = len(idx.pts)
        q1, q2, q3 = fc // 4, fc // 2, (3 * fc) // 4
        edits = [
            {"id": "mc-01", "kind": "mc", "title": "Intro MC", "start_frame": 0, "end_frame": q1},
            {"id": "stage-01", "kind": "stage", "artist": "Group A", "title": "Song 1", "start_frame": q1, "end_frame": q2},
            {"id": "mc-02", "kind": "mc", "title": "Ending MC", "start_frame": q2, "end_frame": q3},
            {"id": "ad-01", "kind": "ad", "start_frame": q3, "end_frame": fc},
        ]
        reviewed = backend.review(edits)
        out_dir = self.root / "out-merge"
        merged = backend.merge_export(
            reviewed, out_dir, kinds=["mc"], label="MC Cut", codec="h264", audio_codec="copy",
        )
        self.assertEqual(merged["schema"], "autocut.merge-export.v1")
        self.assertEqual(merged["merged_count"], 2)
        self.assertEqual(merged["clip_ids"], ["mc-01", "mc-02"])
        self.assertEqual(len(merged["chapters"]), 2)
        out_path = Path(merged["output"])
        self.assertTrue(out_path.is_file())
        probed = ffprobe("-show_chapters", "-show_streams", str(out_path))
        self.assertEqual(len(probed.get("chapters", [])), 2)
        self.assertTrue(any(s.get("codec_type") == "video" for s in probed.get("streams", [])))

        # Verify short-clip hevc-smart falls back cleanly to exact render instead of crashing
        short_out = out_dir / "short-fallback.mkv"
        with mock.patch("autocut.hevc.export_smart", side_effect=MediaError("This range has no complete HEVC GOP for smart rendering.")):
            res = backend.cut(0, q1, short_out, codec="hevc-smart", audio_codec="copy")
        self.assertTrue(short_out.is_file())
        self.assertIn("exact-", res["mode"])

    def test_universal_voting_ticker_rejection_and_inkigayo_box_split(self) -> None:
        from autocut.inkigayo import _split_inkigayo_card_lines
        from autocut.universal import _parse_ocr_title_artist

        voting_lines = [
            {"text": "3", "x": 0.78, "y": 0.22, "confidence": 0.92},
            {"text": "생방송 앱 투표", "x": 0.81, "y": 0.25, "confidence": 0.94},
            {"text": "투모로우바이투게더", "x": 0.80, "y": 0.16, "confidence": 0.95},
        ]
        self.assertEqual(_parse_ocr_title_artist(voting_lines, reject_voting_context=True), (None, None))

        show_card = [
            {"text": "SHOW 음중 Critical Love", "x": 0.18, "y": 0.82, "confidence": 0.95},
            {"text": "이예지", "x": 0.20, "y": 0.65, "confidence": 0.93},
        ]
        self.assertEqual(_parse_ocr_title_artist(show_card), ("이예지", "Critical Love"))

        inki_boxes = [
            {"text": "King's Way", "x": 0.14, "y": 0.50, "confidence": 0.95},
            {"text": "앰퍼샌드원 (AMPERS&ONE)", "x": 0.62, "y": 0.50, "confidence": 0.93},
        ]
        self.assertEqual(_split_inkigayo_card_lines(inki_boxes), ("King's Way", "앰퍼샌드원 (AMPERS&ONE)"))

    def test_face_guided_opening_ending_and_complete_gap_classification(self) -> None:
        import numpy as np
        from autocut.media import FrameIndex
        from autocut.universal import _classify_inter_stage_gaps, _extend_stage_edges_with_faces

        # Synthetic 6 keyframes across a 400s broadcast
        kf_dir = self.root / "face-kfs"
        kf_dir.mkdir(exist_ok=True)
        kf_secs = list(range(0, 360, 2))
        kf_map = {}
        idol_img = self.root / "kf_idol.jpg"
        mc_img = self.root / "kf_mc.jpg"
        Image.new("RGB", (160, 90), (220, 220, 220)).save(idol_img)
        Image.new("RGB", (160, 90), (30, 30, 30)).save(mc_img)
        for s in kf_secs:
            kf_map[s] = idol_img if (36 <= s <= 150 or 250 <= s <= 350 or 10 <= s <= 28) else mc_img

        kf_feats = np.zeros((len(kf_secs), 192), dtype=np.float32)
        kf_feats[:, 0] = 1.0

        # Scores: music during 40..150 (stage-01 + ending fairy 144..150),
        # speech/applause during 180..210 (MC), 250..300 (Award), singing during 305..350 (Encore)
        rows = []
        for t in range(0, 360):
            if 40 <= t <= 150 or 305 <= t <= 350:
                rows.append([float(t), 0.85, 0.08, 0.80, 0.10])
            elif 180 <= t <= 210 or 250 <= t <= 300:
                rows.append([float(t), 0.15, 0.68, 0.05, 0.45])
            else:
                rows.append([float(t), 0.20, 0.10, 0.05, 0.10])
        scores = np.array(rows, dtype=np.float64)

        idol_vec = np.zeros(160, dtype=np.float32)
        idol_vec[0] = 1.0
        mc_vec = np.zeros(160, dtype=np.float32)
        mc_vec[1] = 1.0

        stages = [{
            "id": "stage-01", "card_first": 50.0, "card_last": 120.0,
            "approx_start": 44.0, "approx_end": 140.0,
            "artist": "IVE", "title": "HEYA",
        }]
        speech_spans = [(180.0, 210.0)]

        with mock.patch(
            "autocut.universal._extract_frame_faces",
            side_effect=lambda img: [idol_vec] if float(img.mean()) > 120.0 else [mc_vec],
        ):
            _extend_stage_edges_with_faces(stages, kf_map, kf_secs, kf_feats, scores, speech_spans, 360.0)
            self.assertLessEqual(stages[0]["approx_start"], 38.0)
            self.assertGreaterEqual(stages[0]["approx_end"], 148.0)

        idx = FrameIndex(
            media={"path": "demo.mkv"}, video={"index": 0, "time_base": "1/1000", "source_origin": 0.0},
            audio=[], pts=[i * 40 for i in range(9000)], keyframes=[], end_pts=360000,
        )
        stage_cands = [{
            "id": "stage-01", "kind": "stage", "artist": "IVE", "title": "HEYA",
            "suggested_start_frame": idx.frame_at(40.0), "suggested_end_frame": idx.frame_at(150.0),
        }]
        parsed = {15: (None, "COMEBACK VCR", [{"text": "COMEBACK NEXT IVE"}]), 260: (None, "1위 수상", [{"text": "1위 후보 IVE"}])}
        scene_preds = {}
        stage_galleries = {0: [idol_vec]}
        gaps = _classify_inter_stage_gaps(
            self.source, idx, stage_cands, scores, kf_map, parsed, scene_preds,
            {s: ([idol_vec] if (10 <= s <= 36 or 250 <= s <= 350) else [mc_vec]) for s in kf_secs},
            stage_galleries, [mc_vec], [(250.0, 300.0)], preset="weekly-music",
        )
        kinds = [g["kind"] for g in gaps]
        self.assertIn("vcr", kinds)
        self.assertIn("award", kinds)
        self.assertIn("encore", kinds)
        award_item = next(g for g in gaps if g["kind"] == "award")
        self.assertEqual(award_item["related_stage_id"], "stage-01")
        encore_item = next(g for g in gaps if g["kind"] == "encore")
        self.assertEqual(encore_item["related_stage_id"], "stage-01")


if __name__ == "__main__":
    unittest.main()
