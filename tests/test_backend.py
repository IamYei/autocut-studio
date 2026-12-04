import base64
import json
import shutil
import subprocess
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from autocut.audio import classify_sound, read_envelope, resolve_audio_backend
from autocut.evaluate import evaluate
from autocut.inkigayo import detect_encore, encore_audio_transition, ending_graphic_departures
from autocut.inkigayo import comeback_cue, detect_ad_breaks, detect_comeback_intros, refine_stage_ending, stage_end_target
from autocut.inkigayo_studio import studio_speech_ranges
from autocut.media import FrameIndex, MediaError, fingerprint, read_frame_png, validate_export, write_json
from autocut.music_bank import dissolve_strength
from autocut.naming import MNET_TEMPLATE
from autocut.ocr import OCR, select_backend
from autocut.performance import RATE, align, features, merge_performance_references
from autocut.program_scene import MusicBankStudioMatcher
from autocut.service import LocalBackend
from autocut.face_library import FaceLibrary, FaceLibraryError
from autocut.vision import BATCH, StageCardModel


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class BackendTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("onnxruntime"), "ONNX Runtime required")
    def test_portable_audio_uses_video_clock_and_validated_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mkv"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=25:duration=4",
                "-f", "lavfi", "-i", "sine=frequency=400:sample_rate=48000:duration=4",
                "-c:v", "ffv1", "-c:a", "flac", str(source),
            ], check=True)
            backend = LocalBackend(source, root / "work")
            windows = classify_sound(source, backend.index, backend.workspace, backend="yamnet")
            np.testing.assert_array_equal(windows[:, 0], [1.5, 3.75])
            self.assertTrue(np.isfinite(windows).all())
            self.assertTrue(((windows[:, 1:] >= 0) & (windows[:, 1:] <= 1)).all())
            with patch("autocut.audio.subprocess.check_output", side_effect=AssertionError("Unexpected cache miss")):
                np.testing.assert_array_equal(
                    windows, classify_sound(source, backend.index, backend.workspace, backend="yamnet"),
                )

    def test_auto_export_uses_detections_and_real_audio_codec(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "261120 KBS2 뮤직뱅크 (1315회).mkv"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=96x64:rate=25:duration=1",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                "-c:v", "ffv1", "-c:a", "flac", str(source),
            ], check=True)
            backend = LocalBackend(source, root / "work")
            candidates = [
                {"id": "award-01", "kind": "award", "artist": "NCT DREAM", "filename_label": "1위 수상",
                 "suggested_start_frame": 4, "suggested_end_frame": 17},
                {"id": "award-02", "kind": "award", "suggested_start_frame": 18},
                {"id": "stage-01", "kind": "stage", "suggested_start_frame": 0, "suggested_end_frame": 5},
            ]
            with patch.object(backend, "analyze", return_value={
                "source_fingerprint": fingerprint(source), "candidates": candidates,
            }):
                events = []
                result = backend.auto_export(root, kinds=["award", "mc"], audio_codec="aac", events=events.append)
                web = backend.auto_export(
                    root, kinds=["award"], filename_template=MNET_TEMPLATE, release_tag="custom",
                )
                with patch.object(backend, "cut", side_effect=OSError("Disk I/O error")):
                    failed = backend.auto_export(
                        root / "retry", kinds=["award"], clip_ids=["award-01"],
                    )
            output, = result["outputs"]
            self.assertEqual(output["decoded_frames"], 13)
            self.assertEqual([(item["phase"], item["status"]) for item in events], [
                ("export", "started"), ("export_clip", "started"),
                ("export_clip", "finished"), ("export", "finished"),
            ])
            self.assertEqual(events[2]["decoded_frames"], 13)
            self.assertEqual(output["audio_codecs"], ["aac"])
            self.assertEqual(Path(output["output"]).name,
                             "261120 KBS2 뮤직뱅크 NCT DREAM - 1위 수상 64p.FFV1.AAC-buguibgi.mkv")
            self.assertEqual([item["id"] for item in result["unresolved_candidates"]], ["award-02"])
            self.assertEqual(result["kinds_without_candidates"], ["mc"])
            self.assertEqual(Path(web["outputs"][0]["output"]).name,
                             "261120.Mnet Plus.NCT DREAM - 1위 수상.WEB-DL.64p.FFV1-custom.mkv")
            self.assertEqual(failed["outputs"], [])
            self.assertEqual([item["id"] for item in failed["failed_jobs"]], ["award-01"])
            self.assertFalse(Path(failed["failed_jobs"][0]["output"]).exists())

    def test_export_audio_selection_follows_plan_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "two-tracks.mkv"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=96x64:rate=25:duration=1",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=1",
                "-map", "0:v", "-map", "1:a", "-map", "2:a",
                "-c:v", "ffv1", "-c:a", "flac", str(source),
            ], check=True)
            backend = LocalBackend(source, root / "index")
            first, second = [track["index"] for track in backend.index.audio]
            timeline = backend.review([
                {"id": "lead", "kind": "other", "start_frame": 0, "end_frame": 5},
                {"id": "stage", "kind": "stage", "start_frame": 5, "end_frame": 20},
                {"id": "tail", "kind": "other", "start_frame": 20, "end_frame": 25},
            ])
            selection = [second, first]
            job = backend.plan(timeline, root, kinds=["stage"], audio_streams=selection)["jobs"][0]
            self.assertEqual([track["source_stream"] for track in job["audio_tracks"]], selection)
            output = backend.export(timeline, root, kinds=["stage"], audio_streams=selection)["outputs"][0]
            self.assertEqual(output["audio_source_streams"], selection)
            for output_index, source_index in enumerate(selection, 1):
                prefix = ["ffmpeg", "-v", "error"]
                suffix = ["-c:a", "pcm_s16le", "-f", "s16le", "-"]
                expected = subprocess.check_output([
                    *prefix, "-i", str(source), "-map", f"0:{source_index}",
                    "-af", "atrim=start=0.2:end=0.8", *suffix,
                ])
                actual = subprocess.check_output([
                    *prefix, "-i", output["output"], "-map", f"0:{output_index}", *suffix,
                ])
                self.assertTrue(expected)
                self.assertEqual(actual, expected)
            silent = backend.cut(5, 20, root / "silent.mkv", audio_streams=[])
            self.assertEqual(silent["audio_codecs"], [])
            with self.assertRaisesRegex(MediaError, "Invalid audio stream"):
                backend.plan(timeline, root, kinds=["stage"], audio_streams=[second, second])

    def test_detection_draft_covers_source_and_preserves_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mkv"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=96x64:rate=30:duration=1", "-c:v", "ffv1", str(source),
            ], check=True)
            backend = LocalBackend(source, root / "index")
            write_json(backend.workspace / "detections.json", {
                "source": backend.index.media, "source_fingerprint": fingerprint(source),
                "video_stream": backend.index.video["index"], "frame_count": 30,
                "candidates": [{
                    "id": "stage-01", "kind": "stage", "title": "Song",
                    "state": "needs_review", "suggested_start_frame": 8,
                    "suggested_end_frame": 22,
                }],
            })
            draft = backend.draft()
            self.assertEqual(draft["schema"], "autocut.review-draft.v1")
            self.assertEqual(
                [(item["kind"], item["start_frame"], item["end_frame"])
                 for item in draft["segments"]],
                [("unclassified", 0, 8), ("stage", 8, 22), ("unclassified", 22, 30)],
            )
            self.assertFalse(draft["unresolved_candidates"])

    def test_detection_draft_does_not_silently_choose_overlapping_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mkv"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=96x64:rate=30:duration=1", "-c:v", "ffv1", str(source),
            ], check=True)
            backend = LocalBackend(source, root / "index")
            common = {
                "source": backend.index.media, "source_fingerprint": fingerprint(source),
                "video_stream": backend.index.video["index"], "frame_count": 30,
            }
            write_json(backend.workspace / "detections.json", {
                **common, "candidates": [
                    {"id": "stage-01", "kind": "stage", "suggested_start_frame": 4,
                     "suggested_end_frame": 18},
                    {"id": "stage-02", "kind": "stage", "suggested_start_frame": 16,
                     "suggested_end_frame": 24},
                ],
            })
            draft = backend.draft()
            self.assertEqual([s["kind"] for s in draft["segments"]], ["unclassified"])
            self.assertEqual(
                [s["id"] for s in draft["unresolved_candidates"]],
                ["stage-01", "stage-02"],
            )

    def test_audio_envelope_uses_video_origin_and_is_stable_after_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "delayed-audio.mkv"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=96x64:rate=30:duration=2", "-itsoffset", "0.5",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                "-c:v", "ffv1", "-c:a", "flac", str(source),
            ], check=True)
            backend = LocalBackend(source, root / "index")
            rms = read_envelope(source, backend.index, backend.workspace)
            self.assertLess(float(rms[:4].max()), 1)
            self.assertGreater(float(rms[6:12].min()), 500)
            self.assertEqual(rms.tolist(), read_envelope(source, backend.index, backend.workspace).tolist())

    def test_exact_export_and_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mkv"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=96x64:rate=30:duration=1", "-c:v", "ffv1", str(source),
            ], check=True)
            backend = LocalBackend(source, root / "index")
            info = backend.inspect()
            self.assertEqual(info["frame_count"], 30)

            segments = [
                {"id": "opening", "kind": "mc", "start_frame": 0, "end_frame": 7},
                {"id": "stage-01", "kind": "stage", "start_frame": 7, "end_frame": 23,
                 "chapters": [{"id": "song-02", "kind": "song", "start_frame": 14, "end_frame": 23},
                              {"id": "song-01", "kind": "song", "start_frame": 7, "end_frame": 14}]},
                {"id": "outro", "kind": "other", "start_frame": 23, "end_frame": 30},
            ]
            manual = backend.draft(manual=True)
            self.assertEqual(
                [(s["kind"], s["start_frame"], s["end_frame"]) for s in manual["segments"]],
                [("unclassified", 0, 30)],
            )
            reviewed = backend.review(segments)
            self.assertEqual(reviewed["segments"][1]["start_pts"], backend.index.pts[7])
            self.assertEqual(reviewed["source_fingerprint"], info["source_fingerprint"])
            chapters = reviewed["segments"][1]["chapters"]
            self.assertEqual([chapter["id"] for chapter in chapters], ["song-01", "song-02"])
            malformed = [{**segments[1], "chapters": [{**chapters[0], "end_frame": 24}]}]
            with self.assertRaisesRegex(MediaError, "outside its parent"):
                backend.review([segments[0], *malformed, segments[2]])
            with self.assertRaisesRegex(MediaError, "globally unique|unique IDs"):
                backend.review([segments[0], segments[1], {**segments[2], "id": "song-01"}])
            with self.assertRaises(MediaError):
                backend.review(segments[1:])
            with self.assertRaises(MediaError):
                backend.export({**reviewed, "source_fingerprint": "other"}, root, kinds=["stage"])
            with self.assertRaises(MediaError):
                backend.export(reviewed, root, kinds=["stage"], clip_ids=["opening"])
            plan = backend.plan(reviewed, root, kinds=["stage"])
            self.assertEqual(len(plan["jobs"]), 1)
            self.assertEqual(plan["jobs"][0]["start_frame"], 7)
            self.assertEqual(plan["jobs"][0]["video_ranges"],
                             [{"action": "encode", **backend.index.span(7, 23)}])
            self.assertEqual(plan["jobs"][0]["audio_tracks"], [])
            self.assertFalse(Path(plan["jobs"][0]["output"]).exists())
            named_segments = [dict(item) for item in segments]
            named_segments[1].update(artist="규현 (KYUHYUN)", filename_label="약속 (I'll Be Here)")
            named = backend.review(named_segments, broadcast_prefix="261113 KBS2 뮤직뱅크")
            named_plan = backend.plan(named, root, kinds=["stage"], codec="h264")
            self.assertEqual(
                Path(named_plan["jobs"][0]["output"]).name,
                "261113 KBS2 뮤직뱅크 규현 (KYUHYUN) - 약속 (I'll Be Here) 64p.H264.mkv",
            )
            with self.assertRaises(MediaError):
                backend.plan(reviewed, root, kinds=["stage"], codec="mpeg2-smart")
            output = backend.export(reviewed, root, kinds=["stage"])["outputs"][0]
            self.assertEqual(output["output"], plan["jobs"][0]["output"])
            self.assertEqual(output["decoded_frames"], 16)
            self.assertEqual(output["id"], "stage-01")
            self.assertEqual(self.frame_hashes(Path(output["output"])), self.frame_hashes(source)[7:23])
            chapter_out = backend.export(
                reviewed, root, kinds=["song"], clip_ids=["song-02"], unit="chapter",
            )["outputs"][0]
            self.assertEqual(chapter_out["id"], "song-02")
            self.assertEqual(self.frame_hashes(Path(chapter_out["output"])), self.frame_hashes(source)[14:23])
            cut_path = Path(output["output"])
            cut_backend = LocalBackend(cut_path, root / "cut-index")
            for position, source_frame in ((0, 7), (15, 22)):
                preview = backend.preview(source_frame, width=96)
                self.assertEqual(preview["pts"], backend.index.pts[source_frame])
                self.assertEqual(base64.b64decode(preview["image_base64"]),
                                 read_frame_png(cut_path, cut_backend.index, position, width=96))
            with self.assertRaises(MediaError):
                backend.preview(30)
            with self.assertRaises(MediaError):
                backend.export(reviewed, root, kinds=["stage"])

    @staticmethod
    def frame_hashes(path):
        result = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "framemd5", "-",
        ], text=True)
        return [line.rsplit(",", 1)[1].strip() for line in result.splitlines() if not line.startswith("#")]

    def test_reviewed_reference_covers_all_source_frames(self):
        frame_count = 1000
        segments = [
            {"id": "mc-01", "kind": "mc", "start_frame": 0, "end_frame": 100},
            {"id": "stage-01", "kind": "stage", "start_frame": 100, "end_frame": 600},
            {"id": "award-01", "kind": "award", "start_frame": 600, "end_frame": 800},
            {"id": "encore-01", "kind": "encore", "start_frame": 800, "end_frame": 1000},
        ]
        self.assertEqual(segments[0]["start_frame"], 0)
        self.assertEqual(segments[-1]["end_frame"], frame_count)
        self.assertTrue(all(item["end_frame"] > item["start_frame"] for item in segments))
        self.assertEqual(
            [item["end_frame"] for item in segments[:-1]],
            [item["start_frame"] for item in segments[1:]],
        )
        self.assertEqual(sum(item["kind"] == "stage" for item in segments), 1)
        self.assertEqual(sum(item["kind"] == "encore" for item in segments), 1)


class PerformanceReferenceTest(unittest.TestCase):
    def test_alignment_checks_exact_audio_between_coarse_hops(self):
        reference = np.random.default_rng(5).integers(-10000, 10000, RATE * 20, dtype=np.int16)
        offset = RATE + 134
        source = np.r_[np.zeros(offset, dtype=np.int16), reference, np.zeros(RATE, dtype=np.int16)]
        found, evidence = align(source, features(source), reference)
        self.assertEqual(found, offset)
        self.assertLess(evidence["score"], .45)
        self.assertEqual(evidence["waveform_scores"], [1, 1, 1])

    def test_reference_merge_keeps_programme_clips_and_links_chapters(self):
        index = FrameIndex({}, {"time_base": "1/1"}, [], list(range(135)), [0], 135)
        stage = {"id": "stage-01", "kind": "stage", "title_card": [12, 14], "title": "Original",
                 "suggested_start_frame": 10, "suggested_end_frame": 30}
        mc = {"id": "mc-01", "kind": "mc", "suggested_start_frame": 31, "suggested_end_frame": 40}
        detected = {"candidates": [stage, mc], "supported_kinds": ["stage", "mc"]}
        reference = {"id": "reference-01", "kind": "stage", "title": "Song", "artist": "Artist",
                     "suggested_start_frame": 9, "suggested_end_frame": 31,
                     "chapters": [{"id": "reference-01-chapter-01", "kind": "song", "parent_id": "reference-01",
                                   "start_frame": 10, "end_frame": 30}]}
        distinct = {"id": "reference-02", "kind": "stage", "suggested_start_frame": 60, "suggested_end_frame": 90}
        evidence = [{"id": item["id"], "status": "matched"} for item in (reference, distinct)]
        result = merge_performance_references(index, detected, {
            "candidates": [reference, distinct], "reference_matches": evidence, "supported_kinds": ["stage", "song"],
        })
        first, presenter, additional = result["candidates"]
        self.assertEqual(first["id"], "stage-01")
        self.assertEqual((first["suggested_start_frame"], first["suggested_end_frame"]), (9, 31))
        self.assertEqual(first["title"], "Song")
        self.assertEqual(first["chapters"][0]["parent_id"], "stage-01")
        self.assertEqual(stage["title"], "Original")
        self.assertEqual(presenter, mc)
        self.assertEqual(additional["id"], "reference-02")
        self.assertEqual([item["integration"] for item in result["reference_matches"]], ["updated_stage", "added_stage"])

    def test_reference_merge_preserves_linked_vcr_and_flags_overlap(self):
        index = FrameIndex({}, {"time_base": "1/1"}, [], list(range(80)), [0], 80)
        stage = {"id": "stage-01", "kind": "stage", "title_card": [18, 20],
                 "suggested_start_frame": 10, "suggested_end_frame": 35}
        intro = {"id": "vcr-01", "kind": "vcr", "related_stage_id": "stage-01",
                 "suggested_start_frame": 0, "suggested_end_frame": 10}
        award = {"id": "award-01", "kind": "award", "suggested_start_frame": 35, "suggested_end_frame": 45}
        reference = {"id": "reference-01", "kind": "stage", "title": "Song", "artist": "Artist",
                     "suggested_start_frame": 12, "suggested_end_frame": 37,
                     "chapters": [{"id": "tail", "kind": "song", "start_frame": 30, "end_frame": 37}]}
        result = merge_performance_references(index, {"candidates": [stage, intro, award]}, {
            "candidates": [reference], "reference_matches": [{"id": "reference-01", "status": "matched"}],
            "supported_kinds": ["song"],
        })
        updated, linked, winner = result["candidates"]
        match, = result["reference_matches"]
        self.assertEqual((updated["suggested_start_frame"], updated["suggested_end_frame"]), (10, 35))
        self.assertEqual(linked["artist"], "Artist")
        self.assertEqual(linked["suggested_end_frame"], 10)
        self.assertEqual(winner, award)
        self.assertCountEqual(match["conflicting_clip_ids"], ["award-01", "vcr-01"])
        self.assertEqual(match["omitted_chapter_ids"], ["tail"])

    def test_alignment_selects_one_time_offset_and_rejects_repeats(self):
        rng = np.random.default_rng(1)
        reference = rng.integers(-10000, 10000, size=RATE * 20, dtype=np.int16)
        offset = RATE + 37
        source = np.r_[np.zeros(offset, dtype=np.int16), reference, np.zeros(RATE, dtype=np.int16)]
        found, evidence = align(source, features(source), reference)
        self.assertEqual(found, offset)
        self.assertEqual(evidence["status"], "matched")

        repeated = np.r_[source, source]
        found, evidence = align(repeated, features(repeated), reference)
        self.assertIsNone(found)
        self.assertEqual(evidence["status"], "ambiguous_match")


class DetectionEvaluationTest(unittest.TestCase):
    def test_comeback_cue_rejects_lyrics_and_low_confidence(self):
        self.assertTrue(comeback_cue([{"text": "COMEBAGK", "confidence": .95}]))
        self.assertFalse(comeback_cue([{"text": "I will come back", "confidence": .98}]))
        self.assertFalse(comeback_cue([{"text": "COMEBACK", "confidence": .5}]))

    def test_comeback_intro_ignores_single_spurious_studio_match(self):
        index = FrameIndex({}, {"time_base": "1/1"}, [], list(range(80)), [0], 80)
        stage = {"id": "stage-01", "title": "Song", "title_card": [30, 34], "suggested_start_frame": 24}
        ocr = unittest.mock.Mock(backend="apple")
        matcher = unittest.mock.Mock()
        matcher.score.side_effect = lambda second: 20 if second == 15 else 0
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for second in (26, 27, 28):
                (folder / f"{second:06d}.jpg").touch()
            with patch("autocut.inkigayo.read_graphics", return_value=({2: [{"text": "COMEBACK"}]}, 3, 0, None)), \
                 patch("autocut.inkigayo.content_boundary", return_value={"frame": 29, "seconds": 29, "score": 70}), \
                 patch("autocut.inkigayo.ranked_changes", return_value=[{"frame": 22, "seconds": 22, "score": 90}]) as edges:
                intros, warnings = detect_comeback_intros(Path("source"), index, folder, folder, [stage], ocr, matcher, None)
        edges.assert_called_once()
        self.assertFalse(warnings)
        self.assertEqual(intros[0]["suggested_start_frame"], 22)
        self.assertEqual(intros[0]["suggested_end_frame"], stage["suggested_start_frame"])

    def test_ad_break_requires_uninterrupted_watermark_gap_and_studio_return(self):
        index = FrameIndex({}, {"time_base": "1/1"}, [], list(range(100)), [0], 100)
        stages = [{"suggested_end_frame": 23}, {"suggested_start_frame": 90}]
        mc = [{"suggested_start_frame": 65}]
        watermark = np.array([[1.0, 0]])
        absent = np.array([[0.0, 1]])
        with tempfile.TemporaryDirectory() as directory:
            frames = Path(directory)
            for second in range(100):
                (frames / f"{second:06d}.jpg").touch()
            with patch("autocut.inkigayo.watermark_signature") as signature, \
                 patch("autocut.inkigayo.content_boundary", return_value={"frame": 25, "score": 80}):
                signature.side_effect = lambda path: watermark if int(path.stem) < 28 or 69 <= int(path.stem) else absent
                self.assertEqual(detect_ad_breaks(Path("source"), index, frames, stages, []), [])
                self.assertEqual(detect_ad_breaks(Path("source"), index, frames, stages, mc)[0]["suggested_end_frame"], 65)
                self.assertEqual(stages[0]["suggested_end_frame"], 25)
                signature.side_effect = lambda path: absent if 28 <= int(path.stem) < 48 else watermark
                self.assertEqual(detect_ad_breaks(Path("source"), index, frames, stages, mc), [])

    def test_inkigayo_ending_graphic_survives_picture_changes_and_then_leaves(self):
        rng = np.random.default_rng(17)
        graphic = rng.integers(0, 255, size=(36, 160), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            frames = Path(directory)
            for second, brightness in enumerate((40, 140, 80, 165, 20, 70)):
                pixels = np.full((360, 640), brightness, dtype=np.uint8)
                if second < 4:
                    pixels[290:326, 30:190] = graphic
                Image.fromarray(pixels).save(frames / f"{second:06d}.jpg", quality=95)
            self.assertEqual(ending_graphic_departures(frames, 0, 5), [4])

    def test_inkigayo_ending_search_stops_at_new_presenter_block(self):
        index = FrameIndex({}, {"time_base": "1/1"}, [], list(range(50)), [0], 50)
        sound = np.zeros((50, 5))
        sound[:, 0] = np.arange(50)
        sound[15:17, 2] = .6
        with patch("autocut.inkigayo.ending_graphic_departures", return_value=[]) as check:
            result = refine_stage_ending(Path("source"), index, sound, Path("proxy"), {"seconds": 10}, 30)
        self.assertIsNone(result)
        check.assert_called_once_with(Path("proxy"), 5, 15)

    def test_non_apple_system_selects_portable_ocr_and_accepts_external_override(self):
        with patch("autocut.ocr.sys.platform", "linux"):
            self.assertEqual(select_backend("auto"), "portable")
            self.assertEqual(select_backend("auto", "custom-ocr"), "external")
            with self.assertRaisesRegex(MediaError, "requires macOS"):
                select_backend("apple")

    def test_non_apple_system_selects_portable_audio(self):
        with patch("autocut.audio.sys.platform", "win32"):
            self.assertEqual(resolve_audio_backend("auto"), "yamnet")
            with self.assertRaisesRegex(MediaError, "requires macOS"):
                resolve_audio_backend("apple")

    def test_short_inkigayo_announcement_requires_speech_and_continuous_studio(self):
        index = FrameIndex({}, {"time_base": "1/1"}, [], list(range(72)), [0], 72)
        sound = np.zeros((72, 5))
        sound[:, 0] = np.arange(72)
        sound[[6, 8, 10, 34, 36, 38], 2] = [.54, .79, .39, .54, .79, .39]
        matcher = unittest.mock.Mock()
        scores = {**dict.fromkeys(range(6, 11), 35), **dict.fromkeys(range(34, 39), 15),
                  **dict.fromkeys(range(61, 66), 35)}
        matcher.score.side_effect = lambda t: scores.get(t, 0)
        matcher.chart_visible.return_value = False
        self.assertEqual(studio_speech_ranges(index, sound, [], matcher), [(6, 10, 0, 72)])

    def test_inkigayo_mc_bridges_studio_motion_but_leaves_chart_and_stages_out(self):
        index = FrameIndex({}, {"time_base": "1/1"}, [], list(range(65)), [0], 65)
        sound = np.zeros((65, 5))
        sound[:, 0] = np.arange(65)
        sound[3:59, 2] = .8
        studio_seconds = {*range(4, 9), *range(14, 19), *range(24, 31), *range(45, 50)}
        chart_seconds = set(range(19, 24))
        matcher = unittest.mock.Mock()
        matcher.score.side_effect = lambda t: 20 if t in studio_seconds | chart_seconds else 0
        matcher.chart_visible.side_effect = chart_seconds.__contains__
        self.assertEqual(studio_speech_ranges(index, sound, [(32, 52)], matcher),
                         [(4, 18, 0, 32), (24, 30, 0, 32)])

    def test_hardware_validation_accepts_filter_reinit_but_rejects_repeated_pts(self):
        index = FrameIndex({}, {"time_base": "1/1000"}, [], [0, 17, 33], [0], 50)
        video = {"codec_type": "video", "codec_name": "hevc",
                 "time_base": "1/1000", "pix_fmt": "yuv420p10le"}
        format_info = {"streams": [], "format": {"duration": "0.05"}}
        log = (
            "config in time_base: 1/1000\n"
            "n: 0 pts: 0 i:P\n"
            "n: 1 pts: 17 i:P\n"
            "config in time_base: 1/1000\n"
            "n: 0 pts: 33 i:P\n"
        )
        for last_pts in (33, 17):
            with self.subTest(last_pts=last_pts), patch(
                "autocut.media.ffprobe", side_effect=[{**format_info, "streams": []}, {"streams": [video]}],
            ), patch("autocut.media.subprocess.run", return_value=subprocess.CompletedProcess(
                [], 0, stdout="", stderr=log.replace("pts: 33", f"pts: {last_pts}"),
            )):
                if last_pts == 33:
                    self.assertEqual(validate_export(Path("output.mkv"), index, 0, 3, 0, "aac",
                                                     hardware=True)["decoded_frames"], 3)
                else:
                    with self.assertRaisesRegex(MediaError, "non-monotonic"):
                        validate_export(Path("output.mkv"), index, 0, 3, 0, "aac", hardware=True)

    def test_stage_end_ignores_break_with_singing_recovery(self):
        sound = np.zeros((70, 5))
        sound[:, 0] = np.arange(70) * 2.25
        sound[:50, 3] = .7
        score = np.full(70, .7)
        score[24:30] = .25
        score[50:] = .15
        sound[50:52, 4] = .6
        self.assertAlmostEqual(stage_end_target(sound, score, 0, 150), 115.55)

    def test_inkigayo_encore_requires_singing_after_award_speech(self):
        sound = np.zeros((12, 5))
        sound[:, 0] = np.arange(12) * 2.25
        sound[:4, 2] = .8
        sound[4:, 1] = .8
        self.assertIsNone(encore_audio_transition(sound, 0, 27))
        sound[4:, 3] = .45
        self.assertEqual(encore_audio_transition(sound, 0, 27), 4)

    def test_inkigayo_encore_marks_recording_cut_off_during_song(self):
        index = FrameIndex({}, {"time_base": "1/10"}, [], list(range(270)), [0], 270)
        sound = np.zeros((12, 5))
        sound[:, 0] = np.arange(12) * 2.25
        sound[4:, 1] = .8
        sound[4:, 3] = .5
        with patch("autocut.inkigayo.content_boundary") as boundary:
            candidate = detect_encore(Path("source.mkv"), index, sound, 90, "Artist", "Song")
        boundary.assert_not_called()
        self.assertEqual(candidate["suggested_start_frame"], 90)
        self.assertEqual(candidate["suggested_end_frame"], 270)
        self.assertTrue(candidate["source_ends_during_clip"])

    def test_inkigayo_encore_leaves_unconfirmed_ending_for_review(self):
        index = FrameIndex({}, {"time_base": "1/10"}, [], list(range(360)), [0], 360)
        sound = np.zeros((16, 5))
        sound[:, 0] = np.arange(16) * 2.25
        sound[4:11, 1] = .8
        sound[4:11, 3] = .5
        with patch("autocut.inkigayo.content_boundary", return_value=None):
            candidate = detect_encore(Path("source.mkv"), index, sound, 90, None, None)
        self.assertIsNone(candidate["suggested_end_frame"])
        self.assertFalse(candidate["source_ends_during_clip"])

    def test_dissolve_requires_consistent_motion_across_the_window(self):
        dark = np.full((12, 5, 5, 3), 20, dtype=np.uint8)
        bright = np.full_like(dark, 220)
        hard_cut = np.concatenate((dark, bright))
        fade = np.linspace(20, 220, len(hard_cut), dtype=np.uint8)
        dissolve = np.broadcast_to(fade[:, None, None, None], hard_cut.shape)
        self.assertEqual(float(dissolve_strength(hard_cut, 2).max()), 0)
        self.assertGreater(float(dissolve_strength(dissolve, 2)[12]), 10)

    def test_matches_by_positional_evidence_and_rejects_other_sources(self):
        index = FrameIndex({"size": 10}, {"time_base": "1/10"}, [], list(range(100)), [], 100)
        reviewed = {
            "source_size": 10, "frame_count": 100, "first_pts": 0, "video_time_base": "1/10",
            "source_fingerprint": "same",
            "segments": [
                {"id": "stage-01", "kind": "stage", "start_frame": 10, "end_frame": 30},
                {"id": "stage-02", "kind": "stage", "start_frame": 60, "end_frame": 85},
            ],
        }
        detections = {"frame_count": 100, "source_fingerprint": "same", "candidates": [
            {"id": "stage-01", "kind": "stage", "title_card": [4, 5]},
            {"id": "stage-02", "kind": "stage", "title_card": [7, 8],
             "suggested_start_frame": 58, "suggested_end_frame": 91},
        ]}
        result = evaluate(index, reviewed, detections)
        self.assertEqual(result["matched_count"], 1)
        self.assertEqual(result["identity_matched_count"], 1)
        self.assertEqual(result["boundary_matched_count"], 0)
        self.assertEqual(result["unmatched_detection_ids"], ["stage-01"])
        self.assertEqual(result["starts_within_tolerance"], 1)
        self.assertEqual(result["both_within_tolerance"], 0)
        with self.assertRaises(MediaError):
            evaluate(index, reviewed, {**detections, "source_fingerprint": "other"})


@unittest.skipUnless(find_spec("onnxruntime"), "ONNX Runtime required")
class VisionTest(unittest.TestCase):
    def test_portable_ocr_reads_an_image_with_a_unicode_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "제목 카드.png"
            image = Image.new("RGB", (520, 85), "white")
            font = ImageFont.load_default(size=43)
            ImageDraw.Draw(image).text((58, 10), "MUSIC BANK", font=font, fill="black")
            image.save(path)
            reads = OCR(root, "portable").read([{"id": 19, "path": str(path)}])
            line, = reads[19]
            self.assertEqual(line["text"].replace(" ", "").upper(), "MUSICBANK")
            self.assertGreater(line["confidence"], .8)

    def test_packaged_model_reports_actual_sample_positions_in_last_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{second:06}.jpg" for second in range(0, 2 * (BATCH + 1), 2)]
            for path in paths:
                Image.new("RGB", (64, 36)).save(path)
            events = []
            model = StageCardModel("cpu")
            scores = model.scan(paths, "inkigayo", events.append)
            self.assertEqual(list(scores), list(range(0, 2 * (BATCH + 1), 2)))
            self.assertTrue(all(0 <= value <= 1 for value in scores.values()))
            self.assertEqual(model.info["frames"], BATCH + 1)
            self.assertEqual(events[-1]["sampled_seconds"], [2 * BATCH])
            self.assertEqual(events[-1]["processed_frames"], BATCH + 1)


class ProgramSceneTest(unittest.TestCase):
    def test_arrival_requires_repeated_reference_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = Path(directory)
            for second in range(96, 104):
                (frames / f"{second:06}.jpg").touch()
            matcher = MusicBankStudioMatcher()
            matcher.frame_score = lambda path: 30 if path.stem in {"000100", "000101"} else 0
            self.assertEqual(matcher.arrival_score(frames, 100), 0.0)

            matcher.frame_score = lambda path: 30 if int(path.stem) >= 100 else 0
            self.assertGreater(matcher.arrival_score(frames, 100), 0.7)
            self.assertEqual(matcher.arrival_score(frames, 104), 0.0)

    def test_missing_reference_frames_do_not_match(self):
        with tempfile.TemporaryDirectory() as directory:
            matcher = MusicBankStudioMatcher()
            self.assertEqual(matcher.arrival_score(Path(directory), 100), 0.0)


class FaceLibraryTest(unittest.TestCase):
    def test_library_persists_matches_and_merges_people(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "faces.sqlite3"
            library = FaceLibrary(path, model_id="sface-test-v1")
            library.add_person("artist-a", ["Artist A", "A"])
            library.add_person("artist-b", ["Artist B"])
            library.add_embedding("artist-a", [1, 0, 0], sample_id="a-1", confirmed=True)
            library.add_embedding("artist-b", [0, 1, 0], sample_id="b-1", confirmed=False)
            revision, matches = library.match_many([[.99, .05, 0], [0, 1, 0]], threshold=.8)
            self.assertEqual(revision, 4)
            result = matches[0]
            self.assertEqual(result[0]["person_id"], "artist-a")
            self.assertTrue(result[0]["accepted"])
            self.assertEqual([match["person_id"] for match in matches[1]], ["artist-a"])
            self.assertFalse(matches[1][0]["accepted"])

            reopened = FaceLibrary(path, model_id="sface-test-v1")
            reopened.merge("artist-b", "artist-a")
            catalog = reopened.catalog()
            self.assertIn("Artist B", catalog["people"][0]["names"])
            self.assertEqual(catalog["samples"][1]["person_id"], "artist-a")
            reopened.remove("artist-a", person=True)
            self.assertEqual(reopened.catalog()["samples"], [])
            with self.assertRaises(FaceLibraryError):
                FaceLibrary(path, model_id="different-model")

    def test_library_rejects_invalid_embeddings_and_unknown_people(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory) / "faces.sqlite3")
            library.add_person("artist-a", ["A"])
            with self.assertRaises(FaceLibraryError):
                library.add_embedding("unknown", [1, 0], sample_id="x")
            with self.assertRaises(FaceLibraryError):
                library.add_embedding("artist-a", [0, 0], sample_id="x")


if __name__ == "__main__":
    unittest.main()
