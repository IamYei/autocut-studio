"""Tests for Phase 3 v2.0 Python engine upgrades (PyAV index, progress, gated OCR, gap state machine, fuzzy setlist)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from autocut.audio import _swift_binary_path
from autocut.boundary import detect_dissolve_peak, detect_scene_checked_blackout, dissolve_strength
from autocut.media import FrameIndex, decode_packet_index, decode_packet_index_pyav, ffprobe, ffmpeg
from autocut.metadata_export import reconcile_setlist
from autocut.ocr import OCR
from autocut.service import LocalBackend
from autocut.universal import (
    _classify_inter_stage_gaps,
    _compute_corner_watermark_scores,
    _scan_title_cards,
    resolve_preset_config,
)


class EngineV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="autocut-v2-")
        self.root = Path(self._tmp.name)
        self.source = self.root / "261129_Test_Show_Core.mkv"
        ffmpeg(
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "25",
            "-c:a", "aac", "-y", str(self.source),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pyav_packet_index_matches_ffprobe(self) -> None:
        info = ffprobe("-show_streams", "-show_format", str(self.source))
        video = next(s for s in info["streams"] if s["codec_type"] == "video")
        pts_av, kf_av, end_av = decode_packet_index_pyav(self.source, video, relaxed=False)
        pts_fp, kf_fp, end_fp = decode_packet_index(self.source, video, relaxed=False)
        self.assertEqual(pts_av, pts_fp)
        self.assertEqual(kf_av, kf_fp)
        self.assertEqual(end_av, end_fp)

    def test_ffmpeg_progress_pipe_parses_metrics(self) -> None:
        out_clip = self.root / "prog.mkv"
        events: list[dict] = []
        fake_stdout = (
            "frame=25\n"
            "speed=4.00x\n"
            "out_time_us=1000000\n"
            "progress=continue\n"
            "frame=50\n"
            "speed=5.00x\n"
            "out_time_us=2000000\n"
            "progress=end\n"
        )

        class FakeProc:
            def __init__(self) -> None:
                import io
                self.stdout = io.StringIO(fake_stdout)
                self.stderr = io.StringIO("")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def wait(self) -> int:
                return 0

        with mock.patch("autocut.media.subprocess.Popen", return_value=FakeProc()):
            ffmpeg("-i", str(self.source), str(out_clip), progress=events.append, total_seconds=2.0)

        self.assertTrue(any(e["percent"] == 100.0 and e["frame"] == 50 for e in events))
        first = events[0]
        self.assertEqual(first["speed"], "4.00x")
        self.assertAlmostEqual(first["percent"], 50.0, places=1)
        self.assertAlmostEqual(first["eta_seconds"], 0.2, delta=0.1)

    def test_gated_ocr_and_sha256_cache(self) -> None:
        kf_dir = self.root / "kfs"
        kf_dir.mkdir()
        kf_map: dict[int, Path] = {}
        for sec in range(0, 12, 2):
            img = np.zeros((180, 320, 3), dtype=np.uint8)
            if sec == 4:
                # Draw high-contrast text-like stripes in top_left ROI
                cv2.putText(img, "IVE - HEYA", (42, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            p = kf_dir / f"kf_{sec}.jpg"
            cv2.imwrite(str(p), img)
            kf_map[sec] = p

        fake_ocr = mock.MagicMock(spec=OCR)
        fake_ocr.read.side_effect = lambda jobs, **kw: {
            j["id"]: [{"text": "IVE", "confidence": 0.95, "x": 0.2, "y": 0.1},
                      {"text": "HEYA", "confidence": 0.95, "x": 0.2, "y": 0.05}]
            for j in jobs
        }

        ws = self.root / "ws-ocr"
        ws.mkdir()
        parsed1 = _scan_title_cards(kf_map, ws, fake_ocr, duration=12.0)
        self.assertIn(4, parsed1)
        self.assertTrue((ws / "ocr-cache.json").is_file())
        calls_first = fake_ocr.read.call_count
        self.assertGreaterEqual(calls_first, 1)

        # Second pass hits SHA256 ocr-cache.json -> zero new OCR calls
        fake_ocr.read.reset_mock()
        parsed2 = _scan_title_cards(kf_map, ws, fake_ocr, duration=12.0)
        self.assertIn(4, parsed2)
        self.assertEqual(fake_ocr.read.call_count, 0)

    def test_watermark_ad_and_multi_segment_gap_state_machine(self) -> None:
        kf_dir = self.root / "wm-kfs"
        kf_dir.mkdir()
        kf_secs = list(range(0, 120, 2))
        kf_map: dict[int, Path] = {}
        for sec in kf_secs:
            img = np.full((180, 320, 3), 80, dtype=np.uint8)
            # Broadcast corner logo present everywhere EXCEPT 10s..28s (Ad break)
            if not (10 <= sec <= 28):
                cv2.rectangle(img, (10, 8), (52, 22), (245, 245, 245), -1)
                cv2.putText(img, "TV", (14, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1)
            p = kf_dir / f"wm_{sec:03d}.jpg"
            cv2.imwrite(str(p), img)
            kf_map[sec] = p

        wm = _compute_corner_watermark_scores(kf_map, kf_secs)
        self.assertTrue(wm)
        self.assertLess(wm[16], 0.35)
        self.assertGreater(wm[60], 0.70)

        idx = FrameIndex(
            media={"path": str(self.source)},
            video={"index": 0, "time_base": "1/1000", "source_origin": 0.0},
            audio=[], pts=[i * 40 for i in range(3000)], keyframes=[], end_pts=120000,
        )
        # Gap [0s .. 60s]: 0..32s quiet ad (missing watermark), 32..60s MC speech!
        rows = []
        for t in range(0, 120):
            if t < 32:
                rows.append([float(t), 0.10, 0.05, 0.02, 0.02])
            elif t < 60:
                rows.append([float(t), 0.10, 0.65, 0.05, 0.25])
            else:
                rows.append([float(t), 0.85, 0.05, 0.80, 0.10])
        scores = np.array(rows, dtype=np.float64)
        stages = [{
            "id": "stage-01", "kind": "stage", "artist": "izna", "title": "IZNA",
            "suggested_start_frame": idx.frame_at(60.0), "suggested_end_frame": idx.frame_at(118.0),
        }]
        gaps = _classify_inter_stage_gaps(
            self.source, idx, stages, scores, kf_map, {}, {},
            {s: [] for s in kf_secs}, {}, [], [], preset="weekly-music",
            watermark_scores=wm,
        )
        kinds = [g["kind"] for g in gaps]
        self.assertIn("ad", kinds)
        self.assertIn("mc", kinds)

    def test_draft_preserves_evidence_and_pad_clamps(self) -> None:
        ws = self.root / "ws-pad"
        backend = LocalBackend(self.source, ws)
        idx = backend.ensure_index()
        fc = len(idx.pts)
        draft = backend._draft([{
            "id": "stage-01", "kind": "stage", "title": "Song", "artist": "Artist",
            "suggested_start_frame": 5, "suggested_end_frame": fc - 5,
            "evidence": {"anchor_type": "ocr_xray", "start_evidence": "dissolve_transition"},
            "pad_before_seconds": 10.0, "pad_after_seconds": 10.0,
        }], "fp")
        st = next(s for s in draft["segments"] if s["id"] == "stage-01")
        self.assertEqual(st["evidence"]["start_evidence"], "dissolve_transition")
        st["state"] = "confirmed"
        reviewed = backend.review([
            {"id": s["id"], "kind": s["kind"], "start_frame": s["start_frame"], "end_frame": s["end_frame"],
             "title": s.get("title"), "artist": s.get("artist"),
             "pad_before_seconds": s.get("pad_before_seconds", 0.0),
             "pad_after_seconds": s.get("pad_after_seconds", 0.0)}
            for s in draft["segments"]
        ])
        out_dir = self.root / "out-pad"
        plan = backend.plan(reviewed, out_dir, kinds=["stage"], codec="h264", audio_codec="aac")
        job = plan["jobs"][0]
        # 10s pad clamps cleanly to full [0, fc]
        self.assertEqual(job["start_frame"], 0)
        self.assertEqual(job["end_frame"], fc)

    def test_fuzzy_setlist_reconcile_handles_ocr_typos_and_aliases(self) -> None:
        setlist = [
            {"order": 1, "artist": "izna (이즈나)", "title": "IZNA", "kind": "stage"},
            {"order": 2, "artist": "ENHYPEN (엔하이픈)", "title": "No Doubt", "kind": "stage"},
        ]
        segments = [
            {"id": "stage-01", "kind": "stage", "artist": "1zna", "title": "1ZNA", "start_frame": 0, "end_frame": 100},
            {"id": "stage-02", "kind": "stage", "artist": "EnYPEN", "title": "NoDoubt", "start_frame": 100, "end_frame": 200},
        ]
        report = reconcile_setlist(setlist, segments)
        self.assertEqual(report["matched_count"], 2)
        self.assertEqual(report["missing_count"], 0)

    def test_show_configs_and_boundary_helpers(self) -> None:
        cfg = resolve_preset_config("auto", "261129 MBC 쇼! 음악중심 UHD.mkv")
        self.assertEqual(cfg.get("show_profile", {}).get("id"), "music-core")
        self.assertIn("encore", cfg["supported_kinds"])

        arr = np.vstack([
            np.full((4, 32), 180.0, dtype=np.float32),
            np.full((3, 32), 2.0, dtype=np.float32),
            np.full((4, 32), 40.0, dtype=np.float32),
        ])
        self.assertEqual(detect_scene_checked_blackout(arr), 5)

        strobe = np.vstack([
            np.full((5, 32), 160.0, dtype=np.float32),
            np.full((2, 32), 4.0, dtype=np.float32),
            np.full((5, 32), 160.0, dtype=np.float32),
        ])
        self.assertIsNone(detect_scene_checked_blackout(strobe))

        fade = np.linspace(0, 255, 20)[:, None].repeat(64, axis=1).astype(np.float32)
        self.assertIsNotNone(detect_dissolve_peak(fade, span=2))
        self.assertEqual(len(dissolve_strength(fade, 2)), 20)
        bin_p = _swift_binary_path(Path(__file__), self.root, "helper")
        self.assertIn("helper-", bin_p.name)

    def test_xray_json_and_mpeg2video_auto_routing_fix(self) -> None:
        from autocut.__main__ import parser
        from autocut.universal import analyze_universal

        p = parser()
        args_exp = p.parse_args(["export", "src.mkv", "m.json", "out", "--kind", "stage", "--progress-jsonl", "p.jsonl", "--verify-decode"])
        self.assertEqual(str(args_exp.progress_jsonl), "p.jsonl")
        self.assertTrue(args_exp.verify_decode)
        args_mrg = p.parse_args(["merge-export", "src.mkv", "m.json", "out", "--progress-jsonl", "m.jsonl"])
        self.assertEqual(str(args_mrg.progress_jsonl), "m.jsonl")

        ws = self.root / "ws-xray"
        ws.mkdir()
        backend = LocalBackend(self.source, ws)
        idx = backend.ensure_index()
        fake_scores = np.array([[0.5, 0.8, 0.1, 0.7, 0.1], [1.5, 0.8, 0.1, 0.7, 0.1]], dtype=np.float64)
        fake_ocr = mock.MagicMock(spec=OCR)
        fake_ocr.read.return_value = {}
        with mock.patch("autocut.universal.classify_sound", return_value=fake_scores):
            res = analyze_universal(self.source, idx, ws, preset="auto", ocr=fake_ocr, vision_backend="cpu", audio_backend="yamnet")
        self.assertEqual(res["schema"], "autocut.universal-detections.v1")
        xray_path = ws / "xray.json"
        self.assertTrue(xray_path.is_file())
        xray = json.loads(xray_path.read_text(encoding="utf-8-sig"))
        self.assertEqual(xray["schema"], "autocut.xray.v1")
        self.assertTrue(xray["samples"])

        # mpeg2video under "auto" preset with non-MusicBank filename must route to universal, NOT music_bank
        idx_mpeg2 = FrameIndex(
            media=idx.media,
            video={**idx.video, "codec_name": "mpeg2video"},
            audio=idx.audio, pts=idx.pts, keyframes=idx.keyframes, end_pts=idx.end_pts,
        )
        backend._index = idx_mpeg2
        with mock.patch("autocut.universal.analyze_universal", return_value={"schema": "autocut.universal-detections.v1", "candidates": []}) as u_mock, \
                mock.patch("autocut.music_bank.analyze_music_bank") as mb_mock:
            backend.analyze(program_preset="auto")
            self.assertTrue(u_mock.called)
            self.assertFalse(mb_mock.called)


if __name__ == "__main__":
    unittest.main()
