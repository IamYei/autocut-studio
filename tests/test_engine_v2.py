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

    def test_show_agnostic_analyze_routing(self) -> None:
        ws = self.root / "ws-routing"
        ws.mkdir()
        backend = LocalBackend(self.source, ws)
        backend.ensure_index()
        fake_res = {"schema": "autocut.universal-detections.v1", "candidates": []}
        for preset_in, expected in [
            ("inkigayo", "auto"),
            ("music-bank", "auto"),
            ("award-show", "auto"),
            ("auto", "auto"),
            ("generic", "generic"),
        ]:
            with mock.patch("autocut.universal.analyze_universal", return_value=fake_res) as u_mock, \
                    mock.patch("autocut.inkigayo.analyze_inkigayo") as inki_mock, \
                    mock.patch("autocut.music_bank.analyze_music_bank") as mb_mock:
                backend.analyze(program_preset=preset_in)
                self.assertEqual(u_mock.call_args.kwargs["preset"], expected)
                self.assertFalse(inki_mock.called)
                self.assertFalse(mb_mock.called)

    def test_universal_4zone_ocr_and_all_text(self) -> None:
        ws = self.root / "ws-4zone"
        ws.mkdir()
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        # Put high-contrast text-like bars into bottom-right & top-right corners (2 regions)
        cv2.putText(img, "WIN STAGE", (470, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(img, "NEWJEANS - ETA", (60, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        kf_path = ws / "kf_00010.jpg"
        cv2.imwrite(str(kf_path), img)
        kf_map = {10: kf_path}

        seen_paths: list[str] = []

        def fake_read(jobs, **kwargs):
            out = {}
            for job in jobs:
                p = str(job["path"])
                seen_paths.append(p)
                if "top_right" in p:
                    out[job["id"]] = [{"text": "KBS2 HD", "confidence": 0.95, "y": 0.1}]
                elif "lower_third" in p:
                    out[job["id"]] = [{"text": "NEWJEANS - ETA", "confidence": 0.95, "y": 0.85}]
            return out

        fake_ocr = mock.MagicMock(spec=OCR)
        fake_ocr.read.side_effect = fake_read
        parsed, raw_all = _scan_title_cards(
            kf_map, ws, fake_ocr, duration=20.0, return_all_text=True,
        )
        self.assertTrue(any("top_right" in p for p in seen_paths))
        self.assertTrue(any("lower_third" in p for p in seen_paths))
        self.assertEqual(parsed[10][0], "NEWJEANS")
        self.assertEqual(parsed[10][1], "ETA")
        self.assertIn(10, raw_all)

    def test_rap_continuity_and_visual_novelty_split(self) -> None:
        from autocut.universal import _audio_windows_from_scores, _compute_visual_novelty, _split_long_music_span

        # 1) Brief 4s rap breakdown inside a 100s stage should NOT split the stage
        rows = []
        for t in range(100):
            if 48 <= t <= 51:
                rows.append([float(t), 0.24, 0.58, 0.05, 0.05])
            else:
                rows.append([float(t), 0.85, 0.08, 0.72, 0.10])
        m_sp, _, _ = _audio_windows_from_scores(np.array(rows, dtype=np.float64), min_stage_seconds=45.0, min_mc_seconds=10.0)
        self.assertEqual(len(m_sp), 1)

        # 2) Two back-to-back 100s songs in one continuous music block with visual transition + singing dip at t=100
        kf_secs = list(range(0, 200, 2))
        kf_feats = np.zeros((len(kf_secs), 192), dtype=np.float32)
        for i, s in enumerate(kf_secs):
            if s < 100:
                kf_feats[i, 0] = 1.0
            else:
                kf_feats[i, 1] = 1.0
        novelty = _compute_visual_novelty(kf_secs, kf_feats, half_win=4)
        peak_sec = kf_secs[int(np.argmax(novelty))]
        self.assertLess(abs(peak_sec - 100), 6)

        scores2 = np.array(
            [
                [float(t), 0.78 if abs(t - 100) > 2 else 0.48, 0.08, 0.10 if abs(t - 100) <= 2 else 0.80, 0.55 if abs(t - 100) <= 2 else 0.05]
                for t in range(200)
            ],
            dtype=np.float64,
        )
        parts = _split_long_music_span(
            (0.0, 200.0), scores2, min_stage_seconds=45.0, kf_secs=kf_secs, visual_novelty=novelty,
        )
        self.assertEqual(len(parts), 2)
        self.assertLess(abs(parts[0][1] - 100.0), 8.0)

    def test_xray_midsong_guard_monotonic_zero_overlap_and_novelty_telemetry(self) -> None:
        from autocut.universal import _locate_xray_stage_edges, analyze_universal

        # Stage from 20..190s with a 6s dark break at 80..85s where music + singing stay high right after (86..190s)
        kf_secs = list(range(0, 220, 2))
        kf_feats = np.zeros((len(kf_secs), 192), dtype=np.float32)
        for i, s in enumerate(kf_secs):
            if 80 <= s <= 84 or s < 20 or s >= 190:
                kf_feats[i, 2] = 1.0
            else:
                kf_feats[i, 0] = 1.0
        rows = []
        for t in range(220):
            if 20 <= t < 190:
                rows.append([float(t), 0.86, 0.05, 0.82, 0.10])
            else:
                rows.append([float(t), 0.12, 0.75, 0.02, 0.10])
        scores = np.array(rows, dtype=np.float64)
        anchors = [{
            "id": "stage-01", "card_first": 40.0, "card_last": 160.0,
            "artist": "aespa", "title": "Whiplash", "anchor_type": "ocr", "ocr_lines": [],
        }]
        st = _locate_xray_stage_edges(anchors, kf_secs, kf_feats, scores, 220.0)[0]
        # Mid-song continuation guard must NOT chop the song at t=80s
        self.assertGreaterEqual(st["approx_end"], 175.0)

        # Verify analyze_universal produces monotonic non-overlapping candidates & novelty in xray.json
        ws = self.root / "ws-mono"
        ws.mkdir()
        backend = LocalBackend(self.source, ws)
        idx = backend.ensure_index()
        fake_ocr = mock.MagicMock(spec=OCR)
        fake_ocr.read.return_value = {}
        with mock.patch("autocut.universal.classify_sound", return_value=scores[:4]):
            res = analyze_universal(self.source, idx, ws, preset="auto", ocr=fake_ocr, vision_backend="cpu", audio_backend="yamnet")
        prev_end = 0
        for cand in res["candidates"]:
            self.assertGreaterEqual(cand["suggested_start_frame"], prev_end)
            self.assertGreater(cand["suggested_end_frame"], cand["suggested_start_frame"])
            prev_end = cand["suggested_end_frame"]
        xray = json.loads((ws / "xray.json").read_text(encoding="utf-8-sig"))
        self.assertIn("novelty", xray["samples"][0])

    def test_windows_gpu_encoders_and_cross_platform_smart_layout(self) -> None:
        from fractions import Fraction
        from autocut import hevc
        from autocut.media import build_hardware_encoder_args

        video_10bit = {"codec_name": "hevc", "pix_fmt": "yuv420p10le"}
        for enc, expected_flags in [
            ("hevc_nvenc", ["-c:v", "hevc_nvenc", "-preset", "p4", "-profile:v", "main10", "p010le"]),
            ("hevc_qsv", ["-c:v", "hevc_qsv", "-preset", "medium", "-profile:v", "main10", "p010le"]),
            ("hevc_amf", ["-c:v", "hevc_amf", "-quality", "balanced", "p010le"]),
        ]:
            in_opts, args = build_hardware_encoder_args(enc, video_10bit, no_bframes=True)
            joined = " ".join([*in_opts, *args])
            for token in expected_flags:
                self.assertIn(token, joined)
            self.assertIn("-bf 0", joined)

        # Cross-platform hevc.smart_layout works on mocked win32 with hevc_nvenc
        idx_hevc = FrameIndex(
            media={"path": "clip.mkv"},
            video={"index": 0, "codec_name": "hevc", "pix_fmt": "yuv420p", "field_order": "progressive", "time_base": "1/1000", "source_origin": 0.0},
            audio=[],
            pts=[i * 20 for i in range(150)],
            keyframes=[0, 50, 100],
            end_pts=3000,
        )
        with mock.patch("sys.platform", "win32"), mock.patch("autocut.hevc.select_best_hardware_encoder", return_value="hevc_nvenc"):
            first, last = hevc.smart_layout(idx_hevc, 10, 120)
            self.assertEqual((first, last), (50, 100))

        # LocalBackend.cut falls back cleanly when requested GPU codec isn't verified on host
        ws = self.root / "ws-gpu-fb"
        ws.mkdir()
        backend = LocalBackend(self.source, ws)
        backend.ensure_index()
        out_path = self.root / "gpu_fb.mkv"
        with mock.patch("autocut.media.probe_hardware_encoders", return_value=frozenset()), \
                mock.patch("autocut.media._can_use_encoder", return_value=False), \
                mock.patch("autocut.service.select_best_hardware_encoder", return_value=None):
            res = backend.cut(0, 12, out_path, codec="hevc-nvenc", audio_codec="copy")
        self.assertTrue(out_path.is_file())
        self.assertTrue(res["warnings"])
        self.assertEqual(res["mode"], "exact-h264")


if __name__ == "__main__":
    unittest.main()
