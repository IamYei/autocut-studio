from __future__ import annotations

import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace

from autocut.bml import TS_PACKET_SIZE, inspect_ts_bml, parse_ts_pat_pmt, refine_candidates_with_bml
from autocut.media import export_stream_copy, load_index
from autocut.service import LocalBackend


def _crc32(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ (0x04C11DB7 if crc & 0x80000000 else 0)) & 0xFFFFFFFF
    return crc


def _ts_section_packet(pid: int, section: bytes, cc: int = 0) -> bytes:
    header = bytes([0x47, 0x40 | ((pid >> 8) & 0x1F), pid & 0xFF, 0x10 | (cc & 0x0F), 0x00])
    body = section + _crc32(section).to_bytes(4, "big")
    assert len(header) + len(body) <= TS_PACKET_SIZE
    return (header + body).ljust(TS_PACKET_SIZE, b"\xFF")


def _ts_section_packets(pid: int, section: bytes, cc_start: int = 0) -> list[bytes]:
    body = b"\x00" + section + _crc32(section).to_bytes(4, "big")
    packets: list[bytes] = []
    pos = 0
    first = True
    cc = cc_start
    while pos < len(body):
        take = min(184, len(body) - pos)
        chunk = body[pos : pos + take]
        if first:
            hdr = bytes([0x47, 0x40 | ((pid >> 8) & 0x1F), pid & 0xFF, 0x10 | (cc & 0x0F)])
            first = False
        else:
            hdr = bytes([0x47, (pid >> 8) & 0x1F, pid & 0xFF, 0x10 | (cc & 0x0F)])
            if take > 183:
                chunk = chunk[:183]
            # Without pointer_field, all 184 payload bytes carry section continuation
        # Re-encode cleanly: first packet uses 184 bytes (including pointer_field=0)
        packets.append((hdr + chunk).ljust(TS_PACKET_SIZE, b"\xFF"))
        pos += len(chunk)
        cc = (cc + 1) & 0x0F
    return packets


def _make_eit_section(service_id: int, event_id: int, title: str, text: str) -> bytes:
    t_bytes = title.encode("euc-jp")
    x_bytes = text.encode("euc-jp")
    short_desc_body = b"jpn" + bytes([len(t_bytes)]) + t_bytes + bytes([len(x_bytes)]) + x_bytes
    short_desc = bytes([0x4D, len(short_desc_body)]) + short_desc_body
    event = (
        event_id.to_bytes(2, "big")
        + b"\x00\x00\x00\x00\x00"  # start time placeholder
        + b"\x01\x00\x00"  # duration 1:00:00 BCD
        + ((0x8000 | len(short_desc))).to_bytes(2, "big")
        + short_desc
    )
    tail = (
        service_id.to_bytes(2, "big")
        + bytes([0xC1, 0x00, 0x00])  # version 0, current=1, section 0/0
        + b"\x00\x01"  # transport_stream_id
        + b"\x00\x01"  # original_network_id
        + bytes([0x00, 0x4E])  # segment_last_section, last_table_id
        + event
    )
    sec_len = len(tail) + 4
    return bytes([0x4E, 0xB0 | ((sec_len >> 8) & 0x0F), sec_len & 0xFF]) + tail


def _make_ddb_section(mod_id: int, mod_ver: int, blk_num: int, payload: bytes) -> bytes:
    # dsmccMessageHeader (12 bytes): proto=0x11, type=0x03, msgId=0x1003, txId, reserved, adaptLen=0, msgLen
    ddb_body = mod_id.to_bytes(2, "big") + bytes([mod_ver, 0x00]) + blk_num.to_bytes(2, "big") + payload
    dsmcc_hdr = (
        bytes([0x11, 0x03, 0x10, 0x03])
        + b"\x00\x00\x00\x01"
        + bytes([0x00, 0x00])
        + len(ddb_body).to_bytes(2, "big")
    )
    sec_body = (
        mod_id.to_bytes(2, "big")
        + bytes([0xC1, 0x00, 0x00])
        + dsmcc_hdr
        + ddb_body
    )
    sec_len = len(sec_body) + 4
    return bytes([0x3C, 0xB0 | ((sec_len >> 8) & 0x0F), sec_len & 0xFF]) + sec_body


def _bml_payload(filename: str, body_text: str) -> bytes:
    body = f"<bml><p>{body_text}</p></bml>".encode("euc-jp")
    raw = (
        b'Content-Type: multipart/mixed;boundary="DATA_BROADCAST"\r\n\r\n'
        b"--DATA_BROADCAST\r\n"
        b'Content-Type: text/X-arib-bml;charset="euc-jp"\r\n'
        + f"Content-Location: {filename}\r\n\r\n".encode("ascii")
        + body
        + b"\r\n--DATA_BROADCAST--\r\n"
    )
    return zlib.compress(raw)


def _video_pts_packet(pid: int, pts: int, cc: int = 0) -> bytes:
    b0 = 0x21 | (((pts >> 30) & 0x07) << 1)
    b1 = (pts >> 22) & 0xFF
    b2 = 0x01 | (((pts >> 15) & 0x7F) << 1)
    b3 = (pts >> 7) & 0xFF
    b4 = 0x01 | (((pts >> 0) & 0x7F) << 1)
    pes = bytes([0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80, 0x80, 0x05, b0, b1, b2, b3, b4])
    hdr = bytes([0x47, 0x40 | ((pid >> 8) & 0x1F), pid & 0xFF, 0x10 | (cc & 0x0F)])
    return (hdr + pes).ljust(TS_PACKET_SIZE, b"\xFF")


def _make_pat_pmt(sid: int, pmt_pid: int, v_pid: int, a_pid: int, c_pid: int, d_pid: int) -> tuple[bytes, bytes]:
    pat_body = (
        b"\x00\x01\xC1\x00\x00"
        + sid.to_bytes(2, "big")
        + (0xE000 | pmt_pid).to_bytes(2, "big")
    )
    pat_len = len(pat_body) + 4
    pat = bytes([0x00, 0xB0 | ((pat_len >> 8) & 0x0F), pat_len & 0xFF]) + pat_body

    es_loop = (
        bytes([0x02]) + (0xE000 | v_pid).to_bytes(2, "big") + b"\xF0\x00"
        + bytes([0x0F]) + (0xE000 | a_pid).to_bytes(2, "big") + b"\xF0\x00"
        + bytes([0x06]) + (0xE000 | c_pid).to_bytes(2, "big") + b"\xF0\x00"
        + bytes([0x0D]) + (0xE000 | d_pid).to_bytes(2, "big") + b"\xF0\x00"
    )
    pmt_body = (
        sid.to_bytes(2, "big")
        + b"\xC1\x00\x00"
        + (0xE000 | v_pid).to_bytes(2, "big")
        + b"\xF0\x00"
        + es_loop
    )
    pmt_len = len(pmt_body) + 4
    pmt = bytes([0x02, 0xB0 | ((pmt_len >> 8) & 0x0F), pmt_len & 0xFF]) + pmt_body
    return pat, pmt


class BmlAndMetadataTests(unittest.TestCase):
    def test_inspect_synthetic_isdb_ts_and_refine(self) -> None:
        sid, pmt_pid, v_pid, a_pid, c_pid, d_pid = 19456, 0x1F0, 0x100, 0x110, 0x130, 0x140
        pat, pmt = _make_pat_pmt(sid, pmt_pid, v_pid, a_pid, c_pid, d_pid)
        chunks: list[bytes] = [
            _ts_section_packet(0x00, pat, 0),
            _ts_section_packet(pmt_pid, pmt, 0),
            _video_pts_packet(v_pid, 0, 0),
        ]
        chunks.extend(_ts_section_packets(0x12, _make_eit_section(sid, 1001, "テスト歌合戦", "オープニング")))
        chunks.extend(_ts_section_packets(d_pid, _make_ddb_section(0x10, 1, 0, _bml_payload("artist.bml", "出演: テスト歌手"))))
        # Jump to 40s and fire BOTH EIT event change and BML module version bump
        chunks.append(_video_pts_packet(v_pid, 40 * 90000, 1))
        chunks.extend(_ts_section_packets(0x12, _make_eit_section(sid, 1002, "後半ステージ", "アーティストB")))
        chunks.extend(_ts_section_packets(d_pid, _make_ddb_section(0x10, 2, 0, _bml_payload("artist.bml", "出演: アーティストB"))))
        # Jump to 120s so index spans 120s
        chunks.append(_video_pts_packet(v_pid, 120 * 90000, 2))

        with tempfile.TemporaryDirectory() as tmp:
            ts_path = Path(tmp) / "synthetic.ts"
            ts_path.write_bytes(b"".join(chunks))

            parsed_pmt = parse_ts_pat_pmt(ts_path)
            self.assertTrue(parsed_pmt["is_ts"])
            self.assertEqual(parsed_pmt["video_pid"], v_pid)
            self.assertIn(d_pid, parsed_pmt["dsmcc_pids"])
            self.assertIn(c_pid, parsed_pmt["caption_pids"])

            info = inspect_ts_bml(ts_path)
            self.assertTrue(info["is_isdb_ts"])
            self.assertEqual(len(info["eit_events"]), 2)
            self.assertEqual(info["eit_events"][0]["title"], "テスト歌合戦")
            self.assertEqual(len(info["bml_transitions"]), 1)
            self.assertAlmostEqual(info["bml_transitions"][0]["seconds"], 40.0, delta=0.1)
            self.assertTrue(any(c["source"] == "eit" for c in info["cut_cues"]))
            self.assertTrue(any(c["source"] == "bml_module_change" for c in info["cut_cues"]))

            fake_index = SimpleNamespace(
                pts=list(range(0, 120 * 30)),
                keyframes=list(range(0, 120 * 30, 30)),
                duration=120.0,
                seconds=lambda f: f / 30.0,
            )
            candidates = [
                {
                    "id": "stage-01",
                    "kind": "stage",
                    "title": "Whole",
                    "suggested_start_frame": 0,
                    "suggested_end_frame": 120 * 30,
                    "evidence": [],
                    "custom_metadata": {},
                }
            ]
            refined, summary = refine_candidates_with_bml(fake_index, candidates, info)
            self.assertGreaterEqual(summary["splits_created"], 1)
            self.assertEqual(len(refined), 2)
            self.assertIn("bml_cue", refined[1]["evidence"])
            self.assertAlmostEqual(refined[1]["start_seconds"], 40.0, delta=1.5)

    def test_ts_packet_slice_preserves_metadata_pids(self) -> None:
        import subprocess
        from autocut.media import ffmpeg as run_ffmpeg

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_vid = tmp_dir / "base.ts"
            src_ts = tmp_dir / "with_bml.ts"
            out_ts = tmp_dir / "sliced.ts"
            work = tmp_dir / "work"
            work.mkdir()

            run_ffmpeg(
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=4",
                "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                "-t", "4", "-c:v", "mpeg2video", "-g", "25", "-c:a", "aac",
                "-f", "mpegts", str(raw_vid),
            )
            pmt = parse_ts_pat_pmt(raw_vid)
            sid = pmt["service_id"] or 1
            eit_pkts = _ts_section_packets(0x12, _make_eit_section(sid, 42, "Metadata Test", "Preserved"))
            bml_pkts = _ts_section_packets(0x140, _make_ddb_section(0x10, 1, 0, _bml_payload("artist.bml", "Tester")))
            raw = raw_vid.read_bytes()
            mid = (len(raw) // 2) - ((len(raw) // 2) % TS_PACKET_SIZE)
            src_ts.write_bytes(b"".join(eit_pkts + bml_pkts) + raw[:mid] + b"".join(eit_pkts + bml_pkts) + raw[mid:])

            index = load_index(src_ts, work / "index.json")
            res = export_stream_copy(src_ts, index, 0, len(index.pts), out_ts)
            self.assertTrue(out_ts.is_file())
            self.assertEqual(res["mode"], "stream-copy-ts-raw")
            self.assertTrue(res["metadata_preserved"])

            data = out_ts.read_bytes()
            pids = {
                ((data[i + 1] & 0x1F) << 8) | data[i + 2]
                for i in range(0, len(data) - (len(data) % TS_PACKET_SIZE), TS_PACKET_SIZE)
                if data[i] == 0x47
            }
            self.assertIn(0x12, pids)
            self.assertIn(0x140, pids)


if __name__ == "__main__":
    unittest.main()
