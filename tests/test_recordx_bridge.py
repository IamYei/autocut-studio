from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from autocut.recordx_bridge import list_live_jobs, sync_live_snapshot, watch_live_snapshot

TS_PKT = b"\x47" + b"\x00" * 187


class _MockState:
    def __init__(self) -> None:
        self.live_bytes = TS_PKT * 10 + b"\x47" * 55
        self.old_bytes = TS_PKT * 6 + b"\x47" * 40


def _make_handler(state: _MockState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/api/nodes":
                self._send_json(200, ["LegacyWin"])
            elif parsed.path == "/api/livejobs":
                self._send_json(
                    200,
                    [
                        {
                            "id": "0123456789abcdef",
                            "title": "New Live Show",
                            "channelName": "CH1",
                            "state": "recording",
                            "start": 200,
                            "end": 500,
                            "captured": 30,
                            "size": len(state.live_bytes),
                            "broadcast": True,
                            "ext": "ts",
                            "hasFile": True,
                            "url": "https://never-leak.invalid/stream.m3u8",
                            "cookie": "secret=1",
                        }
                    ],
                )
            elif parsed.path == "/api/livesnapshot/0123456789abcdef":
                from_byte = int(qs.get("from_byte", ["0"])[0])
                aligned = len(state.live_bytes) - (len(state.live_bytes) % 188)
                self.send_response(204 if from_byte >= aligned else 200)
                self.send_header("X-RecordX-Total-Bytes", str(aligned))
                self.send_header("X-RecordX-Next-Byte", str(aligned))
                self.send_header("X-RecordX-State", "recording")
                self.send_header("X-RecordX-Broadcast", "1")
                self.send_header("X-RecordX-Ext", "ts")
                self.end_headers()
                if from_byte < aligned:
                    self.wfile.write(state.live_bytes[from_byte:aligned])
            elif parsed.path == "/api/node/LegacyWin/livejobs":
                self._send_json(404, {"detail": "not found"})
            elif parsed.path == "/api/node/LegacyWin/state":
                self._send_json(
                    200,
                    {
                        "channels": [
                            {"id": "c1", "url": "https://never-leak-win.invalid/live.m3u8"}
                        ],
                        "jobs": [
                            {
                                "id": "fedcba9876543210",
                                "title": "Legacy Live Show",
                                "channelName": "CH2",
                                "state": "recording",
                                "start": 100,
                                "end": 400,
                                "broadcast": True,
                                "ext": "ts",
                                "current": "/fake/part.ts",
                                "token": "secret-token-should-never-appear",
                            }
                        ],
                    },
                )
            elif parsed.path == "/api/node/LegacyWin/livesnapshot/fedcba9876543210":
                self._send_json(404, {"detail": "not found"})
            elif parsed.path == "/api/node/LegacyWin/media/fedcba9876543210":
                rng = self.headers.get("Range", "")
                start = 0
                if rng.startswith("bytes="):
                    start = int(rng[6:].split("-")[0] or 0)
                if start >= len(state.old_bytes):
                    self.send_response(416)
                    self.end_headers()
                    return
                body = state.old_bytes[start:]
                self.send_response(206 if start > 0 else 200)
                self.send_header("Content-Type", "video/mp2t")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._send_json(404, {"detail": "unknown"})

    return Handler


class RecordXBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = _MockState()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def test_list_strips_secrets_and_includes_legacy_node(self) -> None:
        data = list_live_jobs(self.url)
        text = json.dumps(data)
        self.assertNotIn("never-leak", text)
        self.assertNotIn("secret", text)
        self.assertNotIn('"url"', text)
        ids = [j["id"] for j in data["jobs"]]
        self.assertEqual(ids, ["0123456789abcdef", "fedcba9876543210"])

    def test_incremental_sync_and_188_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "live.ts"
            r1 = sync_live_snapshot(self.url, "0123456789abcdef", dest)
            self.assertFalse(r1["fallback_used"])
            self.assertEqual(r1["added_bytes"], 10 * 188)
            self.assertEqual(dest.stat().st_size, 10 * 188)

            r2 = sync_live_snapshot(self.url, "0123456789abcdef", dest)
            self.assertEqual(r2["added_bytes"], 0)
            self.assertEqual(dest.stat().st_size, 10 * 188)

            self.state.live_bytes += TS_PKT * 4
            r3 = sync_live_snapshot(self.url, "0123456789abcdef", dest)
            self.assertEqual(r3["added_bytes"], 4 * 188)
            self.assertEqual(r3["total_bytes"], 14 * 188)
            self.assertEqual(dest.stat().st_size % 188, 0)

    def test_legacy_range_fallback_and_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "legacy.ts"
            r1 = sync_live_snapshot(self.url, "fedcba9876543210", dest, node="LegacyWin")
            self.assertTrue(r1["fallback_used"])
            self.assertEqual(r1["added_bytes"], 6 * 188)
            self.assertEqual(dest.stat().st_size, 6 * 188)

            self.state.old_bytes += TS_PKT * 3 + b"\x47" * 20
            r2 = sync_live_snapshot(self.url, "fedcba9876543210", dest, node="LegacyWin")
            self.assertTrue(r2["fallback_used"])
            self.assertEqual(r2["added_bytes"], 3 * 188)
            self.assertEqual(r2["total_bytes"], 9 * 188)
            self.assertEqual(dest.stat().st_size % 188, 0)

    def test_watch_live_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "watched.ts"
            result = watch_live_snapshot(
                self.url, "0123456789abcdef", dest, interval=0.05, max_cycles=2
            )
            self.assertEqual(result["cycles"], 2)
            self.assertEqual(result["total_bytes"], 10 * 188)
            self.assertEqual(dest.stat().st_size, 10 * 188)


if __name__ == "__main__":
    unittest.main()
