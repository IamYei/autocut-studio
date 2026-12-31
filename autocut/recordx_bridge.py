"""Live-recording bridge between AutoCut Studio (Internal) and a local Record X service.

Security invariants:
- Never requests, stores, logs, or returns channel stream URLs, cookies, or secrets.
- Uses an explicit allowlist of job metadata fields.
- Defaults strictly to loopback (http://127.0.0.1:8765).
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_RECORDX_URL = "http://127.0.0.1:8765"

SAFE_JOB_FIELDS = (
    "id",
    "title",
    "channelName",
    "state",
    "start",
    "end",
    "captured",
    "size",
    "broadcast",
    "ext",
    "partStart",
    "marks",
    "hasFile",
)

ACTIVE_STATES = frozenset({"starting", "recording", "recovering", "reconnect", "waiting", "paused"})
_JOB_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_SAFE_EXTS = frozenset({"ts", "mkv", "mp4", "mov", "flv", "webm"})
_TS_PACKET_SIZE = 188


def _normalize_server_url(server_url: str | None) -> str:
    url = (server_url or DEFAULT_RECORDX_URL).strip().rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid Record X server URL: {url}")
    return url


def _build_opener(url: str) -> urllib.request.OpenerDirector:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _headers(token: str | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"Accept": "application/json", "X-RecordX": "1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra:
        headers.update(extra)
    return headers


def _get_json(url: str, *, token: str | None = None, timeout: float = 10.0) -> Any:
    req = urllib.request.Request(url, headers=_headers(token), method="GET")
    opener = _build_opener(url)
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8"))


def _sanitize_job(raw: dict[str, Any], node: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {field: raw.get(field) for field in SAFE_JOB_FIELDS}
    if out.get("hasFile") is None:
        out["hasFile"] = bool(raw.get("path") or raw.get("current") or raw.get("roots"))
    out["node"] = node or "local"
    out["isActive"] = str(out.get("state") or "") in ACTIVE_STATES
    ext = str(out.get("ext") or "").lower().lstrip(".")
    if ext not in _SAFE_EXTS:
        ext = "ts" if out.get("broadcast") else "mkv"
    out["ext"] = ext
    return out


def _fetch_node_jobs(server: str, node: str | None, *, token: str | None = None) -> list[dict[str, Any]]:
    prefix = f"{server}/api/node/{urllib.parse.quote(node, safe='')}" if node else f"{server}/api"
    try:
        payload = _get_json(f"{prefix}/livejobs", token=token, timeout=8.0)
        if isinstance(payload, list):
            return [
                _sanitize_job(item, node)
                for item in payload
                if isinstance(item, dict) and _JOB_ID_RE.match(str(item.get("id") or ""))
            ]
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            return []
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return []

    # Fallback for older Record X nodes without /api/livejobs: read ONLY job allowlist fields.
    try:
        state_data = _get_json(f"{prefix}/state", token=token, timeout=8.0)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, OSError):
        return []
    raw_jobs = state_data.get("jobs") if isinstance(state_data, dict) else None
    if not isinstance(raw_jobs, list):
        return []
    items: list[dict[str, Any]] = []
    for raw in raw_jobs:
        if not isinstance(raw, dict):
            continue
        jid = str(raw.get("id") or "")
        if not _JOB_ID_RE.match(jid):
            continue
        sanitized = _sanitize_job(raw, node)
        if sanitized["isActive"] or sanitized["hasFile"]:
            items.append(sanitized)
    items.sort(key=lambda j: (not j["isActive"], -int(j.get("start") or 0)))
    active_items = [j for j in items if j["isActive"]]
    done_items = [j for j in items if not j["isActive"]][:30]
    return active_items + done_items


def list_live_jobs(server_url: str = DEFAULT_RECORDX_URL, *, token: str | None = None) -> dict[str, Any]:
    server = _normalize_server_url(server_url)
    jobs: list[dict[str, Any]] = []
    jobs.extend(_fetch_node_jobs(server, None, token=token))

    nodes: list[str] = []
    try:
        raw_nodes = _get_json(f"{server}/api/nodes", token=token, timeout=6.0)
        if isinstance(raw_nodes, list):
            nodes = [str(n) for n in raw_nodes if isinstance(n, str) and n.strip()]
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, OSError):
        nodes = []

    for node in nodes:
        jobs.extend(_fetch_node_jobs(server, node, token=token))

    jobs.sort(key=lambda j: (not j["isActive"], -int(j.get("start") or 0)))
    return {
        "schema": "autocut.recordx-jobs.v1",
        "server": server,
        "nodes": nodes,
        "jobs": jobs,
    }


def _align_ts_file(path: Path, is_ts: bool) -> int:
    if not path.is_file():
        return 0
    size = path.stat().st_size
    if is_ts:
        rem = size % _TS_PACKET_SIZE
        if rem:
            size -= rem
            with path.open("r+b") as fp:
                fp.truncate(size)
    return size


def _stream_append(resp: Any, dest: Path, is_ts: bool, *, truncate_first: bool = False) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if truncate_first or not dest.exists() else "ab"
    written = 0
    carry = bytearray()
    with dest.open(mode) as fp:
        while True:
            chunk = resp.read(262144)
            if not chunk:
                break
            if is_ts:
                data = bytes(carry) + chunk if carry else chunk
                carry.clear()
                rem = len(data) % _TS_PACKET_SIZE
                if rem:
                    carry.extend(data[-rem:])
                    data = data[:-rem]
                if data:
                    fp.write(data)
                    written += len(data)
            else:
                fp.write(chunk)
                written += len(chunk)
    return written


def _fetch_job_meta(prefix: str, job_id: str, *, token: str | None = None) -> dict[str, Any]:
    try:
        state_data = _get_json(f"{prefix}/state", token=token, timeout=8.0)
        raw_jobs = state_data.get("jobs") if isinstance(state_data, dict) else None
        if isinstance(raw_jobs, list):
            for raw in raw_jobs:
                if isinstance(raw, dict) and raw.get("id") == job_id:
                    return {k: raw.get(k) for k in ("state", "broadcast", "ext", "title")}
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, OSError):
        pass
    return {}


def sync_live_snapshot(
    server_url: str,
    job_id: str,
    dest_path: str | Path,
    *,
    node: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    if not _JOB_ID_RE.match(job_id):
        raise ValueError(f"Invalid Record X job ID: {job_id}")
    server = _normalize_server_url(server_url)
    clean_node = node.strip() if node and node.strip() and node.strip().lower() != "local" else None
    prefix = f"{server}/api/node/{urllib.parse.quote(clean_node, safe='')}" if clean_node else f"{server}/api"
    dest = Path(dest_path)
    is_ts = dest.suffix.lower() == ".ts"
    offset = _align_ts_file(dest, is_ts)
    fallback_used = False
    added = 0
    state = ""
    ext = dest.suffix.lstrip(".").lower() or ("ts" if is_ts else "mkv")

    snap_url = f"{prefix}/livesnapshot/{job_id}?from_byte={offset}"
    opener = _build_opener(snap_url)
    req = urllib.request.Request(snap_url, headers=_headers(token), method="GET")
    try:
        with opener.open(req, timeout=60.0) as resp:
            status = getattr(resp, "status", 200)
            state = resp.headers.get("X-RecordX-State") or ""
            ext_hdr = (resp.headers.get("X-RecordX-Ext") or "").lower().lstrip(".")
            if ext_hdr in _SAFE_EXTS:
                ext = ext_hdr
            if resp.headers.get("X-RecordX-Broadcast") == "1":
                is_ts = True
            if status != 204:
                added = _stream_append(resp, dest, is_ts, truncate_first=(offset == 0))
    except urllib.error.HTTPError as exc:
        if exc.code == 204:
            state = exc.headers.get("X-RecordX-State") or ""
            ext_hdr = (exc.headers.get("X-RecordX-Ext") or "").lower().lstrip(".")
            if ext_hdr in _SAFE_EXTS:
                ext = ext_hdr
            if exc.headers.get("X-RecordX-Broadcast") == "1":
                is_ts = True
        elif exc.code == 404:
            fallback_used = True
        else:
            raise RuntimeError(f"Record X snapshot failed with HTTP {exc.code}") from exc

    if fallback_used:
        meta = _fetch_job_meta(prefix, job_id, token=token)
        state = str(meta.get("state") or "")
        if meta.get("broadcast"):
            is_ts = True
            ext = "ts"
        elif str(meta.get("ext") or "").lower().lstrip(".") in _SAFE_EXTS:
            ext = str(meta["ext"]).lower().lstrip(".")
        offset = _align_ts_file(dest, is_ts)
        media_url = f"{prefix}/media/{job_id}?mode=file"
        range_headers = _headers(token, {"Range": f"bytes={offset}-"} if offset > 0 else None)
        media_req = urllib.request.Request(media_url, headers=range_headers, method="GET")
        try:
            with _build_opener(media_url).open(media_req, timeout=60.0) as resp:
                status = getattr(resp, "status", 200)
                if status == 206:
                    added = _stream_append(resp, dest, is_ts, truncate_first=False)
                elif status == 200:
                    if offset == 0:
                        added = _stream_append(resp, dest, is_ts, truncate_first=True)
                    else:
                        # Server ignored Range header; skip already-synced bytes safely.
                        skip = offset
                        while skip > 0:
                            discard = resp.read(min(262144, skip))
                            if not discard:
                                break
                            skip -= len(discard)
                        if skip == 0:
                            added = _stream_append(resp, dest, is_ts, truncate_first=False)
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                added = 0
            else:
                raise RuntimeError(f"Record X media fallback failed with HTTP {exc.code}") from exc

    total = _align_ts_file(dest, is_ts)
    return {
        "schema": "autocut.recordx-sync.v1",
        "node": clean_node or "local",
        "job_id": job_id,
        "file_path": str(dest),
        "added_bytes": added,
        "total_bytes": total,
        "state": state,
        "is_active": state in ACTIVE_STATES,
        "ext": ext,
        "fallback_used": fallback_used,
    }


def watch_live_snapshot(
    server_url: str,
    job_id: str,
    dest_path: str | Path,
    *,
    node: str | None = None,
    token: str | None = None,
    interval: float = 20.0,
    max_cycles: int = 0,
) -> dict[str, Any]:
    """Continuously sync a Record X recording, printing JSONL status lines to stdout."""
    delay = max(1.0, float(interval))
    cycle = 0
    last_result: dict[str, Any] = {
        "schema": "autocut.recordx-sync.v1",
        "node": node or "local",
        "job_id": job_id,
        "file_path": str(dest_path),
        "added_bytes": 0,
        "total_bytes": 0,
        "state": "",
        "is_active": False,
    }
    while True:
        cycle += 1
        try:
            result = sync_live_snapshot(server_url, job_id, dest_path, node=node, token=token)
            result["cycle"] = cycle
            last_result = result
            print(json.dumps(result, ensure_ascii=False), file=sys.stderr, flush=True)
            if not result.get("is_active") and result.get("added_bytes", 0) == 0:
                break
        except KeyboardInterrupt:
            break
        except Exception as exc:
            err_row = {
                "schema": "autocut.recordx-sync.v1",
                "cycle": cycle,
                "node": node or "local",
                "job_id": job_id,
                "error": str(exc),
            }
            print(json.dumps(err_row, ensure_ascii=False), file=sys.stderr, flush=True)
        if max_cycles > 0 and cycle >= max_cycles:
            break
        try:
            time.sleep(delay)
        except KeyboardInterrupt:
            break
    last_result["cycles"] = cycle
    return last_result
