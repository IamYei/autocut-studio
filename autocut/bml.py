"""ISDB-T / ARIB BML, EIT, Stream Event, and caption cue parser for precise broadcast cutting.

Uses only the Python standard library so it works identically across macOS, Windows, and Linux.
"""

from __future__ import annotations

import bisect
import re
import zlib
from pathlib import Path
from typing import Any

TS_PACKET_SIZE = 188
TS_SYNC_BYTE = 0x47
PTS_WRAP = 1 << 33
PTS_CLOCK = 90000.0

_STATIC_BML_KEYWORDS = (
    "news.bml",
    "anata.bml",
    "weather",
    "typhoon",
    "windwave",
    "eq-",
    "jl.ecm",
    "道路交通情報",
    "dgtop",
    "メンテナンス",
    "スポーツポータル",
    "これまでの地震",
    "地震一報",
    "長周期地震動",
    "おしらせ表示設定",
    "リーグ",
    "chbtn.bml",
)

_MUSIC_CUE_RE = re.compile(r"(?:[♪♫♬]|「[^」]{1,40}」|『[^』]{1,40}』)")
_JP_TEXT_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fffA-Za-z0-9・！？「」『』（）♪♫♬ー〜]{2,}")
_ARIB_CTRL_RE = re.compile(rb"[\x00-\x1f\x7f-\x9f]+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _word(buf: bytes | bytearray | memoryview, i: int) -> int:
    return (buf[i] << 8) | buf[i + 1]


def _pid(pkt: bytes | bytearray | memoryview) -> int:
    return ((pkt[1] & 0x1F) << 8) | pkt[2]


def _parse_pes_pts(payload: bytes | bytearray | memoryview) -> int | None:
    if len(payload) < 14:
        return None
    if payload[0] != 0 or payload[1] != 0 or payload[2] != 1:
        return None
    stream_id = payload[3]
    if stream_id in (0xBC, 0xBE, 0xBF, 0xF0, 0xF1, 0xF2, 0xF8, 0xFF):
        return None
    flags = payload[7]
    if not (flags & 0x80):
        return None
    b0, b1, b2, b3, b4 = payload[9], payload[10], payload[11], payload[12], payload[13]
    if (b0 & 0xE0) != 0x20:
        return None
    return (
        ((b0 >> 1) & 0x07) << 30
        | (b1 << 22)
        | ((b2 >> 1) & 0x7F) << 15
        | (b3 << 7)
        | ((b4 >> 1) & 0x7F)
    )


_ARIB_EXTRA_SYMBOLS: dict[tuple[int, int], str] = {
    (0x7A, 0x56): "[字]",
    (0x7A, 0x57): "[双]",
    (0x7A, 0x58): "[デ]",
    (0x7A, 0x59): "[二]",
    (0x7A, 0x5A): "[多]",
    (0x7A, 0x5B): "[解]",
    (0x7A, 0x5C): "[SS]",
    (0x7A, 0x5D): "[B]",
    (0x7A, 0x5E): "[N]",
    (0x7A, 0x5F): "[■]",
    (0x7A, 0x62): "[天]",
    (0x7A, 0x63): "[交]",
    (0x7A, 0x64): "[映]",
    (0x7A, 0x65): "[無]",
    (0x7A, 0x66): "[料]",
    (0x7A, 0x68): "[前]",
    (0x7A, 0x69): "[後]",
    (0x7A, 0x6A): "[再]",
    (0x7A, 0x6B): "[新]",
    (0x7A, 0x6C): "[初]",
    (0x7A, 0x6D): "[終]",
    (0x7A, 0x6E): "[生]",
    (0x7A, 0x6F): "[販]",
    (0x7A, 0x70): "[声]",
    (0x7A, 0x71): "[吹]",
}


def _decode_jis_pair(b1: int, b2: int, charset: str) -> str:
    if charset == "ext":
        return _ARIB_EXTRA_SYMBOLS.get((b1, b2), "")
    euc = bytes([b1 | 0x80, b2 | 0x80])
    try:
        return euc.decode("euc-jp")
    except UnicodeDecodeError:
        return ""


def _decode_kana(byte: int, is_kata: bool) -> str:
    row = 0xA5 if is_kata else 0xA4
    col = byte | 0x80
    if 0xA1 <= col <= 0xF6:
        try:
            return bytes([row, col]).decode("euc-jp")
        except UnicodeDecodeError:
            pass
    # Small punctuation fallbacks in ARIB hiragana/katakana banks
    return {0x77: "ゝ", 0x78: "ゞ", 0x79: "ー", 0x7A: "。", 0x7B: "「", 0x7C: "」", 0x7D: "、", 0x7E: "・"}.get(byte, "")


def _decode_arib_b24(raw: bytes) -> str:
    # Default ISDB-T EIT state: G0=Kanji, G1=Alphanumeric, G2=Hiragana, G3=Katakana; GL=G0, GR=G2
    banks = ["kanji", "ascii", "hira", "kata"]
    gl, gr = 0, 2
    ss: int | None = None
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        b = raw[i]
        if b == 0x1B:
            if i + 1 >= n:
                break
            nxt = raw[i + 1]
            if nxt == 0x6E:
                gl = 2; i += 2; continue
            if nxt == 0x6F:
                gl = 3; i += 2; continue
            if nxt == 0x7E:
                gr = 1; i += 2; continue
            if nxt == 0x7D:
                gr = 2; i += 2; continue
            if nxt == 0x7C:
                gr = 3; i += 2; continue
            if nxt == 0x24:
                if i + 2 < n:
                    f = raw[i + 2]
                    if f in (0x42, 0x39, 0x3A):
                        banks[0] = "kanji"; i += 3; continue
                    if f == 0x3B:
                        banks[0] = "ext"; i += 3; continue
                    if f == 0x28 and i + 3 < n:
                        banks[0] = "ext" if raw[i + 3] == 0x3B else "kanji"; i += 4; continue
                    if f == 0x29 and i + 3 < n:
                        banks[1] = "ext" if raw[i + 3] == 0x3B else "kanji"; i += 4; continue
                    if f == 0x2A and i + 3 < n:
                        banks[2] = "ext" if raw[i + 3] == 0x3B else "kanji"; i += 4; continue
                    if f == 0x2B and i + 3 < n:
                        banks[3] = "ext" if raw[i + 3] == 0x3B else "kanji"; i += 4; continue
                i += 2; continue
            if nxt in (0x28, 0x29, 0x2A, 0x2B) and i + 2 < n:
                slot = nxt - 0x28
                f = raw[i + 2]
                if f in (0x4A, 0x42, 0x36):
                    banks[slot] = "ascii"
                elif f == 0x30:
                    banks[slot] = "hira"
                elif f == 0x31:
                    banks[slot] = "kata"
                i += 3; continue
            i += 2; continue
        if b == 0x0E:
            gl = 1; i += 1; continue
        if b == 0x0F:
            gl = 0; i += 1; continue
        if b == 0x19:
            ss = 2; i += 1; continue
        if b == 0x1D:
            ss = 3; i += 1; continue
        if b in (0x0D, 0x0A, 0x20, 0xA0):
            out.append(" "); i += 1; continue
        if b in (0x89, 0x8A, 0x8B, 0x8C, 0x8D, 0x8E, 0x8F, 0x9B):
            i += 1; continue
        if b < 0x20:
            i += 1; continue
        if 0x21 <= b <= 0x7E:
            bank = banks[ss if ss is not None else gl]
            ss = None
            if bank in ("kanji", "ext"):
                if i + 1 < n and 0x21 <= raw[i + 1] <= 0x7E:
                    out.append(_decode_jis_pair(b, raw[i + 1], bank))
                    i += 2; continue
            elif bank == "hira":
                out.append(_decode_kana(b, False))
            elif bank == "kata":
                out.append(_decode_kana(b, True))
            else:
                out.append(chr(b))
            i += 1; continue
        if 0xA1 <= b <= 0xFE:
            bank = banks[gr]
            low = b & 0x7F
            if bank in ("kanji", "ext"):
                if i + 1 < n and 0xA1 <= raw[i + 1] <= 0xFE:
                    out.append(_decode_jis_pair(low, raw[i + 1] & 0x7F, bank))
                    i += 2; continue
            elif bank == "hira":
                out.append(_decode_kana(low, False))
            elif bank == "kata":
                out.append(_decode_kana(low, True))
            else:
                out.append(chr(low))
            i += 1; continue
        i += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _decode_arib_text(raw: bytes) -> str:
    if not raw:
        return ""
    # Real ISDB-T broadcasts use ARIB STD-B24 escape codes or GR Hiragana/Kanji pairs
    if any(tok in raw for tok in (b"\x1b\x7c", b"\x1b\x7d", b"\x1b\x7e", b"\x1b\x24", b"\x0e", b"\x0f")):
        decoded = _decode_arib_b24(raw)
        if decoded:
            return decoded
    # Try clean EUC-JP first (covers synthetic/UTF-8 tools cleanly)
    for enc in ("euc-jp", "utf-8"):
        try:
            text = raw.decode(enc)
            if not any(ord(c) < 0x20 and c not in "\r\n\t" for c in text):
                text = re.sub(r"\s+", " ", text).strip()
                if text:
                    return text
        except UnicodeDecodeError:
            continue
    decoded = _decode_arib_b24(raw)
    if decoded:
        return decoded
    return _ARIB_CTRL_RE.sub(b" ", raw).decode("utf-8", errors="ignore").strip()


def _parse_eit_section(sec: bytes) -> dict[str, Any] | None:
    if len(sec) < 18 or sec[0] != 0x4E:
        return None
    # Only present (current) event: section_number == 0
    if sec[6] != 0:
        return None
    service_id = _word(sec, 3)
    pos = 14
    end = len(sec) - 4
    while pos + 12 <= end:
        event_id = _word(sec, pos)
        desc_loop_len = _word(sec, pos + 10) & 0x0FFF
        d_start = pos + 12
        d_end = min(end, d_start + desc_loop_len)
        title = ""
        short_text = ""
        ext_parts: list[str] = []
        d = d_start
        while d + 2 <= d_end:
            tag = sec[d]
            length = sec[d + 1]
            body = sec[d + 2 : d + 2 + length]
            if tag == 0x4D and len(body) >= 5:
                ename_len = body[3]
                ename = body[4 : 4 + ename_len]
                text_pos = 4 + ename_len
                if text_pos < len(body):
                    etext_len = body[text_pos]
                    etext = body[text_pos + 1 : text_pos + 1 + etext_len]
                else:
                    etext = b""
                title = _decode_arib_text(ename)
                short_text = _decode_arib_text(etext)
            elif tag == 0x4E and len(body) >= 6:
                items_len = body[4]
                p = 5
                items_end = min(len(body), 5 + items_len)
                while p + 1 <= items_end:
                    item_desc_len = body[p]
                    p += 1
                    item_desc = body[p : p + item_desc_len]
                    p += item_desc_len
                    if p >= items_end:
                        break
                    item_len = body[p]
                    p += 1
                    item_text = body[p : p + item_len]
                    p += item_len
                    k_txt = _decode_arib_text(item_desc)
                    v_txt = _decode_arib_text(item_text)
                    if k_txt or v_txt:
                        ext_parts.append(f"{k_txt}: {v_txt}".strip(": "))
                if items_end < len(body):
                    tail_len = body[items_end]
                    tail = _decode_arib_text(body[items_end + 1 : items_end + 1 + tail_len])
                    if tail:
                        ext_parts.append(tail)
            d += 2 + length
        if title or short_text or ext_parts:
            return {
                "service_id": service_id,
                "event_id": event_id,
                "title": title,
                "text": " ".join(p for p in [short_text, *ext_parts] if p).strip()[:1200],
            }
        pos = d_end
    return None


def _parse_bml_module_payload(raw_data: bytes) -> list[dict[str, Any]]:
    data = raw_data
    if data[:1] == b"\x78":
        try:
            data = zlib.decompress(data)
        except zlib.error:
            return []
    else:
        zidx = data.find(b"\x78\x9c")
        if zidx >= 0:
            try:
                data = zlib.decompress(data[zidx:])
            except zlib.error:
                return []

    items: list[dict[str, Any]] = []
    if b"DATA_BROADCAST" in data:
        for part in data.split(b"--DATA_BROADCAST")[1:]:
            if part.startswith(b"--"):
                continue
            head, sep, body = part.partition(b"\r\n\r\n")
            if not sep:
                head, sep, body = part.partition(b"\n\n")
            if not sep:
                continue
            ctype_m = re.search(rb"Content-Type:\s*([^\r\n]+)", head, re.I)
            cloc_m = re.search(rb"Content-Location:\s*([^\r\n]+)", head, re.I)
            ctype = ctype_m.group(1).decode("ascii", "ignore").strip() if ctype_m else ""
            cloc = cloc_m.group(1).decode("ascii", "ignore").strip() if cloc_m else ""
            if not any(tok in ctype.lower() for tok in ("bml", "xml", "text", "script")):
                continue
            if "bmlclut" in ctype.lower():
                continue
            text = _decode_bml_text(body, ctype)
            visible = _extract_visible_bml_text(text)
            if visible or cloc:
                items.append({
                    "name": cloc,
                    "content_type": ctype,
                    "text": visible[:400],
                    "is_static": _is_static_bml(cloc, visible),
                })
    elif b"<?xml" in data or b"<bml" in data.lower():
        text = _decode_bml_text(data, "")
        visible = _extract_visible_bml_text(text)
        if visible:
            items.append({
                "name": "inline.bml",
                "content_type": "text/X-arib-bml",
                "text": visible[:400],
                "is_static": _is_static_bml("inline.bml", visible),
            })
    return items


def _decode_bml_text(body: bytes, content_type: str) -> str:
    encs: tuple[str, ...] = ("euc-jp", "utf-8", "cp932")
    if "utf-8" in content_type.lower():
        encs = ("utf-8", "euc-jp", "cp932")
    elif "shift_jis" in content_type.lower() or "sjis" in content_type.lower():
        encs = ("cp932", "euc-jp", "utf-8")
    for enc in encs:
        try:
            return body.decode(enc)
        except UnicodeDecodeError:
            continue
    return body.decode("euc-jp", errors="ignore")


def _extract_visible_bml_text(text: str) -> str:
    # Remove script/style blocks to focus on human-readable broadcast labels/titles.
    stripped = re.sub(r"<(?:script|style)\b[^>]*>.*?</(?:script|style)>", " ", text, flags=re.I | re.S)
    stripped = _HTML_TAG_RE.sub(" ", stripped)
    tokens = _JP_TEXT_RE.findall(stripped)
    return " ".join(tokens).strip()


def _is_static_bml(name: str, text: str) -> bool:
    hay = f"{name} {text}".casefold()
    return any(kw.casefold() in hay for kw in _STATIC_BML_KEYWORDS)


def _pts_seconds(pts: int, base_pts: int) -> float:
    delta = (pts - base_pts) % PTS_WRAP
    if delta > PTS_WRAP // 2:
        delta -= PTS_WRAP
    return max(0.0, delta / PTS_CLOCK)


def _dedup_cues(cues: list[dict[str, Any]], min_gap: float = 4.0) -> list[dict[str, Any]]:
    ordered = sorted(cues, key=lambda c: (float(c["seconds"]), c["source"]))
    out: list[dict[str, Any]] = []
    for cue in ordered:
        sec = float(cue["seconds"])
        if out and cue["source"] == out[-1]["source"] and abs(sec - float(out[-1]["seconds"])) < min_gap:
            if not out[-1].get("label") and cue.get("label"):
                out[-1] = cue
            continue
        out.append(cue)
    return out


def _sync_offset(head: bytes) -> int:
    for off in range(min(TS_PACKET_SIZE, len(head))):
        if head[off] != TS_SYNC_BYTE:
            continue
        ok = True
        for k in range(1, 5):
            idx = off + k * TS_PACKET_SIZE
            if idx < len(head) and head[idx] != TS_SYNC_BYTE:
                ok = False
                break
        if ok:
            return off
    return -1


def parse_ts_pat_pmt(source: Path, scan_limit: int = 8 * 1024 * 1024) -> dict[str, Any]:
    """Read PAT/PMT from an MPEG-TS file and classify video/audio/caption/DSM-CC PIDs."""
    info: dict[str, Any] = {
        "is_ts": False,
        "sync_offset": 0,
        "service_id": None,
        "pmt_pid": None,
        "pcr_pid": None,
        "video_pid": None,
        "video_stream_type": None,
        "audio_pids": [],
        "caption_pids": [],
        "dsmcc_pids": [],
    }
    if not source.is_file():
        return info
    with source.open("rb") as fp:
        head = fp.read(min(4096, max(TS_PACKET_SIZE * 5, 1)))
        sync = _sync_offset(head)
        if sync < 0:
            return info
        info["is_ts"] = True
        info["sync_offset"] = sync
        fp.seek(sync)
        read_bytes = 0
        pat_buf = bytearray()
        pmt_buf = bytearray()
        pmt_pid: int | None = None
        while read_bytes < scan_limit:
            chunk = fp.read(TS_PACKET_SIZE * 512)
            if not chunk:
                break
            usable = len(chunk) - (len(chunk) % TS_PACKET_SIZE)
            if usable <= 0:
                break
            read_bytes += usable
            for i in range(0, usable, TS_PACKET_SIZE):
                pkt = chunk[i : i + TS_PACKET_SIZE]
                if pkt[0] != TS_SYNC_BYTE:
                    continue
                p = _pid(pkt)
                afc = (pkt[3] >> 4) & 3
                if not (afc & 1):
                    continue
                pos = 4 + (1 + pkt[4] if (afc & 2) else 0)
                if pos >= TS_PACKET_SIZE:
                    continue
                if p == 0 and pmt_pid is None:
                    sec = _feed_section(pat_buf, pkt, pos, 0x00)
                    if sec and len(sec) >= 12:
                        for j in range(8, len(sec) - 4, 4):
                            sid = _word(sec, j)
                            if sid != 0:
                                info["service_id"] = sid
                                pmt_pid = _word(sec, j + 2) & 0x1FFF
                                info["pmt_pid"] = pmt_pid
                                break
                elif pmt_pid is not None and p == pmt_pid:
                    sec = _feed_section(pmt_buf, pkt, pos, 0x02)
                    if sec and len(sec) >= 16:
                        info["pcr_pid"] = _word(sec, 8) & 0x1FFF
                        pos_es = 12 + (_word(sec, 10) & 0x0FFF)
                        while pos_es + 5 <= len(sec) - 4:
                            stype = sec[pos_es]
                            ep = _word(sec, pos_es + 1) & 0x1FFF
                            es_len = _word(sec, pos_es + 3) & 0x0FFF
                            if stype in (0x01, 0x02, 0x1B, 0x24) and info["video_pid"] is None:
                                info["video_pid"] = ep
                                info["video_stream_type"] = stype
                            elif stype in (0x03, 0x04, 0x0F, 0x11, 0x81):
                                if ep not in info["audio_pids"]:
                                    info["audio_pids"].append(ep)
                            elif stype == 0x06:
                                if ep not in info["caption_pids"]:
                                    info["caption_pids"].append(ep)
                            elif stype in (0x0B, 0x0C, 0x0D):
                                if ep not in info["dsmcc_pids"]:
                                    info["dsmcc_pids"].append(ep)
                            pos_es += 5 + es_len
                        return info
    return info


def _feed_section(buf: bytearray, pkt: bytes | bytearray, pos: int, wanted_table: int | None = None) -> bytes | None:
    pusi = bool(pkt[1] & 0x40)
    if pusi:
        ptr = pkt[pos]
        pos += 1
        result = None
        if buf and ptr > 0:
            buf.extend(pkt[pos : pos + ptr])
            if len(buf) >= 3:
                slen = 3 + (_word(buf, 1) & 0x0FFF)
                if len(buf) >= slen and (wanted_table is None or buf[0] == wanted_table):
                    result = bytes(buf[:slen])
        buf.clear()
        pos += ptr
        if pos < TS_PACKET_SIZE:
            buf.extend(pkt[pos:])
            if result is None and len(buf) >= 3 and buf[0] != 0xFF:
                slen = 3 + (_word(buf, 1) & 0x0FFF)
                if len(buf) >= slen and (wanted_table is None or buf[0] == wanted_table):
                    result = bytes(buf[:slen])
                    del buf[:slen]
        return result
    if not buf:
        return None
    buf.extend(pkt[pos:])
    if len(buf) >= 3:
        if buf[0] == 0xFF:
            buf.clear()
            return None
        slen = 3 + (_word(buf, 1) & 0x0FFF)
        if len(buf) >= slen:
            if wanted_table is None or buf[0] == wanted_table:
                out = bytes(buf[:slen])
                del buf[:slen]
                return out
            del buf[:slen]
    return None


def inspect_ts_bml(source: Path, *, max_bytes: int = 0) -> dict[str, Any]:
    """Scan an MPEG-TS file for EIT events, DSM-CC BML carousel modules, Stream Events, and captions."""
    pmt = parse_ts_pat_pmt(source)
    empty: dict[str, Any] = {
        "schema": "autocut.bml.v1",
        "is_isdb_ts": False,
        "service_id": pmt.get("service_id"),
        "pids": {
            "pmt": pmt.get("pmt_pid"),
            "pcr": pmt.get("pcr_pid"),
            "video": pmt.get("video_pid"),
            "audio": pmt.get("audio_pids", []),
            "captions": pmt.get("caption_pids", []),
            "dsmcc": pmt.get("dsmcc_pids", []),
        },
        "eit_events": [],
        "bml_modules": [],
        "stream_events": [],
        "bml_transitions": [],
        "caption_cues": [],
        "cut_cues": [],
    }
    if not pmt["is_ts"] or pmt["video_pid"] is None:
        return empty

    video_pid: int = pmt["video_pid"]
    dsmcc_pids = set(pmt["dsmcc_pids"])
    caption_pids = set(pmt["caption_pids"])
    is_isdb = bool(dsmcc_pids or caption_pids)
    empty["is_isdb_ts"] = is_isdb

    watched_pids = dsmcc_pids | {0x12}
    sec_bufs: dict[int, bytearray] = {p: bytearray() for p in watched_pids}
    ddb_blocks: dict[tuple[int, int, int], dict[int, bytes]] = {}
    parsed_modules: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    latest_mod_ver: dict[tuple[int, int], int] = {}
    seen_eit_ids: set[int] = set()
    last_eit_id: int | None = None
    seen_stream_events: set[tuple[int, int]] = set()
    seen_caption_sec: set[int] = set()

    eit_events: list[dict[str, Any]] = []
    bml_transitions: list[dict[str, Any]] = []
    stream_events: list[dict[str, Any]] = []
    caption_cues: list[dict[str, Any]] = []
    cut_cues: list[dict[str, Any]] = []

    base_pts: int | None = None
    cur_sec = 0.0
    read_total = 0

    def handle_section(p: int, sec: bytes) -> None:
        nonlocal last_eit_id, is_isdb
        tid = sec[0]
        if p == 0x12 and tid == 0x4E:
            ev = _parse_eit_section(sec)
            if ev is not None:
                eid = ev["event_id"]
                if eid not in seen_eit_ids:
                    seen_eit_ids.add(eid)
                    eit_events.append({**ev, "seconds": round(cur_sec, 3)})
                if last_eit_id is not None and eid != last_eit_id:
                    cut_cues.append({
                        "seconds": round(cur_sec, 3),
                        "source": "eit",
                        "label": ev["title"],
                        "text": ev["text"][:200],
                    })
                last_eit_id = eid
                is_isdb = True
        elif p in dsmcc_pids and tid == 0x3D and len(sec) >= 20 and sec[8] == 0x11:
            # DSM-CC Stream Event descriptor / trigger section
            event_id = _word(sec, 12)
            key = (p, event_id)
            if key not in seen_stream_events or cur_sec > 0:
                if key not in seen_stream_events:
                    seen_stream_events.add(key)
                    ev_row = {"pid": hex(p), "event_id": event_id, "seconds": round(cur_sec, 3)}
                    stream_events.append(ev_row)
                    if cur_sec > 1.0:
                        cut_cues.append({
                            "seconds": round(cur_sec, 3),
                            "source": "bml_stream_event",
                            "label": f"DSM-CC Event {event_id}",
                            "text": f"PID {hex(p)} event {event_id}",
                        })
        elif p in dsmcc_pids and tid == 0x3C and len(sec) > 26 and sec[8] == 0x11:
            adapt = sec[17]
            off = 20 + adapt
            if off + 6 >= len(sec) - 4:
                return
            mod_id = _word(sec, off)
            mod_ver = sec[off + 2]
            blk_num = _word(sec, off + 4)
            payload = sec[off + 6 : -4]
            mkey = (p, mod_id, mod_ver)
            if mkey in parsed_modules:
                return
            blks = ddb_blocks.setdefault(mkey, {})
            blks[blk_num] = payload
            # Attempt early assembly once block 0 is present and contiguous up to max known block
            max_b = max(blks)
            if len(blks) != max_b + 1:
                return
            blob = b"".join(blks[k] for k in range(max_b + 1))
            # Avoid premature parsing of partial multi-block zlib streams
            if blob[:1] == b"\x78":
                try:
                    zlib.decompress(blob)
                except zlib.error:
                    return
            elif b"DATA_BROADCAST" not in blob:
                return
            items = _parse_bml_module_payload(blob)
            parsed_modules[mkey] = items
            ddb_blocks.pop(mkey, None)
            base_key = (p, mod_id)
            prev_ver = latest_mod_ver.get(base_key)
            latest_mod_ver[base_key] = mod_ver
            dynamic_items = [it for it in items if not it.get("is_static") and it.get("text")]
            if prev_ver is not None and prev_ver != mod_ver and dynamic_items:
                summary = " / ".join(it["text"] for it in dynamic_items[:2])[:220]
                bml_transitions.append({
                    "pid": hex(p),
                    "module_id": hex(mod_id),
                    "prev_version": prev_ver,
                    "version": mod_ver,
                    "seconds": round(cur_sec, 3),
                    "text": summary,
                })
                cut_cues.append({
                    "seconds": round(cur_sec, 3),
                    "source": "bml_module_change",
                    "label": dynamic_items[0].get("name") or f"mod {hex(mod_id)}",
                    "text": summary,
                })

    with source.open("rb") as fp:
        fp.seek(pmt["sync_offset"])
        while True:
            if max_bytes > 0 and read_total >= max_bytes:
                break
            chunk = fp.read(TS_PACKET_SIZE * 512)
            if not chunk:
                break
            usable = len(chunk) - (len(chunk) % TS_PACKET_SIZE)
            if usable <= 0:
                break
            read_total += usable
            for i in range(0, usable, TS_PACKET_SIZE):
                pkt = chunk[i : i + TS_PACKET_SIZE]
                if pkt[0] != TS_SYNC_BYTE:
                    continue
                p = _pid(pkt)
                afc = (pkt[3] >> 4) & 3
                if not (afc & 1):
                    continue
                pos = 4 + (1 + pkt[4] if (afc & 2) else 0)
                if pos >= TS_PACKET_SIZE:
                    continue
                if p == video_pid and (pkt[1] & 0x40):
                    pts = _parse_pes_pts(pkt[pos:])
                    if pts is not None:
                        if base_pts is None:
                            base_pts = pts
                        cur_sec = _pts_seconds(pts, base_pts)
                elif p in watched_pids:
                    buf = sec_bufs[p]
                    # Drain up to multiple sections packed in one TS packet
                    pusi = bool(pkt[1] & 0x40)
                    if pusi:
                        ptr = pkt[pos]
                        pos += 1
                        if buf and ptr > 0:
                            buf.extend(pkt[pos : pos + ptr])
                            while len(buf) >= 3 and buf[0] != 0xFF:
                                slen = 3 + (_word(buf, 1) & 0x0FFF)
                                if len(buf) >= slen:
                                    sec = bytes(buf[:slen])
                                    del buf[:slen]
                                    handle_section(p, sec)
                                else:
                                    break
                        buf.clear()
                        pos += ptr
                    if pos < TS_PACKET_SIZE:
                        buf.extend(pkt[pos:])
                        while len(buf) >= 3:
                            if buf[0] == 0xFF:
                                buf.clear()
                                break
                            slen = 3 + (_word(buf, 1) & 0x0FFF)
                            if len(buf) >= slen:
                                sec = bytes(buf[:slen])
                                del buf[:slen]
                                handle_section(p, sec)
                            else:
                                break
                elif p in caption_pids and (pkt[1] & 0x40):
                    sec_bucket = int(cur_sec)
                    if sec_bucket not in seen_caption_sec and len(caption_cues) < 200:
                        seen_caption_sec.add(sec_bucket)
                        payload = pkt[pos:]
                        txt = _decode_arib_text(payload[14:] if len(payload) > 14 else b"")
                        if _MUSIC_CUE_RE.search(txt):
                            caption_cues.append({"seconds": round(cur_sec, 3), "text": txt[:160]})

    # Summarize decoded BML modules
    bml_modules: list[dict[str, Any]] = []
    for (p, mid, ver), items in sorted(parsed_modules.items()):
        if not items:
            continue
        bml_modules.append({
            "pid": hex(p),
            "module_id": hex(mid),
            "version": ver,
            "is_static": all(it.get("is_static") for it in items),
            "files": [it.get("name") for it in items if it.get("name")][:12],
            "sample_text": next((it.get("text", "") for it in items if it.get("text")), "")[:220],
        })

    empty["is_isdb_ts"] = is_isdb or bool(bml_modules or eit_events)
    empty["eit_events"] = eit_events
    empty["bml_modules"] = bml_modules
    empty["stream_events"] = stream_events
    empty["bml_transitions"] = bml_transitions
    empty["caption_cues"] = caption_cues
    empty["cut_cues"] = _dedup_cues(cut_cues)
    return empty


def _nearest_keyframe(keyframes: list[int], target: int, max_frame: int) -> int:
    if not keyframes:
        return max(0, min(max_frame, target))
    pos = bisect.bisect_left(keyframes, target)
    choices: list[int] = []
    if pos < len(keyframes):
        choices.append(keyframes[pos])
    if pos > 0:
        choices.append(keyframes[pos - 1])
    return min(choices, key=lambda kf: abs(kf - target))


def _frame_for_seconds(index: Any, seconds: float) -> int:
    count = len(index.pts)
    if count <= 1 or index.duration <= 0:
        return 0
    approx = int(round(seconds / index.duration * count))
    return max(0, min(count, approx))


def refine_candidates_with_bml(
    index: Any,
    candidates: list[dict[str, Any]],
    bml_info: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Snap/split detection boundaries using authoritative ISDB-T EIT & BML cues."""
    eit_events = bml_info.get("eit_events") or []
    program_title = eit_events[0].get("title") if eit_events else None
    summary: dict[str, Any] = {
        "is_isdb_ts": bool(bml_info.get("is_isdb_ts")),
        "eit_count": len(eit_events),
        "bml_module_count": len(bml_info.get("bml_modules") or []),
        "stream_event_count": len(bml_info.get("stream_events") or []),
        "bml_transition_count": len(bml_info.get("bml_transitions") or []),
        "cut_cue_count": len(bml_info.get("cut_cues") or []),
        "refined_boundaries": 0,
        "splits_created": 0,
        "program_title": program_title,
    }
    cues = bml_info.get("cut_cues") or []
    if not bml_info.get("is_isdb_ts") or not cues or not candidates:
        return candidates, summary

    frame_count = len(index.pts)
    keyframes = list(index.keyframes or [])
    cue_frames = [
        (cue, _nearest_keyframe(keyframes, _frame_for_seconds(index, float(cue["seconds"])), frame_count))
        for cue in cues
    ]

    # 1. Snap candidate edges within ±12s of a BML/EIT cue.
    updated: list[dict[str, Any]] = []
    for cand in candidates:
        sf = int(cand["suggested_start_frame"])
        ef = int(cand["suggested_end_frame"])
        s_sec = index.seconds(sf)
        e_sec = index.seconds(ef)
        meta = dict(cand.get("custom_metadata") or {})
        ev = list(cand.get("evidence") or [])
        snapped = False
        for cue, cf in cue_frames:
            csec = float(cue["seconds"])
            if abs(csec - s_sec) <= 12.0 and cf < ef:
                sf = cf
                s_sec = index.seconds(sf)
                meta["bml_cue_source"] = cue["source"]
                meta["bml_cue_seconds"] = f"{csec:.2f}"
                if cue.get("label"):
                    meta["bml_label"] = str(cue["label"])[:120]
                snapped = True
                summary["refined_boundaries"] += 1
                break
        for cue, cf in cue_frames:
            csec = float(cue["seconds"])
            if abs(csec - e_sec) <= 12.0 and cf > sf:
                ef = cf
                e_sec = index.seconds(ef)
                meta.setdefault("bml_cue_source", cue["source"])
                meta["bml_end_seconds"] = f"{csec:.2f}"
                snapped = True
                summary["refined_boundaries"] += 1
                break
        if snapped and "bml_cue" not in ev:
            ev.append("bml_cue")
        cand = {
            **cand,
            "suggested_start_frame": sf,
            "suggested_end_frame": ef,
            "start_seconds": round(s_sec, 3),
            "end_seconds": round(e_sec, 3),
            "evidence": ev,
            "custom_metadata": meta,
        }
        updated.append(cand)

    # 2. Split long (>90s) segments at interior strong BML/EIT cues (>25s from both edges).
    strong_sources = {"eit", "bml_stream_event", "bml_module_change"}
    final: list[dict[str, Any]] = []
    for cand in updated:
        sf = int(cand["suggested_start_frame"])
        ef = int(cand["suggested_end_frame"])
        dur = index.seconds(ef) - index.seconds(sf)
        if dur <= 90.0:
            final.append(cand)
            continue
        interior = [
            (cue, cf)
            for cue, cf in cue_frames
            if cue["source"] in strong_sources
            and sf < cf < ef
            and (index.seconds(cf) - index.seconds(sf)) > 25.0
            and (index.seconds(ef) - index.seconds(cf)) > 25.0
        ]
        if not interior:
            final.append(cand)
            continue
        interior.sort(key=lambda pair: pair[1])
        points = [(None, sf)] + interior + [(None, ef)]
        for part_idx in range(len(points) - 1):
            cue_obj, p_start = points[part_idx]
            _, p_end = points[part_idx + 1]
            if p_end <= p_start:
                continue
            part = {
                **cand,
                "id": cand["id"] if part_idx == 0 else f"{cand['id']}-bml{part_idx}",
                "suggested_start_frame": p_start,
                "suggested_end_frame": p_end,
                "start_seconds": round(index.seconds(p_start), 3),
                "end_seconds": round(index.seconds(p_end), 3),
                "evidence": list(set(cand.get("evidence") or []) | ({"bml_cue"} if cue_obj else set())),
                "custom_metadata": {
                    **(cand.get("custom_metadata") or {}),
                    **(
                        {
                            "bml_cue_source": cue_obj["source"],
                            "bml_cue_seconds": f"{float(cue_obj['seconds']):.2f}",
                            "bml_label": str(cue_obj.get("label") or "")[:120],
                        }
                        if cue_obj
                        else {}
                    ),
                },
            }
            if part_idx > 0:
                summary["splits_created"] += 1
            final.append(part)

    return final, summary
