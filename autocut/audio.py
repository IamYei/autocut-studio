"""Short-window audio evidence on the source video timeline."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .media import FrameIndex, MediaError, bounded_input, ffmpeg, source_identity, write_json

SAMPLE_RATE = 8000
WINDOW_SAMPLES = SAMPLE_RATE // 10
AUDIO_BACKENDS = ("auto", "apple", "yamnet")
YAMNET_MODEL = Path(__file__).resolve().parents[1] / "programs" / "yamnet-audio.onnx"


def transcribe_window(source: Path, index: FrameIndex, start: int, stop: int, model: Path) -> list[dict]:
    """Return local Korean speech segments relative to the selected video frame."""
    executable = shutil.which("whisper-cli")
    if not executable or not model.is_file():
        raise MediaError("Speech analysis requires whisper-cli and a local multilingual Whisper model.")
    first = float(index.timestamp(start) * index.time_base)
    last = float(index.timestamp(stop) * index.time_base)
    with tempfile.TemporaryDirectory(prefix="autocut-speech-") as folder:
        base = Path(folder) / "speech"
        sound = base.with_suffix(".wav")
        ffmpeg(
            *bounded_input(source, index, start, stop), "-map", f"0:{index.audio[0]['index']}", "-vn",
            "-af", f"atrim=start={first:.9f}:end={last:.9f},asetpts=PTS-{first:.9f}/TB,"
                   "aresample=16000:async=1:first_pts=0",
            "-ac", "1", "-c:a", "pcm_s16le", str(sound),
        )
        process = subprocess.run([
            executable, "-m", str(model), "-f", str(sound), "-l", "ko", "-oj", "-of", str(base),
            "-ml", "45", "-sow", "-np", "-ng",
        ], capture_output=True, text=True)
        if process.returncode or not base.with_suffix(".json").is_file():
            raise MediaError(f"Korean speech analysis failed: {process.stderr.strip().splitlines()[-1:]}")
        return json.loads(base.with_suffix(".json").read_text(encoding="utf-8-sig"))["transcription"]


def read_envelope(source: Path, index: FrameIndex, workspace: Path) -> np.ndarray:
    if not index.audio:
        return np.array([], dtype=np.float32)
    track = index.audio[0]
    expected = {"version": 1, "source": index.media, "video_start_pts": index.pts[0],
                "video_time_base": str(index.time_base), "audio_stream": track["index"]}
    path = workspace / "audio-envelope.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8-sig"))
        if cached.get("settings") == expected:
            return np.asarray(cached["rms"], dtype=np.float32)

    origin = float(index.pts[0] * index.time_base)
    command = [
        "ffmpeg", "-hide_banner", "-v", "error", "-xerror", "-nostdin", "-copyts",
        "-i", str(source), "-map", f"0:{track['index']}", "-vn",
        "-af", f"asetpts=PTS-({origin:.9f})/TB,aresample={SAMPLE_RATE}:async=1:first_pts=0",
        "-ac", "1", "-c:a", "pcm_s16le", "-f", "s16le", "-",
    ]
    blocks = []
    bytes_per_window = WINDOW_SAMPLES * 2
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        while data := process.stdout.read(bytes_per_window * 300):
            samples = np.frombuffer(data[:len(data) // bytes_per_window * bytes_per_window], dtype="<i2")
            if samples.size:
                windows = samples.astype(np.float32).reshape(-1, WINDOW_SAMPLES)
                blocks.append(np.sqrt(np.mean(windows * windows, axis=1)))
        if process.wait():
            raise MediaError("FFmpeg failed while analyzing audio.")
    if source_identity(source) != index.media:
        raise MediaError("Source changed during audio analysis.")
    rms = np.concatenate(blocks) if blocks else np.array([], dtype=np.float32)
    rms = np.round(rms, 2)
    write_json(path, {"settings": expected, "rms": rms.tolist()})
    return rms


def resolve_audio_backend(backend: str) -> str:
    if backend not in AUDIO_BACKENDS:
        raise MediaError(f"Unknown audio backend: {backend}")
    apple_available = sys.platform == "darwin" and shutil.which("swiftc") is not None
    if backend == "apple" and not apple_available:
        raise MediaError("Apple SoundAnalysis requires macOS and swiftc.")
    if backend == "auto":
        return "apple" if apple_available else "yamnet"
    return backend


def _swift_binary_path(source_file: Path, fallback_dir: Path, name: str) -> Path:
    digest = hashlib.sha256(source_file.read_bytes()).hexdigest()[:16]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "autocut" / "bin"
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        return cache_root / f"{name}-{digest}"
    except OSError:
        fallback_dir.mkdir(parents=True, exist_ok=True)
        return fallback_dir / name


def _cache_rms_from_pcm16(pcm_bytes: bytes, sample_rate: int, source: Path, index: FrameIndex, workspace: Path) -> None:
    if not index.audio or not pcm_bytes:
        return
    track = index.audio[0]
    path = workspace / "audio-envelope.json"
    expected = {"version": 1, "source": index.media, "video_start_pts": index.pts[0],
                "video_time_base": str(index.time_base), "audio_stream": track["index"]}
    if path.exists():
        try:
            if json.loads(path.read_text(encoding="utf-8-sig")).get("settings") == expected:
                return
        except (OSError, ValueError):
            pass
    samples = np.frombuffer(pcm_bytes[:(len(pcm_bytes) // 2) * 2], dtype="<i2")
    if sample_rate == 16000:
        samples = samples[::2]
    usable = (samples.size // WINDOW_SAMPLES) * WINDOW_SAMPLES
    if usable <= 0:
        return
    windows = samples[:usable].astype(np.float32).reshape(-1, WINDOW_SAMPLES)
    rms = np.round(np.sqrt(np.mean(windows * windows, axis=1)), 2)
    write_json(path, {"settings": expected, "rms": rms.tolist()})


def classify_sound(source: Path, index: FrameIndex, workspace: Path, *, backend: str = "auto") -> np.ndarray:
    """Classify audio on the video clock before inspecting candidate graphics."""
    if not index.audio:
        raise MediaError("Audio-first detection needs an audio track.")
    selected = resolve_audio_backend(backend)
    if selected == "yamnet":
        return classify_portable_sound(source, index, workspace)
    code = Path(__file__).with_name("sound_analysis.swift")
    workspace.mkdir(parents=True, exist_ok=True)
    binary = _swift_binary_path(code, workspace, "sound-analysis")
    cache = workspace / "sound-analysis.json"
    settings = {"source": index.media, "audio_stream": index.audio[0]["index"],
                "origin": index.pts[0], "time_base": str(index.time_base),
                "classifier": "SoundAnalysis.version1", "revision": 1}
    if cache.is_file():
        data = json.loads(cache.read_text(encoding="utf-8-sig"))
        if data.get("settings") == settings:
            return np.asarray(data["windows"], dtype=np.float64)
    if not binary.exists():
        tmp_bin = binary.with_name(f"{binary.name}.{os.getpid()}.tmp")
        subprocess.run(["swiftc", "-O", str(code), "-o", str(tmp_bin)], check=True)
        os.replace(tmp_bin, binary)
    origin = float(index.pts[0] * index.time_base)
    with tempfile.TemporaryDirectory(prefix="autocut-audio-") as folder:
        wave = Path(folder) / "track.wav"
        ffmpeg("-copyts", "-i", str(source), "-map", f"0:{settings['audio_stream']}", "-vn",
               "-af", f"asetpts=PTS-({origin:.9f})/TB,aresample=16000:async=1:first_pts=0",
               "-ac", "1", "-c:a", "pcm_s16le", str(wave))
        _cache_rms_from_pcm16(wave.read_bytes()[44:], 16000, source, index, workspace)
        output = subprocess.check_output([str(binary), str(wave)], text=True, encoding="utf-8")
    windows = []
    for line in output.splitlines():
        row = json.loads(line)
        labels = row["labels"]
        windows.append([row["start"] + row["duration"] / 2, labels.get("music", 0),
                        labels.get("speech", 0), labels.get("singing", 0),
                        max(labels.get(k, 0) for k in ("crowd", "cheering", "applause"))])
    if not windows or source_identity(source) != index.media:
        raise MediaError("Audio classification returned no usable windows for this source.")
    write_json(cache, {"settings": settings, "windows": windows})
    return np.asarray(windows, dtype=np.float64)


def classify_portable_sound(source: Path, index: FrameIndex, workspace: Path) -> np.ndarray:
    from .yamnet import RATE, classify, timeline_scores

    if not YAMNET_MODEL.is_file():
        raise MediaError("The YAMNet audio model is missing from programs/yamnet-audio.onnx.")
    model = YAMNET_MODEL.read_bytes()
    stream = index.audio[0]["index"]
    settings = {"source": index.media, "audio_stream": stream, "origin": index.pts[0],
                "time_base": str(index.time_base), "model_sha256": hashlib.sha256(model).hexdigest(), "revision": 1}
    cache = workspace / "yamnet-audio.json"
    if cache.is_file():
        data = json.loads(cache.read_text(encoding="utf-8-sig"))
        if data.get("settings") == settings:
            return np.asarray(data["windows"], dtype=np.float64)

    origin = float(index.pts[0] * index.time_base)
    pcm = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-copyts", "-i", str(source),
        "-map", f"0:{stream}", "-vn", "-af", f"asetpts=PTS-({origin:.9f})/TB,aresample={RATE}:async=1:first_pts=0",
        "-ac", "1", "-c:a", "pcm_s16le", "-f", "s16le", "-",
    ])
    samples = np.frombuffer(pcm, dtype="<i2")
    if not samples.size:
        raise MediaError("Audio classification requires nonempty audio.")
    _cache_rms_from_pcm16(pcm, RATE, source, index, workspace)
    centers, scores = classify(samples, model)
    windows = timeline_scores(centers, scores, min(index.duration, len(samples) / RATE))
    if not np.isfinite(windows).all() or source_identity(source) != index.media:
        raise MediaError("Audio classification returned no usable windows for this source.")
    write_json(cache, {"settings": settings, "windows": windows.tolist()})
    return windows


def quiet_db(envelope: np.ndarray, second: float) -> float | None:
    center = round(second * SAMPLE_RATE / WINDOW_SAMPLES - 0.5)
    if center < 2 or center + 2 >= len(envelope):
        return None
    reference = float(np.median(envelope[max(0, center - 100):center + 101]))
    if reference < 8:
        return None
    nearby = float(np.median(envelope[center - 2:center + 3]))
    db = 20 * np.log10((reference + 1) / (nearby + 1))
    return round(float(np.clip(db, -4, 18)), 2)
