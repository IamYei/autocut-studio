"""Local face enrollment, multi-face detection, stage harvesting, and broadcast recognition."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import urllib.request
from pathlib import Path
from time import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from .face_library import FaceLibrary, FaceLibraryError
from .media import FrameIndex, MediaError, read_frame_png


YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_MATCH_THRESHOLD = 0.36
SFACE_MATCH_MARGIN = 0.03

_MODEL_DOWNLOAD_URLS = {
    YUNET_FILENAME: [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    ],
    SFACE_FILENAME: [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
    ],
}


def default_face_models_cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "autocut" / "face-models"


def default_face_library_path() -> Path:
    env_db = os.environ.get("AUTOCUT_FACE_LIBRARY")
    if env_db:
        return Path(env_db).expanduser()
    candidates: list[Path] = []
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "AutoCutStudio" / "faces.db")
    else:
        # .NET Environment.SpecialFolder.LocalApplicationData on macOS/Linux resolves to ~/.local/share
        candidates.append(Path.home() / ".local" / "share" / "AutoCutStudio" / "faces.db")
        if sys.platform == "darwin":
            candidates.append(Path.home() / "Library" / "Application Support" / "AutoCutStudio" / "faces.db")
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0] if candidates else (Path.home() / ".local" / "share" / "AutoCutStudio" / "faces.db")


def resolve_face_models(work_dir: Path | None = None) -> Path | None:
    """Locate YuNet + SFace ONNX model directory across env, workspace, repo, or cache."""
    candidates: list[Path] = []
    env_dir = os.environ.get("AUTOCUT_FACE_MODELS")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    if work_dir is not None:
        candidates.append(work_dir / "face-models")
        candidates.append(work_dir.parent / "face-models")
    repo_root = Path(__file__).resolve().parents[1]
    candidates.extend([
        repo_root / ".autocut-work" / "face-models",
        repo_root / "programs" / "face-models",
        default_face_models_cache_dir(),
    ])
    for folder in candidates:
        if (folder / YUNET_FILENAME).is_file() and (folder / SFACE_FILENAME).is_file():
            return folder
    return None


def download_face_models(target_dir: Path | None = None, *, timeout: int = 120) -> dict:
    """Download official OpenCV Zoo YuNet + SFace ONNX models with mirror fallback."""
    dest = (target_dir or default_face_models_cache_dir()).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    for filename, urls in _MODEL_DOWNLOAD_URLS.items():
        out_path = dest / filename
        if out_path.is_file() and out_path.stat().st_size > 100_000:
            downloaded.append(str(out_path))
            continue
        last_err: Exception | None = None
        for url in urls:
            tmp_path = dest / f"{filename}.part"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "AutoCutStudio/2.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as fh:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                if tmp_path.stat().st_size < 100_000:
                    raise MediaError(f"Downloaded {filename} looks truncated ({tmp_path.stat().st_size} bytes).")
                tmp_path.replace(out_path)
                downloaded.append(str(out_path))
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                tmp_path.unlink(missing_ok=True)
        if last_err is not None:
            raise MediaError(f"Failed to download {filename}: {last_err}")
    # Verify OpenCV loads both models cleanly
    model = FaceModel(dest)
    return {"schema": "autocut.face-models.v1", "models_dir": str(dest), "model_id": model.id, "files": downloaded}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


_MODEL_ID_CACHE: dict[Path, str] = {}


def compute_face_model_id(models: Path) -> str:
    resolved = models.resolve()
    cached = _MODEL_ID_CACHE.get(resolved)
    if cached is not None:
        return cached
    detector = resolved / YUNET_FILENAME
    recognizer = resolved / SFACE_FILENAME
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (detector, recognizer)]
    model_id = "yunet-sface:" + ":".join(hashes)
    _MODEL_ID_CACHE[resolved] = model_id
    return model_id


class FaceModel:
    def __init__(self, models: Path) -> None:
        detector = models / YUNET_FILENAME
        recognizer = models / SFACE_FILENAME
        self.id = compute_face_model_id(models)
        self.detector = cv2.FaceDetectorYN_create(str(detector), "", (320, 320), 0.78, 0.3, 200)
        self.recognizer = cv2.FaceRecognizerSF_create(str(recognizer), "")

    def detect(self, image: np.ndarray, *, min_size: int = 24) -> list[np.ndarray]:
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        if faces is None:
            return []
        eligible = [face for face in faces if min(face[2:4]) >= min_size]
        return sorted(eligible, key=lambda face: (face[0], face[1]))

    def embed(self, image: np.ndarray, face: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        crop = self.recognizer.alignCrop(image, face)
        vec = self.recognizer.feature(crop).ravel().astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec, crop


def indexed_image(source: Path, index: FrameIndex, frame: int) -> np.ndarray:
    output = read_frame_png(source, index, frame)
    image = cv2.imdecode(np.frombuffer(output, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise MediaError("Could not read the requested source frame.")
    return image


def _encode_thumb_b64(crop: np.ndarray, size: int = 96) -> str:
    if crop is None or crop.size == 0:
        return ""
    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", resized)
    return base64.b64encode(png.tobytes()).decode("ascii") if ok else ""


def detect_faces_in_image(model: FaceModel, image: np.ndarray, *, min_size: int = 24) -> list[dict]:
    """Detect all faces in a BGR image and return numbered crops with normalized bounds and PNG thumbnails."""
    height, width = image.shape[:2]
    faces = model.detect(image, min_size=min_size)
    out: list[dict] = []
    for idx, face in enumerate(faces, 1):
        _, crop = model.embed(image, face)
        bounds = [round(float(val / dim), 6) for val, dim in zip(face[:4], (width, height, width, height))]
        conf = round(float(face[-1]), 4) if len(face) >= 15 else 1.0
        out.append({
            "face_number": idx,
            "confidence": conf,
            "area": round(float(face[2] * face[3]), 1),
            "bounds": bounds,
            "thumbnail_b64": _encode_thumb_b64(crop, size=96),
        })
    return out


def enroll(
    library: FaceLibrary, model: FaceModel, image: np.ndarray, person: str, sample: str,
    *, face_number: int | None, source: str, frame: int | None = None, auto_largest: bool = False,
) -> dict:
    faces = model.detect(image)
    if not faces:
        raise FaceLibraryError("No usable faces were detected in the image/frame.")
    if face_number is None and len(faces) != 1:
        if auto_largest:
            selected = int(max(range(len(faces)), key=lambda i: float(faces[i][2] * faces[i][3])))
        else:
            raise FaceLibraryError(
                f"Found {len(faces)} usable faces. For a group image, choose a face with --face (left to right)."
            )
    else:
        selected = 0 if face_number is None else face_number - 1
    if not 0 <= selected < len(faces):
        raise FaceLibraryError("The selected face is outside the usable detection list.")
    vector, crop = model.embed(image, faces[selected])
    ok, png = cv2.imencode(".png", crop)
    if not ok:
        raise FaceLibraryError("Could not save the aligned face sample.")
    rec = library.add_embedding(
        person, vector, sample_id=sample, source=source, frame=frame, face_png=png.tobytes(),
    )
    rec["thumbnail_b64"] = _encode_thumb_b64(crop, size=96)
    return rec


def enroll_stage_samples(
    source: Path,
    index: FrameIndex,
    library: FaceLibrary,
    model: FaceModel,
    person: str,
    start: int,
    end: int,
    *,
    max_samples: int = 6,
    probe_frames: int = 14,
) -> dict:
    """Auto-harvest up to max_samples crisp, diverse face samples from a segment range into the Face Library."""
    if end <= start + 1:
        raise FaceLibraryError("Selected segment is too short to harvest face samples.")
    count = min(max(2, probe_frames), end - start)
    frames = [start + ((2 * n + 1) * (end - start)) // (2 * count) for n in range(count)]

    # Fetch sampled frames concurrently (FFmpeg decode I/O), then run OpenCV DNN on main thread
    def _fetch(frame_idx: int) -> tuple[int, np.ndarray | None]:
        try:
            return frame_idx, indexed_image(source, index, frame_idx)
        except Exception:
            return frame_idx, None

    with ThreadPoolExecutor(max_workers=min(4, len(frames))) as pool:
        decoded_frames = list(pool.map(_fetch, frames))

    candidates: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    for frame, image in decoded_frames:
        if image is None:
            continue
        for face in model.detect(image, min_size=28):
            conf = float(face[-1]) if len(face) >= 15 else 0.9
            if conf < 0.78:
                continue
            area = float(face[2] * face[3])
            vec, crop = model.embed(image, face)
            candidates.append((area * conf, frame, vec, crop))

    if not candidates:
        raise FaceLibraryError("No clear close-up faces found in the selected segment.")

    # Rank largest & sharpest close-ups first, keeping diverse angles (cosine < 0.92 between kept samples)
    candidates.sort(key=lambda item: -item[0])
    chosen_vecs: list[np.ndarray] = []
    enrolled: list[dict] = []
    ts_tag = int(time())
    for score, frame, vec, crop in candidates:
        if len(enrolled) >= max(1, max_samples):
            break
        if any(cosine_similarity(vec, prev) > 0.92 for prev in chosen_vecs):
            continue
        ok, png = cv2.imencode(".png", crop)
        if not ok:
            continue
        sample_id = f"st-{frame}-{ts_tag}-{len(enrolled) + 1}"
        try:
            rec = library.add_embedding(
                person, vec, sample_id=sample_id, source=str(source), frame=frame, face_png=png.tobytes(),
            )
            chosen_vecs.append(vec)
            enrolled.append(rec)
        except FaceLibraryError:
            continue

    return {
        "schema": "autocut.face-enroll-stage.v1",
        "person_id": person,
        "enrolled_count": len(enrolled),
        "added_count": len(enrolled),
        "scanned_frames": len(frames),
        "samples": enrolled,
    }


def identify_range(
    source: Path, index: FrameIndex, library: FaceLibrary, model: FaceModel,
    start: int, end: int, *, samples: int = 8,
    threshold: float = SFACE_MATCH_THRESHOLD, margin: float = SFACE_MATCH_MARGIN,
) -> dict:
    span = index.span(start, end)
    if not 1 <= samples <= 30:
        raise FaceLibraryError("Choose between 1 and 30 source samples.")
    count = min(samples, max(1, end - start))
    frames = [start + ((2 * n + 1) * (end - start)) // (2 * count) for n in range(count)]
    def _fetch(frame_idx: int) -> tuple[int, np.ndarray | None]:
        try:
            return frame_idx, indexed_image(source, index, frame_idx)
        except Exception:
            return frame_idx, None

    with ThreadPoolExecutor(max_workers=min(4, len(frames))) as pool:
        decoded_frames = list(pool.map(_fetch, frames))

    locations, embeddings = [], []
    for frame, image in decoded_frames:
        if image is None:
            continue
        height, width = image.shape[:2]
        for face in model.detect(image):
            vector, _ = model.embed(image, face)
            bounds = [round(float(value / dimension), 6)
                      for value, dimension in zip(face[:4], (width, height, width, height))]
            locations.append((frame, bounds))
            embeddings.append(vector)

    revision, matches = library.match_many(embeddings, threshold=threshold, margin=margin)
    by_person: dict[str, dict[int, dict]] = {}
    for (frame, bounds), ranked in zip(locations, matches):
        if not ranked:
            continue
        top = ranked[0]
        if not top["accepted"] and top["score"] < max(0.32, threshold - 0.03):
            continue
        evidence = by_person.setdefault(top["person_id"], {})
        if frame not in evidence or top["score"] > evidence[frame]["score"]:
            evidence[frame] = {**top, "frame": frame, "bounds": bounds}

    candidates = []
    for person_id, by_frame in by_person.items():
        evidence = list(by_frame.values())
        best = max(evidence, key=lambda match: match["score"])
        accepted_hits = sum(1 for ev in evidence if ev.get("accepted"))
        candidates.append({
            "person_id": person_id,
            "names": best["names"],
            "group": best.get("group"),
            "state": "confirmed" if accepted_hits >= 1 else "needs_review",
            "matched_frames": len(evidence),
            "best_score": best["score"],
            "evidence": evidence,
        })
    candidates.sort(key=lambda item: (-item["matched_frames"], -item["best_score"], item["person_id"]))
    return {
        "schema": "autocut.face-suggestions.v1", "model_id": model.id, "library_revision": revision,
        "source": index.media, "video_stream": index.video["index"], **span,
        "sampled_frames": frames, "usable_face_count": len(locations), "candidates": candidates,
    }


def scan_segments_batch(
    source: Path,
    index: FrameIndex,
    library: FaceLibrary,
    model: FaceModel,
    segments: list[dict],
    *,
    samples_per_segment: int = 6,
) -> dict:
    """Scan all eligible segments in a broadcast against the local Face Library in one command."""
    results: list[dict] = []
    for seg in segments:
        kind = str(seg.get("kind") or "unclassified").lower()
        if kind == "ad":
            continue
        sf = int(seg.get("start_frame", 0))
        ef = int(seg.get("end_frame", 0))
        if ef <= sf + 5:
            continue
        try:
            scan = identify_range(source, index, library, model, sf, ef, samples=samples_per_segment)
        except Exception:
            continue
        cands = scan.get("candidates") or []
        if not cands:
            continue
        top = cands[0]
        # Prefer group name for stages/encores when members belong to a group; individual name for soloists/MCs
        suggested_artist = top.get("group") or (top["names"][0] if top.get("names") else top["person_id"])
        results.append({
            "segment_id": seg.get("id"),
            "kind": kind,
            "suggested_artist": suggested_artist,
            "person_id": top["person_id"],
            "person_name": top["names"][0] if top.get("names") else top["person_id"],
            "group": top.get("group"),
            "best_score": top["best_score"],
            "matched_frames": top["matched_frames"],
            "frame": top["evidence"][0]["frame"] if top.get("evidence") else sf,
            "candidates": cands[:3],
        })
    return {
        "schema": "autocut.face-scan-batch.v1",
        "matched_segments": len(results),
        "results": results,
    }


def match_embeddings_to_library(
    embeddings: list[np.ndarray],
    *,
    library_path: Path | None = None,
    models_dir: Path | None = None,
    model_id: str | None = None,
    threshold: float = SFACE_MATCH_THRESHOLD,
    margin: float = SFACE_MATCH_MARGIN,
) -> list[dict]:
    """Match pre-computed SFace 128-d embeddings against the local FaceLibrary (zero extra decoding)."""
    if not embeddings:
        return []
    sface_vecs = [v for v in embeddings if isinstance(v, np.ndarray) and v.size == 128]
    if not sface_vecs:
        return []
    db_path = library_path or default_face_library_path()
    if not db_path.is_file():
        return []
    resolved_model_id = model_id
    if not resolved_model_id:
        mdir = models_dir or resolve_face_models()
        if mdir is None:
            return []
        try:
            resolved_model_id = compute_face_model_id(mdir)
        except Exception:
            return []
    try:
        lib = FaceLibrary(db_path, model_id=resolved_model_id)
        _, matches = lib.match_many(sface_vecs, threshold=threshold, margin=margin)
    except Exception:
        return []

    by_person: dict[str, dict] = {}
    for ranked in matches:
        if not ranked:
            continue
        top = ranked[0]
        if not top.get("accepted"):
            continue
        pid = top["person_id"]
        entry = by_person.get(pid)
        if entry is None:
            by_person[pid] = {
                "person_id": pid,
                "names": top["names"],
                "group": top.get("group"),
                "hits": 1,
                "best_score": float(top["score"]),
            }
        else:
            entry["hits"] += 1
            entry["best_score"] = max(entry["best_score"], float(top["score"]))
    ranked_people = sorted(by_person.values(), key=lambda r: (-r["hits"], -r["best_score"], r["person_id"]))
    return ranked_people


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="Local SQLite database")
    parser.add_argument("--models", type=Path, help="Directory containing YuNet and SFace ONNX files")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    actions.add_parser("download-models")
    for name in ("add-person", "edit-person"):
        person = actions.add_parser(name)
        person.add_argument("person")
        person.add_argument("names", nargs="+")
        person.add_argument("--group")
    merge = actions.add_parser("merge")
    merge.add_argument("person")
    merge.add_argument("target")
    remove = actions.add_parser("remove")
    remove.add_argument("kind", choices=("person", "sample"))
    remove.add_argument("identifier")
    for name in ("enroll-image", "enroll-frame", "enroll-stage", "detect-frame", "detect-image", "scan", "scan-all"):
        action = actions.add_parser(name)
        action.add_argument("source", type=Path)
        if name in ("enroll-image", "enroll-frame"):
            action.add_argument("person")
            action.add_argument("sample")
            action.add_argument("--face", type=int)
            action.add_argument("--auto-largest", action="store_true")
        if name == "enroll-stage":
            action.add_argument("person")
            action.add_argument("--start-frame", required=True, type=int)
            action.add_argument("--end-frame", required=True, type=int)
            action.add_argument("--max-samples", default=6, type=int)
        if name not in ("enroll-image", "detect-image"):
            action.add_argument("--work", required=True, type=Path)
            action.add_argument("--video-stream", type=int)
        if name in ("enroll-frame", "detect-frame"):
            action.add_argument("--frame", required=True, type=int)
        if name == "scan":
            action.add_argument("--start-frame", required=True, type=int)
            action.add_argument("--end-frame", required=True, type=int)
            action.add_argument("--samples", default=8, type=int)
        if name == "scan-all":
            action.add_argument("--manifest", required=True, type=Path)
            action.add_argument("--samples", default=6, type=int)
    args = parser.parse_args()
    try:
        result = run(args)
    except (OSError, ValueError, MediaError, cv2.error, sqlite3.Error, subprocess.CalledProcessError) as exc:
        print(f"AutoCut faces: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _load_image_bgr(source: Path) -> np.ndarray:
    with Image.open(source) as original:
        preview = ImageOps.exif_transpose(original).convert("RGB")
        preview.thumbnail((1280, 1280))
        return cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2BGR)


def run(args: argparse.Namespace) -> dict:
    if args.action == "download-models":
        return download_face_models(args.models)

    models_dir = args.models or resolve_face_models(getattr(args, "work", None))
    if models_dir is None:
        raise FaceLibraryError("Face recognition models (YuNet + SFace) were not found. Run download-models first.")
    model = FaceModel(models_dir)

    if args.action == "detect-image":
        source = args.source.resolve(strict=True)
        image = _load_image_bgr(source)
        return {"schema": "autocut.face-detections.v1", "faces": detect_faces_in_image(model, image)}

    if args.action == "detect-frame":
        from .service import LocalBackend

        source = args.source.resolve(strict=True)
        backend = LocalBackend(source, args.work, video_stream=args.video_stream)
        image = indexed_image(source, backend.index, args.frame)
        return {
            "schema": "autocut.face-detections.v1",
            "frame": args.frame,
            "faces": detect_faces_in_image(model, image),
        }

    library_path = args.library or default_face_library_path()
    library = FaceLibrary(library_path, model_id=model.id)
    if args.action == "list":
        return library.catalog()
    if args.action in {"add-person", "edit-person"}:
        return library.add_person(args.person, args.names, args.group, edit=args.action == "edit-person")
    if args.action == "merge":
        return library.merge(args.person, args.target)
    if args.action == "remove":
        return library.remove(args.identifier, person=args.kind == "person")

    source = args.source.resolve(strict=True)
    if args.action == "enroll-image":
        image = _load_image_bgr(source)
        return enroll(
            library, model, image, args.person, args.sample,
            face_number=args.face, source=str(source), auto_largest=bool(getattr(args, "auto_largest", False)),
        )

    from .service import LocalBackend

    backend = LocalBackend(source, args.work, video_stream=args.video_stream)
    if args.action == "scan":
        return identify_range(
            source, backend.index, library, model,
            args.start_frame, args.end_frame, samples=args.samples,
        )
    if args.action == "scan-all":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        segments = manifest.get("segments") if isinstance(manifest, dict) else manifest
        return scan_segments_batch(
            source, backend.index, library, model,
            segments if isinstance(segments, list) else [], samples_per_segment=args.samples,
        )
    if args.action == "enroll-stage":
        return enroll_stage_samples(
            source, backend.index, library, model, args.person,
            args.start_frame, args.end_frame, max_samples=args.max_samples,
        )
    image = indexed_image(source, backend.index, args.frame)
    return enroll(
        library, model, image, args.person, args.sample,
        face_number=args.face, source=str(source), frame=args.frame,
        auto_largest=bool(getattr(args, "auto_largest", False)),
    )


if __name__ == "__main__":
    sys.exit(main())
