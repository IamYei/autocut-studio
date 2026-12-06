"""Optional local face enrollment and review suggestions for indexed media."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .face_library import FaceLibrary, FaceLibraryError
from .media import FrameIndex, MediaError, read_frame_png


YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_MATCH_THRESHOLD = 0.36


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
        Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "autocut" / "face-models",
    ])
    for folder in candidates:
        if (folder / YUNET_FILENAME).is_file() and (folder / SFACE_FILENAME).is_file():
            return folder
    return None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class FaceModel:
    def __init__(self, models: Path) -> None:
        detector = models / YUNET_FILENAME
        recognizer = models / SFACE_FILENAME
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (detector, recognizer)]
        self.id = "yunet-sface:" + ":".join(hashes)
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


def enroll(
    library: FaceLibrary, model: FaceModel, image: np.ndarray, person: str, sample: str,
    *, face_number: int | None, source: str, frame: int | None = None,
) -> dict:
    faces = model.detect(image)
    if face_number is None and len(faces) != 1:
        raise FaceLibraryError(
            f"Found {len(faces)} usable faces. For a group image, choose a face with --face (left to right)."
        )
    selected = 0 if face_number is None else face_number - 1
    if not 0 <= selected < len(faces):
        raise FaceLibraryError("The selected face is outside the usable detection list.")
    vector, crop = model.embed(image, faces[selected])
    ok, png = cv2.imencode(".png", crop)
    if not ok:
        raise FaceLibraryError("Could not save the aligned face sample.")
    return library.add_embedding(
        person, vector, sample_id=sample, source=source, frame=frame, face_png=png.tobytes(),
    )


def identify_range(
    source: Path, index: FrameIndex, library: FaceLibrary, model: FaceModel,
    start: int, end: int, *, samples: int = 8,
) -> dict:
    span = index.span(start, end)
    if not 1 <= samples <= 30:
        raise FaceLibraryError("Choose between 1 and 30 source samples.")
    count = min(samples, end - start)
    frames = [start + ((2 * n + 1) * (end - start)) // (2 * count) for n in range(count)]
    locations, embeddings = [], []
    for frame in frames:
        image = indexed_image(source, index, frame)
        height, width = image.shape[:2]
        for face in model.detect(image):
            vector, _ = model.embed(image, face)
            bounds = [round(float(value / dimension), 6)
                      for value, dimension in zip(face[:4], (width, height, width, height))]
            locations.append((frame, bounds))
            embeddings.append(vector)

    revision, matches = library.match_many(embeddings)
    by_person: dict[str, dict[int, dict]] = {}
    for (frame, bounds), ranked in zip(locations, matches):
        if not ranked or not ranked[0]["accepted"]:
            continue
        match = ranked[0]
        evidence = by_person.setdefault(match["person_id"], {})
        if frame not in evidence or match["score"] > evidence[frame]["score"]:
            evidence[frame] = {**match, "frame": frame, "bounds": bounds}

    candidates = []
    for person_id, by_frame in by_person.items():
        evidence = list(by_frame.values())
        best = max(evidence, key=lambda match: match["score"])
        candidates.append({
            "person_id": person_id, "names": best["names"], "state": "needs_review",
            "matched_frames": len(evidence), "best_score": best["score"], "evidence": evidence,
        })
    candidates.sort(key=lambda item: (-item["matched_frames"], -item["best_score"], item["person_id"]))
    return {
        "schema": "autocut.face-suggestions.v1", "model_id": model.id, "library_revision": revision,
        "source": index.media, "video_stream": index.video["index"], **span,
        "sampled_frames": frames, "usable_face_count": len(locations), "candidates": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Local SQLite database")
    parser.add_argument("--models", type=Path, required=True, help="Directory containing YuNet and SFace ONNX files")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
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
    for name in ("enroll-image", "enroll-frame", "scan"):
        action = actions.add_parser(name)
        action.add_argument("source", type=Path)
        if name != "scan":
            action.add_argument("person")
            action.add_argument("sample")
            action.add_argument("--face", type=int)
        if name != "enroll-image":
            action.add_argument("--work", required=True, type=Path)
            action.add_argument("--video-stream", type=int)
        if name == "enroll-frame":
            action.add_argument("--frame", required=True, type=int)
        if name == "scan":
            action.add_argument("--start-frame", required=True, type=int)
            action.add_argument("--end-frame", required=True, type=int)
            action.add_argument("--samples", default=8, type=int)
    args = parser.parse_args()
    try:
        result = run(args)
    except (OSError, ValueError, MediaError, cv2.error, sqlite3.Error, subprocess.CalledProcessError) as exc:
        print(f"AutoCut faces: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def run(args: argparse.Namespace) -> dict:
    model = FaceModel(args.models)
    library = FaceLibrary(args.library, model_id=model.id)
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
        with Image.open(source) as original:
            preview = ImageOps.exif_transpose(original).convert("RGB")
            preview.thumbnail((1280, 1280))
            image = cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2BGR)
        return enroll(library, model, image, args.person, args.sample,
                      face_number=args.face, source=str(source))

    from .service import LocalBackend

    backend = LocalBackend(source, args.work, video_stream=args.video_stream)
    if args.action == "scan":
        return identify_range(source, backend.index, library, model,
                              args.start_frame, args.end_frame, samples=args.samples)
    image = indexed_image(source, backend.index, args.frame)
    return enroll(library, model, image, args.person, args.sample, face_number=args.face,
                  source=str(source), frame=args.frame)


if __name__ == "__main__":
    sys.exit(main())
