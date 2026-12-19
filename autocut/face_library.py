"""Transactional local catalog of artists and face samples."""

from __future__ import annotations

import base64
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Iterable

import numpy as np


class FaceLibraryError(ValueError):
    pass


def _unit(vector: Iterable[float]) -> np.ndarray:
    value = np.asarray(list(vector), dtype=np.float64)
    if value.ndim != 1 or not value.size or not np.isfinite(value).all():
        raise FaceLibraryError("Face embeddings must be finite, nonempty vectors.")
    norm = np.linalg.norm(value)
    if not np.isfinite(norm) or norm < 1e-8:
        raise FaceLibraryError("Invalid face embedding magnitude.")
    return (value / norm).astype("<f4")


class FaceLibrary:
    def __init__(self, path: Path, *, model_id: str = "external") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.model_id = model_id
        with self._connection(write=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            version = db.execute("SELECT value FROM metadata WHERE key = 'schema'").fetchone()
            if version is None:
                db.execute("INSERT INTO metadata VALUES ('schema', '1'), ('model', ?), ('revision', '0')",
                           (model_id,))
                db.execute("""CREATE TABLE people (
                    id TEXT PRIMARY KEY, names TEXT NOT NULL, group_name TEXT
                )""")
                db.execute("""CREATE TABLE samples (
                    id TEXT PRIMARY KEY, person_id TEXT NOT NULL REFERENCES people(id) ON DELETE CASCADE,
                    vector BLOB NOT NULL, source TEXT, frame INTEGER, confirmed INTEGER NOT NULL,
                    face_png BLOB
                )""")
            elif version[0] != "1":
                raise FaceLibraryError("Unsupported face library schema.")
            elif db.execute("SELECT value FROM metadata WHERE key = 'model'").fetchone()[0] != model_id:
                raise FaceLibraryError("Face library model does not match the requested model.")

    @contextmanager
    def _connection(self, *, write: bool = False):
        with closing(sqlite3.connect(self.path, isolation_level=None)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA secure_delete = ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    @staticmethod
    def _person(row: tuple) -> dict:
        return {"id": row[0], "names": json.loads(row[1]), "group": row[2]}

    @staticmethod
    def _changed(db: sqlite3.Connection) -> None:
        db.execute("UPDATE metadata SET value = value + 1 WHERE key = 'revision'")

    def catalog(self) -> dict:
        with self._connection() as db:
            revision = int(db.execute("SELECT value FROM metadata WHERE key = 'revision'").fetchone()[0])
            people = [self._person(row) for row in db.execute("SELECT * FROM people ORDER BY id")]
            samples = [
                {"id": sid, "person_id": pid, "source": source, "frame": frame, "confirmed": bool(confirmed)}
                for sid, pid, source, frame, confirmed in db.execute(
                    "SELECT id, person_id, source, frame, confirmed FROM samples ORDER BY id"
                )
            ]
            thumb_rows = db.execute(
                "SELECT person_id, face_png FROM samples WHERE face_png IS NOT NULL ORDER BY rowid DESC"
            ).fetchall()
        thumbs: dict[str, str] = {}
        for pid, blob in thumb_rows:
            if pid not in thumbs and blob:
                thumbs[pid] = base64.b64encode(bytes(blob)).decode("ascii")
        counts: dict[str, int] = {}
        for s in samples:
            counts[s["person_id"]] = counts.get(s["person_id"], 0) + 1
        for p in people:
            p["sample_count"] = counts.get(p["id"], 0)
            if p["id"] in thumbs:
                p["thumbnail_b64"] = thumbs[p["id"]]
        return {"model_id": self.model_id, "revision": revision, "people": people, "samples": samples}

    def add_person(
        self, person_id: str, names: Iterable[str], group: str | None = None, *, edit: bool = False,
    ) -> dict:
        names = list(dict.fromkeys(name.strip() for name in names if name.strip()))
        if not person_id.strip() or not names:
            raise FaceLibraryError("A person needs an ID and at least one name.")
        with self._connection(write=True) as db:
            data = json.dumps(names, ensure_ascii=False)
            if edit:
                if not db.execute("UPDATE people SET names = ?, group_name = ? WHERE id = ?",
                                  (data, group, person_id)).rowcount:
                    raise FaceLibraryError(f"Unknown person: {person_id}")
            elif not db.execute("INSERT OR IGNORE INTO people VALUES (?, ?, ?)",
                                (person_id, data, group)).rowcount:
                raise FaceLibraryError(f"Person already exists: {person_id}")
            self._changed(db)
        return {"id": person_id, "names": names, "group": group}

    def add_embedding(
        self, person_id: str, embedding: Iterable[float], *, sample_id: str,
        source: str | None = None, frame: int | None = None, confirmed: bool = True,
        face_png: bytes | None = None,
    ) -> dict:
        if not sample_id.strip():
            raise FaceLibraryError("A sample needs an ID.")
        vector = _unit(embedding).tobytes()
        with self._connection(write=True) as db:
            if not db.execute("SELECT 1 FROM people WHERE id = ?", (person_id,)).fetchone():
                raise FaceLibraryError(f"Unknown person: {person_id}")
            dimension = db.execute("SELECT length(vector) FROM samples LIMIT 1").fetchone()
            if dimension and dimension[0] != len(vector):
                raise FaceLibraryError("Face embedding dimensions do not match the library.")
            if not db.execute("INSERT OR IGNORE INTO samples VALUES (?, ?, ?, ?, ?, ?, ?)",
                              (sample_id, person_id, vector, source, frame, confirmed, face_png)).rowcount:
                raise FaceLibraryError(f"Face sample already exists: {sample_id}")
            self._changed(db)
        return {"id": sample_id, "person_id": person_id, "source": source,
                "frame": frame, "confirmed": bool(confirmed)}

    def merge(self, source_id: str, target_id: str) -> dict:
        with self._connection(write=True) as db:
            rows = {row[0]: self._person(row) for row in db.execute(
                "SELECT * FROM people WHERE id IN (?, ?)", (source_id, target_id)
            )}
            if len(rows) != 2:
                raise FaceLibraryError("Source and target must be distinct existing people.")
            target = rows[target_id]
            target["names"] = list(dict.fromkeys(target["names"] + rows[source_id]["names"]))
            db.execute("UPDATE people SET names = ? WHERE id = ?",
                       (json.dumps(target["names"], ensure_ascii=False), target_id))
            db.execute("UPDATE samples SET person_id = ? WHERE person_id = ?", (target_id, source_id))
            db.execute("DELETE FROM people WHERE id = ?", (source_id,))
            self._changed(db)
        return target

    def remove(self, identifier: str, *, person: bool = False) -> dict:
        with self._connection(write=True) as db:
            query = "DELETE FROM people WHERE id = ?" if person else "DELETE FROM samples WHERE id = ?"
            if not db.execute(query, (identifier,)).rowcount:
                raise FaceLibraryError(f"Unknown ID: {identifier}")
            self._changed(db)
        return {"removed": identifier}

    def match_many(
        self, embeddings: Iterable[Iterable[float]], *, threshold: float = .45, margin: float = .07,
    ) -> tuple[int, list[list[dict]]]:
        queries = list(embeddings)
        with self._connection() as db:
            revision = int(db.execute("SELECT value FROM metadata WHERE key = 'revision'").fetchone()[0])
            rows = db.execute("""SELECT people.id, people.names, people.group_name, samples.id, samples.vector
                FROM samples JOIN people ON people.id = samples.person_id
                WHERE samples.confirmed = 1 ORDER BY people.id, samples.id""").fetchall()
        if not rows:
            return revision, [[] for _ in queries]
        vectors = np.stack([np.frombuffer(row[4], dtype="<f4") for row in rows])
        matches = []
        for item in queries:
            query = _unit(item)
            if query.size != vectors.shape[1]:
                raise FaceLibraryError("Face embedding dimensions do not match the library.")
            best = {}
            for (person_id, names, group_name, sample_id, _), score in zip(rows, vectors @ query):
                if person_id not in best or score > best[person_id]["score"]:
                    best[person_id] = {
                        "person_id": person_id, "names": json.loads(names),
                        "group": group_name, "sample_id": sample_id,
                        "score": float(np.clip(score, -1, 1)),
                    }
            ranked = sorted(best.values(), key=lambda match: (-match["score"], match["person_id"]))
            lead = ranked[0]["score"] - ranked[1]["score"] if len(ranked) > 1 else 2
            for index, match in enumerate(ranked[:5]):
                match["accepted"] = index == 0 and match["score"] >= threshold and lead >= margin
                match["score"] = round(match["score"], 6)
            matches.append(ranked[:5])
        return revision, matches
