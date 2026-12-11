"""Content-addressed object store and append-only event log, both on SQLite.

Objects are immutable blobs keyed by the SHA-256 of their canonical JSON
encoding. Paths in the namespace are versioned pointers to hashes, so every
write is a new version and nothing is ever overwritten.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
    hash       TEXT PRIMARY KEY,
    type       TEXT NOT NULL,
    body       TEXT NOT NULL,
    meta       TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS names (
    path    TEXT NOT NULL,
    version INTEGER NOT NULL,
    hash    TEXT NOT NULL REFERENCES objects(hash),
    PRIMARY KEY (path, version)
);
CREATE TABLE IF NOT EXISTS events (
    seq  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts   REAL NOT NULL,
    pid  INTEGER,
    kind TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_pid ON events(pid, seq);
"""


def canonical(body: Any) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_body(type_: str, body: Any) -> str:
    return hashlib.sha256(f"{type_}\0{canonical(body)}".encode()).hexdigest()


@dataclass(frozen=True)
class Obj:
    hash: str
    type: str
    body: Any
    meta: dict[str, Any]


@dataclass(frozen=True)
class Event:
    seq: int
    ts: float
    pid: int | None
    kind: str
    data: dict[str, Any]


class Store:
    """Object store, namespace and event log sharing one SQLite database."""

    def __init__(self, path: str = ":memory:") -> None:
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.RLock()

    def close(self) -> None:
        self._db.close()

    # objects -----------------------------------------------------------
    def put(self, type_: str, body: Any, meta: dict[str, Any] | None = None) -> str:
        h = hash_body(type_, body)
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO objects(hash, type, body, meta, created_at) VALUES (?,?,?,?,?)",
                (h, type_, canonical(body), canonical(meta or {}), time.time()),
            )
        return h

    def get(self, h: str) -> Obj:
        with self._lock:
            row = self._db.execute("SELECT hash, type, body, meta FROM objects WHERE hash=?", (h,)).fetchone()
        if row is None:
            raise KeyError(h)
        return Obj(row[0], row[1], json.loads(row[2]), json.loads(row[3]))

    def has(self, h: str) -> bool:
        with self._lock:
            return self._db.execute("SELECT 1 FROM objects WHERE hash=?", (h,)).fetchone() is not None

    # namespace ---------------------------------------------------------
    def bind(self, path: str, h: str) -> int:
        """Point `path` at object `h` as a new version. Returns the version number."""
        if not self.has(h):
            raise KeyError(h)
        with self._lock:
            (cur,) = self._db.execute("SELECT COALESCE(MAX(version), 0) FROM names WHERE path=?", (path,)).fetchone()
            self._db.execute("INSERT INTO names(path, version, hash) VALUES (?,?,?)", (path, cur + 1, h))
        return cur + 1

    def resolve(self, path: str, version: int | None = None) -> str:
        with self._lock:
            if version is None:
                row = self._db.execute(
                    "SELECT hash FROM names WHERE path=? ORDER BY version DESC LIMIT 1", (path,)
                ).fetchone()
            else:
                row = self._db.execute("SELECT hash FROM names WHERE path=? AND version=?", (path, version)).fetchone()
        if row is None:
            raise KeyError(path)
        return row[0]

    def listdir(self, prefix: str) -> list[str]:
        prefix = prefix.rstrip("/") + "/"
        with self._lock:
            rows = self._db.execute(
                "SELECT DISTINCT path FROM names WHERE path LIKE ? ESCAPE '\\' ORDER BY path",
                (prefix.replace("%", "\\%").replace("_", "\\_") + "%",),
            ).fetchall()
        return [r[0] for r in rows]

    # event log ---------------------------------------------------------
    def log(self, kind: str, pid: int | None = None, **data: Any) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO events(ts, pid, kind, data) VALUES (?,?,?,?)",
                (time.time(), pid, kind, canonical(data)),
            )
            return int(cur.lastrowid)

    def events(self, pid: int | None = None, kind: str | None = None) -> Iterator[Event]:
        q, args = "SELECT seq, ts, pid, kind, data FROM events WHERE 1=1", []
        if pid is not None:
            q += " AND pid=?"
            args.append(pid)
        if kind is not None:
            q += " AND kind=?"
            args.append(kind)
        with self._lock:
            rows = self._db.execute(q + " ORDER BY seq", args).fetchall()
        for r in rows:
            yield Event(r[0], r[1], r[2], r[3], json.loads(r[4]))
