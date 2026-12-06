"""Workspace paths, atomic artifacts and a crash-recoverable stage ledger."""

import hashlib
import json
import os
import sqlite3
import stat
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path.cwd()
# Child processes (ffmpeg, ffprobe, nvidia-smi, workers) must not open console windows
# when the pipeline is driven from the windowless GUI.
NO_WINDOW = getattr(__import__("subprocess"), "CREATE_NO_WINDOW", 0)
if Path(__file__).absolute().parent.parent != ROOT:
    raise RuntimeError("Launch from the project root")


def offline():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYANNOTE_METRICS_ENABLED="0",
        DO_NOT_TRACK="1",
    )

    def reject(event, args):
        if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
            raise PermissionError("Networking is disabled during local inference")

    sys.addaudithook(reject)


def local(name):
    path = Path(name)
    if path.is_absolute():
        path = path.relative_to(ROOT)
    if path.anchor or ".." in path.parts:
        raise ValueError("Rooted or traversing path rejected")
    current = ROOT
    for part in path.parts:
        if (
            part in {"..", "."}
            or ":" in part
            or part.endswith((" ", "."))
            or Path(part).is_reserved()
        ):
            raise ValueError(f"Unsafe path: {part}")
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError(f"Link rejected: {current}")
    if not current.resolve().is_relative_to(ROOT):
        raise ValueError("Path escaped project")
    return current


@contextmanager
def atomic(name):
    target = local(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic(path) as tmp:
        tmp.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )


def read_json(path):
    return json.loads(local(path).read_text(encoding="utf-8-sig"))


def write_changed(path, value):
    if local(path).is_file():
        try:
            if read_json(path) == value:
                return
        except (ValueError, UnicodeError):
            pass
    write_json(path, value)


def digest(path):
    with local(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def database(path):
    db = sqlite3.connect(local(path))
    db.executescript("""
        CREATE TABLE IF NOT EXISTS sources(id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT UNIQUE, signature TEXT, duration REAL);
        CREATE TABLE IF NOT EXISTS stages(path TEXT PRIMARY KEY, hash TEXT);
        CREATE TABLE IF NOT EXISTS speakers(id INTEGER PRIMARY KEY AUTOINCREMENT);
        CREATE TABLE IF NOT EXISTS assignment(node TEXT PRIMARY KEY, speaker INTEGER NOT NULL, final INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS speaker_stats(speaker INTEGER PRIMARY KEY, seconds REAL, sample_count INTEGER);
        CREATE TABLE IF NOT EXISTS candidate_pairs(speaker_a INTEGER, speaker_b INTEGER, cosine REAL,
            PRIMARY KEY(speaker_a,speaker_b));
    """)
    columns = {row[1] for row in db.execute("PRAGMA table_info(assignment)")}
    if "final" not in columns:
        # Databases from before provisional IDs treated every assignment as final.
        with db:
            db.execute("ALTER TABLE assignment ADD COLUMN final INTEGER NOT NULL DEFAULT 1")
    return db


_STAGE_HASHES = {}  # file -> (size, mtime_ns, file index, sha256), for this process only


def stage_digest(path, fresh=False):
    """sha256 of a stage artifact, re-read only when the file's size, mtime or identity changed.

    A run checks each finished chunk's artifacts several times; this hashes each one once per
    process. Every new process (each run, resume or export) still hashes every artifact afresh.
    """
    target = local(path)
    info = target.stat()
    key = (info.st_size, info.st_mtime_ns, info.st_ino)
    cached = _STAGE_HASHES.get(str(target))
    if not fresh and cached and cached[0] == key:
        return cached[1]
    value = digest(target)
    _STAGE_HASHES[str(target)] = (key, value)
    return value


def complete(db, path):
    row = db.execute("SELECT hash FROM stages WHERE path=?", (str(path),)).fetchone()
    return bool(row and local(path).is_file() and stage_digest(path) == row[0])


def commit_stage(db, path, dependents=(), frozen_prefix=None):
    checksum = stage_digest(path, fresh=True)
    with db:
        old = db.execute(
            "SELECT hash FROM stages WHERE path=?", (str(path),)
        ).fetchone()
        if old != (checksum,):
            if (
                old
                and frozen_prefix
                and db.execute(
                    "SELECT 1 FROM assignment WHERE final=1 AND node LIKE ? LIMIT 1",
                    (frozen_prefix + "/%",),
                ).fetchone()
            ):
                raise RuntimeError(
                    "Recovered observations differ from finalized speaker evidence. Restore the original artifact from backup."
                )
            db.executemany(
                "DELETE FROM stages WHERE path=?", [(str(p),) for p in dependents]
            )
        db.execute("INSERT OR REPLACE INTO stages VALUES(?,?)", (str(path), checksum))


def spans(duration, minutes, overlap):
    if not 15 <= minutes <= 30 or not 0 <= overlap < minutes * 30:
        raise ValueError("Invalid chunk or overlap length")
    start = 0
    while start < duration:
        stop = min(duration, start + minutes * 60)
        yield start, stop, max(0, start - overlap), min(duration, stop + overlap)
        start = stop
