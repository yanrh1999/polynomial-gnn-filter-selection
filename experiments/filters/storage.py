"""Local SQLite storage for the paired filter studies."""

from contextlib import closing
from pathlib import Path
import sqlite3


def open_durable_db(path, *, backup=None):
    path = Path(path).resolve()
    if backup is not None and Path(backup).resolve() == path:
        raise ValueError("Use separate paths for the database and its backup.")
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    db.execute("PRAGMA synchronous=FULL")
    return db


def save_backup(db, path):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as snapshot:
        db.backup(snapshot)
