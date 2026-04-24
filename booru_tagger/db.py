from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  path TEXT NOT NULL UNIQUE,
  file_hash TEXT,
  width INTEGER,
  height INTEGER,
  last_tagged_at TEXT,
  rating_inferred TEXT,
  bucket TEXT,
  needs_review INTEGER NOT NULL DEFAULT 0,
  r2_key_suggested TEXT,
  verified_flag INTEGER NOT NULL DEFAULT 0,
  tags_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_images_hash ON images(file_hash);
CREATE INDEX IF NOT EXISTS idx_images_bucket ON images(bucket);
"""


@dataclass
class ImageRow:
    id: int
    path: str
    file_hash: str | None
    width: int | None
    height: int | None
    last_tagged_at: str | None
    rating_inferred: str | None
    bucket: str | None
    needs_review: bool
    r2_key_suggested: str | None
    verified_flag: bool
    tags_json: str | None


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def upsert_image(
    con: sqlite3.Connection,
    path: str,
    file_hash: str | None,
    width: int | None,
    height: int | None,
    last_tagged_at: str,
    rating_inferred: str | None,
    bucket: str | None,
    needs_review: bool,
    r2_key_suggested: str | None,
    verified_flag: bool,
    tags_json: str | None,
) -> int:
    con.execute(
        """
        INSERT INTO images (
          path, file_hash, width, height, last_tagged_at,
          rating_inferred, bucket, needs_review, r2_key_suggested, verified_flag, tags_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(path) DO UPDATE SET
          file_hash=excluded.file_hash,
          width=excluded.width,
          height=excluded.height,
          last_tagged_at=excluded.last_tagged_at,
          rating_inferred=excluded.rating_inferred,
          bucket=excluded.bucket,
          needs_review=excluded.needs_review,
          r2_key_suggested=excluded.r2_key_suggested,
          verified_flag=excluded.verified_flag,
          tags_json=excluded.tags_json
        """,
        (
            path,
            file_hash,
            width,
            height,
            last_tagged_at,
            rating_inferred,
            bucket,
            1 if needs_review else 0,
            r2_key_suggested,
            1 if verified_flag else 0,
            tags_json,
        ),
    )
    row = con.execute("SELECT id FROM images WHERE path=?", (path,)).fetchone()
    con.commit()
    return int(row[0]) if row else 0


def set_verified_bucket(
    con: sqlite3.Connection,
    path: str,
    bucket: str,
    verified: bool = True,
) -> None:
    con.execute(
        """
        UPDATE images SET bucket=?, verified_flag=?, needs_review=0
        WHERE path=?
        """,
        (bucket, 1 if verified else 0, path),
    )
    con.commit()


def load_by_path(con: sqlite3.Connection, path: str) -> dict[str, Any] | None:
    r = con.execute("SELECT * FROM images WHERE path=?", (path,)).fetchone()
    if not r:
        return None
    return dict(r)


def list_paths_by_bucket(con: sqlite3.Connection, bucket: str | None, limit: int = 500) -> list[str]:
    if bucket is None:
        q = "SELECT path FROM images ORDER BY id DESC LIMIT ?"
        args: tuple[Any, ...] = (limit,)
    else:
        q = "SELECT path FROM images WHERE bucket=? ORDER BY id DESC LIMIT ?"
        args = (bucket, limit)
    return [str(r[0]) for r in con.execute(q, args).fetchall()]


def iter_untagged_paths(con: sqlite3.Connection, paths: Sequence[str]) -> list[str]:
    if not paths:
        return []
    ph = ",".join("?" * len(paths))
    rows = con.execute(
        f"SELECT path FROM images WHERE path IN ({ph}) AND last_tagged_at IS NULL",
        tuple(paths),
    ).fetchall()
    return [str(r[0]) for r in rows]
