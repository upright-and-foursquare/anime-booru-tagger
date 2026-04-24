from __future__ import annotations

import tempfile
from pathlib import Path

from booru_tagger import db


def test_upsert_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        img = tdir / "x.png"
        img.write_bytes(b"fake")
        dbs = tdir / "s.sqlite3"
        con = db.connect(dbs)
        iid = db.upsert_image(
            con,
            str(img.resolve()),
            "hash",
            10,
            20,
            "2020-01-01T00:00:00+00:00",
            "rating:general",
            "all_ages",
            False,
            "all-ages/x.png",
            False,
            "{}",
        )
        assert iid > 0
        con2 = db.connect(dbs)
        r = db.load_by_path(con2, str(img.resolve()))
        assert r is not None
        assert r["bucket"] == "all_ages"
        assert r["r2_key_suggested"] == "all-ages/x.png"
