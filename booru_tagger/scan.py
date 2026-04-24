from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable


def iter_image_files(root: Path, extensions: Iterable[str]) -> list[Path]:
    ex = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    out: list[Path] = []
    root = root.resolve()
    for dirpath, _, files in os.walk(root):
        for name in files:
            suf = Path(name).suffix.lower()
            if suf in ex:
                out.append(Path(dirpath) / name)
    out.sort()
    return out


def file_quick_id(path: Path) -> str:
    st = path.stat()
    return f"{st.st_size}:{int(st.st_mtime_ns)}:{path.resolve()}"


def file_content_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
