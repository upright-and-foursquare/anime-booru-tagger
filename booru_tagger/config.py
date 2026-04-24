from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


def _default_config_path() -> Path:
    return Path(__file__).resolve().parent / "config.default.yaml"


def load_config(path: Path | None) -> dict[str, Any]:
    p = path or _default_config_path()
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    return data


def merge_with_defaults(overrides: dict[str, Any] | None) -> dict[str, Any]:
    base = copy.deepcopy(load_config(None))
    if not overrides:
        return base
    return _deep_merge(base, overrides)


def _deep_merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    for k, v in b.items():
        if k in a and isinstance(a[k], dict) and isinstance(v, dict):
            _deep_merge(a[k], v)
        else:
            a[k] = v
    return a


def cache_dir_from_config(cfg: dict[str, Any]) -> Path:
    raw = (cfg.get("paths") or {}).get("cache_dir")
    if raw:
        return Path(raw).expanduser()
    p = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "anime-booru-tagger"
    if os.name == "nt" and "XDG_CACHE_HOME" not in os.environ:
        p = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "anime-booru-tagger"
    return p
