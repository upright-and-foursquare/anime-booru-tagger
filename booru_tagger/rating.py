from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

RATING_KEY_RE = re.compile(r"^rating:(.+)$", re.IGNORECASE)

Bucket = Literal["all_ages", "adult", "review"]


@dataclass
class RatingDecision:
    rating_tag: str
    short: str
    margin: float
    scores: dict[str, float]
    needs_review: bool
    bucket: Bucket
    r2_key_prefix: str


def _parse_rating_short(tag_name: str) -> str | None:
    m = RATING_KEY_RE.match(tag_name.strip())
    if not m:
        return None
    return m.group(1).strip().lower()


def collect_rating_indices(tag_names: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i, name in enumerate(tag_names):
        s = _parse_rating_short(name)
        if s:
            out[s] = i
    if not out:
        raise ValueError("No rating:* tags in tag table; cannot infer age bucket.")
    return out


def _top2_margin(scores: list[float]) -> float:
    if len(scores) < 2:
        return 1.0
    a = sorted(scores, reverse=True)
    return float(a[0] - a[1])


def decide_bucket(
    probs: np.ndarray,
    tag_names: list[str],
    cfg: dict[str, Any],
) -> tuple[RatingDecision, int]:
    rmap = (cfg.get("rating_to_bucket") or {}) or {}
    all_ages_set = {str(x).lower() for x in (rmap.get("all_ages") or ["general", "sensitive"])}
    adult_set = {str(x).lower() for x in (rmap.get("adult") or ["questionable", "explicit"])}
    margin = float(cfg.get("rating_margin", 0.02) or 0.02)
    paths = cfg.get("paths") or {}

    idx_map = collect_rating_indices(tag_names)
    order = sorted(idx_map, key=lambda k: idx_map[k])
    if not order:
        raise RuntimeError("empty rating index map")

    rscores = {k: float(probs[idx_map[k]]) for k in order}
    best_k = max(rscores, key=rscores.get)  # type: ignore[arg-type]
    rtag = f"rating:{best_k}"
    margin_v = _top2_margin([rscores[k] for k in order])
    needs_review = margin_v < margin
    b: Bucket
    in_all = best_k in all_ages_set
    in_ad = best_k in adult_set
    if needs_review:
        b = "review"
    elif in_all and in_ad:
        b = "adult"
    elif in_all:
        b = "all_ages"
    elif in_ad:
        b = "adult"
    else:
        b = "review"

    default_prefix = {"all_ages": "all-ages", "adult": "adult", "review": "review"}
    prefix_key = "r2_prefix_all_ages" if b == "all_ages" else "r2_prefix_adult" if b == "adult" else "r2_prefix_review"
    dflt = default_prefix.get(b, "review")
    r2_prefix = str(paths.get(prefix_key) or dflt)

    d = RatingDecision(
        rating_tag=rtag,
        short=best_k,
        margin=margin_v,
        scores=rscores,
        needs_review=needs_review,
        bucket=b,
        r2_key_prefix=r2_prefix,
    )
    return d, idx_map[best_k]


def pick_top_tags(
    probs: np.ndarray,
    tag_names: list[str],
    categories: list[str],
    want: Literal["general", "character", "rating"],
    threshold: float,
    top_k: int,
) -> list[tuple[str, float]]:
    items: list[tuple[str, float]] = []
    for i, (name, cat) in enumerate(zip(tag_names, categories, strict=True)):
        if cat != want:
            continue
        s = float(probs[i])
        if s >= threshold:
            items.append((name, s))
    items.sort(key=lambda x: x[1], reverse=True)
    if not items:
        all_r = [
            (tag_names[i], float(probs[i])) for i, c in enumerate(categories) if c == want
        ]
        all_r.sort(key=lambda x: x[1], reverse=True)
        return all_r[: min(top_k, len(all_r))]
    return items[:top_k]
