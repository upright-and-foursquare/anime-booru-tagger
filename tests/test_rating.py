from __future__ import annotations

import numpy as np

from booru_tagger.rating import decide_bucket


def _fake_names() -> list[str]:
    n = 10
    names = [f"tag_{i}" for i in range(n)]
    for i, s in enumerate(["general", "sensitive", "questionable", "explicit"]):
        names.append(f"rating:{s}")
    return names


def test_bucket_all_ages() -> None:
    names = _fake_names()
    probs = np.zeros(len(names), dtype=np.float32)
    probs[names.index("rating:general")] = 0.9
    probs[names.index("rating:explicit")] = 0.05
    d, _ = decide_bucket(
        probs, names, {"rating_to_bucket": {"all_ages": ["general", "sensitive"], "adult": ["questionable", "explicit"]}, "rating_margin": 0.0, "paths": {}}
    )
    assert d.short == "general"
    assert d.bucket == "all_ages"


def test_bucket_adult() -> None:
    names = _fake_names()
    probs = np.zeros(len(names), dtype=np.float32)
    probs[names.index("rating:explicit")] = 0.99
    d, _ = decide_bucket(
        probs, names, {"rating_to_bucket": {"all_ages": ["general", "sensitive"], "adult": ["questionable", "explicit"]}, "rating_margin": 0.0, "paths": {}}
    )
    assert d.short == "explicit"
    assert d.bucket == "adult"


def test_needs_review_margin() -> None:
    names = _fake_names()
    probs = np.zeros(len(names), dtype=np.float32)
    i_g = names.index("rating:general")
    i_e = names.index("rating:explicit")
    probs[i_g] = 0.51
    probs[i_e] = 0.49
    d, _ = decide_bucket(
        probs, names, {"rating_to_bucket": {"all_ages": ["general", "sensitive"], "adult": ["questionable", "explicit"]}, "rating_margin": 0.1, "paths": {}}
    )
    assert d.needs_review is True
    assert d.bucket == "review"
