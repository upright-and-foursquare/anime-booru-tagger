from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from booru_tagger import db
from booru_tagger.model_wd import TagTable, WDOnnxModel
from booru_tagger.rating import RatingDecision, decide_bucket, pick_top_tags
from booru_tagger.scan import file_content_sha256


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _tags_to_json(
    g: list[tuple[str, float]],
    c: list[tuple[str, float]],
    r: list[tuple[str, float]],
    decision: RatingDecision,
) -> str:
    payload = {
        "general": g,
        "character": c,
        "rating": r,
        "decision": {
            "rating_tag": decision.rating_tag,
            "short": decision.short,
            "margin": decision.margin,
            "scores": decision.scores,
            "needs_review": decision.needs_review,
            "bucket": decision.bucket,
            "r2_key_prefix": decision.r2_key_prefix,
        },
    }
    return json.dumps(payload, ensure_ascii=False)


def _compute_r2_key(cfg: dict[str, Any], root: Path, path: Path, decision: RatingDecision) -> str:
    paths = cfg.get("paths") or {}
    prefix = decision.r2_key_prefix
    if prefix is None or prefix == "":
        prefix = str(paths.get("r2_prefix_review", "review"))
    try:
        rel = path.resolve().relative_to(root.resolve())
    except Exception:
        rel = Path(path.name)
    rel_s = str(rel).replace(os.sep, "/")
    return f"{prefix}/{rel_s}"


def tag_image_prob(
    mdl: WDOnnxModel,
    cfg: dict[str, Any],
    path: Path,
) -> tuple[np.ndarray, int, int]:
    im = Image.open(path)
    w, h = im.size
    prob = mdl.infer_batch([im])[0]
    return prob, w, h


def build_tags_for_probs(
    mdl: WDOnnxModel,
    cfg: dict[str, Any],
    probs: np.ndarray,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]], list[tuple[str, float]], RatingDecision]:
    tcfg = cfg.get("thresholds") or {}
    th_g = float(tcfg.get("general", 0.35))
    th_c = float(tcfg.get("character", 0.5))
    th_r = float(tcfg.get("rating", 0.25))
    topk = int(tcfg.get("top_k", 40))
    tt = mdl.tag_table
    names = tt.names
    cats = [str(c) for c in tt.categories]
    g = pick_top_tags(probs, names, cats, "general", th_g, topk)
    c = pick_top_tags(probs, names, cats, "character", th_c, topk)
    r = pick_top_tags(probs, names, cats, "rating", th_r, topk)
    decision, _ = decide_bucket(probs, names, cfg)
    return g, c, r, decision


def run_batch(
    mdl: WDOnnxModel,
    con: Any,
    cfg: dict[str, Any],
    root: Path,
    paths: list[Path],
    batch_size: int = 8,
    re_tag: bool = False,
) -> int:
    root = root.resolve()
    tcfg = cfg.get("thresholds") or {}
    th_g = float(tcfg.get("general", 0.35))
    th_c = float(tcfg.get("character", 0.5))
    th_r = float(tcfg.get("rating", 0.25))
    topk = int(tcfg.get("top_k", 40))
    tt: TagTable = mdl.tag_table
    names = tt.names
    cats = [str(c) for c in tt.categories]
    n_done = 0
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i : i + batch_size]
        images: list[Image.Image] = []
        ok_paths: list[Path] = []
        for p in batch_paths:
            try:
                images.append(Image.open(p).convert("RGB"))
                ok_paths.append(p)
            except OSError:
                continue
        if not images:
            continue
        probs_list = mdl.infer_batch(images)
        for p, prob in zip(ok_paths, probs_list, strict=True):
            pkey = str(p.resolve())
            if not re_tag:
                row = db.load_by_path(con, pkey)
                if row and row.get("last_tagged_at"):
                    continue
            w, h = None, None
            try:
                w, h = Image.open(p).size
            except OSError:
                pass
            try:
                fh = file_content_sha256(p)
            except OSError:
                fh = None
            g = pick_top_tags(prob, names, cats, "general", th_g, topk)
            c = pick_top_tags(prob, names, cats, "character", th_c, topk)
            r = pick_top_tags(prob, names, cats, "rating", th_r, topk)
            decision, _ = decide_bucket(prob, names, cfg)
            tags_json = _tags_to_json(g, c, r, decision)
            r2_key = _compute_r2_key(cfg, root, p, decision)
            db.upsert_image(
                con,
                pkey,
                fh,
                w,
                h,
                _now_iso(),
                decision.rating_tag,
                decision.bucket,
                decision.needs_review,
                r2_key,
                False,
                tags_json,
            )
            n_done += 1
    return n_done


def export_staging(
    con: Any,
    cfg: dict[str, Any],
    root: Path,
    use_verified: bool = False,
) -> tuple[int, int, int]:
    paths_cfg = cfg.get("paths") or {}
    ex = cfg.get("export") or {}
    use_hardlink = bool(ex.get("use_hardlink", False))
    all_p = Path(paths_cfg.get("staging_all_ages", "staging/all-ages"))
    ad_p = Path(paths_cfg.get("staging_adult", "staging/adult"))
    rev_p = Path(paths_cfg.get("staging_review", "staging/review"))
    for p in (all_p, ad_p, rev_p):
        p.mkdir(parents=True, exist_ok=True)
    c_all = c_ad = c_rv = 0
    rows = con.execute("SELECT path, bucket, verified_flag, needs_review, r2_key_suggested FROM images").fetchall()
    for r in rows:
        path_s = str(r[0])
        bucket = str(r[1] or "review")
        vf = int(r[2] or 0)
        if use_verified and not vf and bucket in ("all_ages", "adult"):
            continue
        p = Path(path_s)
        if not p.is_file():
            continue
        if bucket == "all_ages":
            dest_dir = all_p
            c_all += 1
        elif bucket == "adult":
            dest_dir = ad_p
            c_ad += 1
        else:
            dest_dir = rev_p
            c_rv += 1
        try:
            rel = p.resolve().relative_to(root.resolve())
        except Exception:
            rel = Path(p.name)
        dest = dest_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            continue
        if use_hardlink:
            os.link(p, dest)
        else:
            shutil.copy2(p, dest)
    return c_all, c_ad, c_rv


def write_sidecar_txt(
    con: Any,
    cfg: dict[str, Any],
) -> int:
    ex = cfg.get("export") or {}
    if not ex.get("sidecar_txt", True):
        return 0
    n = 0
    for row in con.execute("SELECT path, tags_json FROM images").fetchall():
        path, tj = str(row[0]), row[1]
        if not tj:
            continue
        p = Path(path)
        try:
            data = json.loads(tj)
        except json.JSONDecodeError:
            continue
        lines: list[str] = []
        for k in ("general", "character", "rating"):
            for name, sc in (data.get(k) or []):
                lines.append(f"{name},{sc:.4f}")
        txt = p.with_name(p.stem + ".txt")
        txt.write_text("\n".join(lines), encoding="utf-8")
        n += 1
    return n


def write_manifest_jsonl(
    con: Any,
    out_path: Path,
) -> int:
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row in con.execute(
            "SELECT path, r2_key_suggested, bucket, rating_inferred, needs_review, tags_json, verified_flag FROM images"
        ).fetchall():
            f.write(
                json.dumps(
                    {
                        "path": row[0],
                        "r2_key": row[1],
                        "bucket": row[2],
                        "rating": row[3],
                        "needs_review": bool(row[4]),
                        "verified": bool(row[6]),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            n += 1
    return n
