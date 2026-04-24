from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Tuple

import gradio as gr
import yaml

from booru_tagger import db
from booru_tagger.config import merge_with_defaults
from booru_tagger.engine import build_tags_for_probs, tag_image_prob
from booru_tagger.model_wd import WDOnnxModel

_MDL: WDOnnxModel | None = None
_CFG: dict[str, Any] | None = None
_CON: Any = None
_ROOT: Path | None = None


def _load_cfg(path: Optional[str]) -> dict[str, Any]:
    if path and Path(path).is_file():
        with open(path, "r", encoding="utf-8") as f:
            u = yaml.safe_load(f) or {}
        return merge_with_defaults(u if isinstance(u, dict) else {})
    return merge_with_defaults({})


def _ensure(root: str, config: Optional[str], sqlite: Optional[str]) -> Tuple[str, str, str]:
    global _MDL, _CFG, _CON, _ROOT
    try:
        _CFG = _load_cfg(config)
        r = Path(root).resolve()
        if not r.is_dir():
            return root, "", f"**错误**：不是目录 `{root}`"
        _ROOT = r
        sp = sqlite or str((_CFG.get("paths") or {}).get("sqlite_path", "tagger_state.sqlite3"))
        dbp = Path(sp)
        if not dbp.is_absolute():
            dbp = (r / dbp).resolve()
        _CON = db.connect(dbp)
        if _MDL is None:
            _MDL = WDOnnxModel.load(_CFG)
        return str(r), str(dbp), f"**已连接** 根目录={r}  数据库={dbp}"
    except Exception as e:  # noqa: BLE001
        return root, "", f"**错误** `{e}`"


def list_buckets(bucket: str, limit: int) -> str:
    if _CON is None:
        return "Initialize first."
    b = None if bucket == "all" or bucket is None or str(bucket) == "" else str(bucket)
    if b is not None and b not in ("all_ages", "adult", "review"):
        b = None
    if b is None:
        rows = _CON.execute(
            "SELECT path, bucket, needs_review, r2_key_suggested, rating_inferred, verified_flag "
            "FROM images ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    else:
        rows = _CON.execute(
            "SELECT path, bucket, needs_review, r2_key_suggested, rating_inferred, verified_flag "
            "FROM images WHERE bucket=? ORDER BY id DESC LIMIT ?",
            (b, int(limit)),
        ).fetchall()
    if not rows:
        return "No rows. Run CLI `tag` first."
    lines = []
    for r in rows:
        lines.append(
            f"{r[0]}\n  bucket={r[1]} review={r[2]} r2={r[3]}\n  rating={r[4]} verified={r[5]}\n"
        )
    return "\n".join(lines)


def _preview_path(path: str):
    if not path or not Path(path).is_file():
        return None, "", "", ""
    p = Path(path)
    if _MDL is None or _CFG is None:
        return None, "Model not loaded", "", ""
    prob, w, h = tag_image_prob(_MDL, _CFG, p)
    g, c, r, d = build_tags_for_probs(_MDL, _CFG, prob)
    gtxt = "\n".join(f"{a}: {b:.3f}" for a, b in g[:20])
    ctxt = "\n".join(f"{a}: {b:.3f}" for a, b in c[:20])
    rtxt = "\n".join(f"{a}: {b:.3f}" for a, b in r[:20])
    meta = (
        f"inferred: {d.rating_tag}  margin={d.margin:.3f}  needs_review={d.needs_review}  "
        f"bucket={d.bucket}  r2_prefix={d.r2_key_prefix}\n{json.dumps(d.scores, ensure_ascii=False)}"
    )
    return str(p), gtxt, ctxt, f"{rtxt}\n\n{meta}"


def save_bucket(path: str, new_bucket: str) -> str:
    if not path or not Path(path).is_file() or _CON is None:
        return "No path or DB."
    nb = str(new_bucket)
    if nb not in ("all_ages", "adult", "review"):
        return "Invalid bucket"
    db.set_verified_bucket(_CON, str(Path(path).resolve()), nb, True)
    return f"Updated verified bucket -> {nb}"


def gr_app() -> gr.Blocks:
    with gr.Blocks(title="Anime Booru Tagger") as app:
        gr.Markdown("## 本地动漫图 Booru 多标签 + 年龄分桶\n先填写根目录，点 **Connect** 加载模型与数据库。")
        with gr.Row():
            root = gr.Textbox(label="图片库根目录", placeholder=r"D:\pics")
            cfg = gr.Textbox(label="config.yaml 路径(可选)", placeholder="留空=默认内嵌")
            sql = gr.Textbox(label="sqlite 路径(可选)", placeholder="留空=tagger_state.sqlite3")
            go = gr.Button("Connect", variant="primary")
        st = gr.Markdown()
        with gr.Tab("浏览数据库"):
            with gr.Row():
                buck = gr.Dropdown(
                    label="筛 bucket",
                    choices=["all", "all_ages", "adult", "review"],
                    value="all",
                )
                lim = gr.Slider(10, 500, value=80, step=10, label="行数")
            lst = gr.Textbox(label="列表", lines=20)
            ref = gr.Button("Refresh list")
        with gr.Tab("单张预览与纠偏"):
            pth = gr.Textbox(label="绝对路径", lines=1)
            prev = gr.Image(label="预览", type="filepath")
            gbox = gr.Textbox(label="general", lines=6)
            cbox = gr.Textbox(label="character", lines=6)
            rbox = gr.Textbox(label="rating + 决策", lines=8)
            with gr.Row():
                pr = gr.Button("Run preview (GPU)")
                nb = gr.Dropdown(
                    label="纠偏为 bucket(写回 DB verified)",
                    choices=["all_ages", "adult", "review"],
                )
                sv = gr.Button("Save bucket")
            out = gr.Markdown()
        go.click(_ensure, inputs=[root, cfg, sql], outputs=[root, sql, st])
        ref.click(list_buckets, [buck, lim], lst)
        pr.click(_preview_path, pth, [prev, gbox, cbox, rbox])
        sv.click(save_bucket, [pth, nb], out)
    return app


def main() -> None:
    g = gr_app()
    g.launch(share=False)


if __name__ == "__main__":
    main()
