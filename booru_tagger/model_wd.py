from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from booru_tagger.config import cache_dir_from_config

CatName = Literal["general", "character", "rating"]


def _cat_from_cell(x: Any) -> CatName:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        m = {0: "general", 1: "character", 2: "rating"}
        return m.get(int(x), "general")
    s = str(x).strip().lower()
    if s in ("0", "general"):
        return "general"
    if s in ("1", "character"):
        return "character"
    if s in ("2", "rating"):
        return "rating"
    return "general"


@dataclass
class TagTable:
    names: list[str]
    categories: list[CatName]

    @property
    def n(self) -> int:
        return len(self.names)

    @classmethod
    def from_csv_path(cls, path: Path) -> "TagTable":
        df = pd.read_csv(path)
        if "name" not in df.columns or "category" not in df.columns:
            raise ValueError("selected_tags.csv must have name, category")
        names = [str(x) for x in df["name"].tolist()]
        categories = [_cat_from_cell(c) for c in df["category"].tolist()]
        return cls(names=names, categories=categories)


@dataclass
class WDOnnxModel:
    session: ort.InferenceSession
    input_name: str
    layout: Literal["NHWC", "NCHW"]
    im_size: int
    mean: np.ndarray
    std: np.ndarray
    tag_table: TagTable

    @classmethod
    def load(cls, cfg: dict[str, Any]) -> "WDOnnxModel":
        m = cfg.get("model") or {}
        repo_id = str(m.get("repo_id", "SmilingWolf/wd-eva02-large-tagger-v3"))
        onnx_name = str(m.get("onnx_name", "model.onnx"))
        tags_name = str(m.get("tags_name", "selected_tags.csv"))
        cdir = cache_dir_from_config(cfg)
        cdir.mkdir(parents=True, exist_ok=True)
        onnx_path = Path(
            hf_hub_download(repo_id, onnx_name, cache_dir=str(cdir), local_files_only=False)
        )
        tags_path = Path(
            hf_hub_download(repo_id, tags_name, cache_dir=str(cdir), local_files_only=False)
        )
        tag_table = TagTable.from_csv_path(tags_path)

        providers: list[str] = []
        if os.environ.get("ANIME_BOORU_FORCE_CPU", "").lower() in ("1", "true", "yes"):
            providers = ["CPUExecutionProvider"]
        else:
            for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
                if p in ort.get_available_providers():
                    providers.append(p)
        sess_opts = ort.SessionOptions()
        sess = ort.InferenceSession(str(onnx_path), providers=providers, sess_options=sess_opts)
        i0 = sess.get_inputs()[0]
        in_name = i0.name
        shape = i0.shape
        sh = [d if isinstance(d, int) else -1 for d in shape]
        if len(sh) == 4 and sh[3] == 3:
            layout: Literal["NHWC", "NCHW"] = "NHWC"
        elif len(sh) == 4 and sh[1] == 3:
            layout = "NCHW"
        else:
            if len(sh) == 4 and (sh[-1] == 3 or sh[-1] is None):
                layout = "NHWC"
            else:
                layout = "NCHW"
        im_size = int(m.get("im_size", 448))
        mean = np.array(m.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        std = np.array(m.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
        layout = cls._probe_layout(sess, in_name, im_size, layout)
        return cls(
            session=sess,
            input_name=in_name,
            layout=layout,
            im_size=im_size,
            mean=mean,
            std=std,
            tag_table=tag_table,
        )

    @staticmethod
    def _probe_layout(
        sess: ort.InferenceSession,
        in_name: str,
        im_size: int,
        guess: Literal["NHWC", "NCHW"],
    ) -> Literal["NHWC", "NCHW"]:
        for layout in (guess, "NCHW" if guess == "NHWC" else "NHWC"):
            if layout == "NHWC":
                x = np.zeros((1, im_size, im_size, 3), dtype=np.float32)
            else:
                x = np.zeros((1, 3, im_size, im_size), dtype=np.float32)
            try:
                sess.run(None, {in_name: x})
                return layout
            except Exception:
                continue
        return cast(Literal["NHWC", "NCHW"], guess)

    def _preprocess_one(self, img: Image.Image) -> np.ndarray:
        im = img.convert("RGB").resize((self.im_size, self.im_size), Image.BICUBIC)
        x = np.asarray(im, dtype=np.float32) / 255.0
        x = (x - self.mean) / self.std
        if self.layout == "NCHW":
            x = np.transpose(x, (2, 0, 1))
        return x

    def _stack_batch(self, batch: list[np.ndarray]) -> np.ndarray:
        return np.stack(batch, axis=0).astype(np.float32)

    def infer_batch(
        self, images: list[Image.Image]
    ) -> list[np.ndarray]:
        if not images:
            return []
        arrs = [self._preprocess_one(im) for im in images]
        xb = self._stack_batch(arrs)
        out = self.session.run(None, {self.input_name: xb})[0]
        if out.dtype != np.float32:
            out = out.astype(np.float32)
        probs = 1.0 / (1.0 + np.exp(-out))
        return [probs[i] for i in range(probs.shape[0])]
