from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import typer
import yaml

from booru_tagger import db
from booru_tagger.config import merge_with_defaults
from booru_tagger.engine import export_staging, run_batch, write_manifest_jsonl, write_sidecar_txt
from booru_tagger.model_wd import WDOnnxModel
from booru_tagger.scan import iter_image_files

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _load_cfg_file(path: Optional[Path]) -> dict[str, Any]:
    if path and path.is_file():
        with path.open("r", encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        if not isinstance(user, dict):
            raise ValueError("config must be a mapping")
        return merge_with_defaults(user)
    return merge_with_defaults({})


@app.command("init")
def init_config(
    out: Optional[Path] = typer.Argument(
        None,
        help=(
            "Output config path. If the path contains spaces, quote the whole path in PowerShell "
            '(e.g. init "C:\\...\\Camera Roll\\config.yaml"), or use --out / -o instead.'
        ),
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Output config path (useful when the path contains spaces).",
    ),
) -> None:
    """Copy default config to a YAML file for editing."""
    from booru_tagger.config import _default_config_path

    target = output if output is not None else out
    if target is None:
        target = Path("config.yaml")
    text = _default_config_path().read_text(encoding="utf-8")
    if target.exists():
        raise typer.Exit(f"Refusing to overwrite existing {target}")
    target = target.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    typer.echo(f"Wrote {target}")


@app.command("tag")
def tag_cmd(
    root: Path = typer.Argument(..., exists=True, file_okay=False, help="Image library root"),
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", help="config.yaml (optional; else embedded defaults)"
    ),
    sqlite: Optional[Path] = typer.Option(
        None, "--sqlite", help="SQLite path (overrides config paths.sqlite_path)"
    ),
    batch_size: int = typer.Option(8, "--batch-size", help="Inference batch size"),
    retag: bool = typer.Option(
        False, "--retag", help="Re-run even if last_tagged_at is set"
    ),
) -> None:
    """Scan directory and run WD tagger; store results in SQLite."""
    cfg = _load_cfg_file(config)
    if sqlite:
        cfg.setdefault("paths", {})["sqlite_path"] = str(sqlite)
    db_path = Path((cfg.get("paths") or {}).get("sqlite_path", "tagger_state.sqlite3"))
    if not db_path.is_absolute():
        db_path = (root / db_path).resolve()
    con = db.connect(db_path)
    exts = (cfg.get("scan") or {}).get("extensions") or [".png", ".jpg", ".jpeg", ".webp"]
    paths = iter_image_files(root, exts)
    if not paths:
        typer.echo("No images found.", err=True)
        raise typer.Exit(1)
    mdl = WDOnnxModel.load(cfg)
    n = run_batch(
        mdl,
        con,
        cfg,
        root.resolve(),
        paths,
        batch_size=batch_size,
        re_tag=retag,
    )
    typer.echo(f"Tagged {n} image(s). DB: {db_path}")


@app.command("export-staging")
def export_staging_cmd(
    root: Path = typer.Argument(..., exists=True, file_okay=False, help="Image library root (rel paths)"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    sqlite: Optional[Path] = typer.Option(None, "--sqlite"),
    use_verified: bool = typer.Option(
        False, "--verified-only", help="Only export rows with verified_flag"
    ),
) -> None:
    """Copy (or hardlink) files into staging/all-ages, adult, review by bucket."""
    cfg = _load_cfg_file(config)
    if sqlite:
        cfg.setdefault("paths", {})["sqlite_path"] = str(sqlite)
    db_path = Path((cfg.get("paths") or {}).get("sqlite_path", "tagger_state.sqlite3"))
    if not db_path.is_absolute():
        db_path = (root / db_path).resolve()
    con = db.connect(db_path)
    a, b, c = export_staging(con, cfg, root.resolve(), use_verified=use_verified)
    typer.echo(f"Export staging: all_ages={a} adult={b} review={c}")


@app.command("export-meta")
def export_meta(
    root: Path = typer.Argument(..., exists=True, file_okay=False),
    out: Path = typer.Argument(Path("manifest.jsonl")),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    sqlite: Optional[Path] = typer.Option(None, "--sqlite"),
) -> None:
    """Write manifest.jsonl with path, r2 key, bucket, and flags (tags_json not inlined)."""
    cfg = _load_cfg_file(config)
    if sqlite:
        cfg.setdefault("paths", {})["sqlite_path"] = str(sqlite)
    db_path = Path((cfg.get("paths") or {}).get("sqlite_path", "tagger_state.sqlite3"))
    if not db_path.is_absolute():
        db_path = (root / db_path).resolve()
    con = db.connect(db_path)
    n = write_manifest_jsonl(con, out.resolve())
    typer.echo(f"Wrote {n} lines to {out}")


@app.command("sidecar")
def sidecar_cmd(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    sqlite: Optional[Path] = typer.Option(None, "--sqlite"),
    root: Path = typer.Option(Path("."), "--root", "-r", exists=True),
) -> None:
    """Write <stem>.txt sidecars next to images from DB paths."""
    cfg = _load_cfg_file(config)
    if sqlite:
        cfg.setdefault("paths", {})["sqlite_path"] = str(sqlite)
    db_path = Path((cfg.get("paths") or {}).get("sqlite_path", "tagger_state.sqlite3"))
    if not db_path.is_absolute():
        db_path = (root / db_path).resolve()
    con = db.connect(db_path)
    n = write_sidecar_txt(con, cfg)
    typer.echo(f"Wrote {n} sidecar file(s).")


if __name__ == "__main__":
    app()
