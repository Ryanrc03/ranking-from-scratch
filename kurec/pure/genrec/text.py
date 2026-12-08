"""Item text of the KuaiRand-Pure videos: caption, cover text and the category path of the official supplement
(Zenodo 18159199; rows fetched by scripts/pure/genrec/fetch_text.py into data/raw/pure/text/)."""
from __future__ import annotations

import re
from pathlib import Path

import polars as pl

from kurec.pure.data import PURE_RAW_DIR

TEXT_DIR = PURE_RAW_DIR.parent.parent / "text"
LEVELS = ["first", "second", "third", "fourth"]
_MENTION = re.compile(r"@[^\s@#]+")
_SPACE = re.compile(r"\s+")


def clean_caption(s: str | None) -> str:
    """Caption without @mentions (account names with ids), whitespace collapsed; hashtags stay, they name the topic."""
    return _SPACE.sub(" ", _MENTION.sub(" ", s or "")).strip()


def item_text(caption: str | None, cover: str | None, cats: list[str | None]) -> str:
    """One line per video: the known category path, then the caption and the cover text when present."""
    path = [c for c in cats if c and c != "UNKNOWN"]
    out = f"类目：{'/'.join(path) if path else '未知'}。"
    parts = [f"{name}：{t}" for name, t in (("标题", clean_caption(caption)), ("封面", clean_caption(cover))) if t]
    return out + "。".join(parts)


def read_text(video_ids, text_dir: Path = TEXT_DIR) -> pl.DataFrame:
    """One row per id of `video_ids`, in that order: video_id, caption, cover, cat1..cat4 (names) and text."""
    cap = pl.read_csv(text_dir / "captions.csv", infer_schema_length=None).rename(
        {"final_video_id": "video_id", "show_cover_text": "cover"}).select("video_id", "caption", "cover")
    cat = pl.read_csv(text_dir / "categories.csv", infer_schema_length=None).select(
        pl.col("final_video_id").alias("video_id"),
        *[pl.col(f"{lv}_level_category_name").alias(f"cat{i + 1}") for i, lv in enumerate(LEVELS)])
    df = pl.DataFrame({"video_id": list(video_ids)}, schema={"video_id": pl.Int64}).join(
        cap.with_columns(pl.col("video_id").cast(pl.Int64)), on="video_id", how="left").join(
        cat.with_columns(pl.col("video_id").cast(pl.Int64)), on="video_id", how="left")
    text = [item_text(r["caption"], r["cover"], [r[f"cat{i}"] for i in range(1, 5)]) for r in df.iter_rows(named=True)]
    return df.with_columns(pl.Series("text", text))
