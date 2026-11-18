"""KuaiRand-Pure csv -> parquet. One events table (standard + random rows), split by `time_ms` in Beijing time.

The `date` column disagrees with `time_ms` on some rows, so the split never reads it.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from kurec.config import DATA_DIR
from kurec.data import LOG_SCHEMA, build_user, build_video

PURE_RAW_DIR = DATA_DIR / "raw" / "pure" / "KuaiRand-Pure" / "data"
PURE_DIR = DATA_DIR / "processed" / "pure"
PURE_LOGS = [
    "log_standard_4_08_to_4_21_pure.csv",
    "log_standard_4_22_to_5_08_pure.csv",
    "log_random_4_22_to_5_08_pure.csv",
]
PURE_USER_FILE = "user_features_pure.csv"
PURE_VIDEO_FILE = "video_features_basic_pure.csv"
BJ = timezone(timedelta(hours=8))
SPLITS = {"train": 0, "valid": 1, "test": 2}


def bj_ms(day: str) -> int:
    """Epoch milliseconds of 00:00 Beijing time on `day` (YYYY-MM-DD)."""
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=BJ).timestamp() * 1000)


T_VALID = bj_ms("2022-04-22")
T_TEST = bj_ms("2022-04-29")
SNAPSHOT = {"valid": T_VALID, "test": T_TEST}


def split_expr(time: str = "time_ms") -> pl.Expr:
    return (
        pl.when(pl.col(time) < T_VALID).then(pl.lit(0))
        .when(pl.col(time) < T_TEST).then(pl.lit(1))
        .otherwise(pl.lit(2))
        .cast(pl.UInt8)
        .alias("split")
    )


def bj_date_expr(time: str = "time_ms") -> pl.Expr:
    """yyyymmdd of the Beijing calendar day of `time_ms`."""
    d = pl.from_epoch(pl.col(time) + 8 * 3600 * 1000, time_unit="ms")
    y, m, dd = (x.cast(pl.Int32) for x in (d.dt.year(), d.dt.month(), d.dt.day()))
    return (y * 10000 + m * 100 + dd).alias("bj_date")


def clean_events(df: pl.DataFrame) -> pl.DataFrame:
    """Drop exact duplicate rows, add split / bj_date, sort by (user, time, video)."""
    return (
        df.unique()
        .with_columns(split_expr(), bj_date_expr())
        .sort(["user_id", "time_ms", "video_id"])
    )


def build_pure(raw_dir: Path = PURE_RAW_DIR, out_dir: Path = PURE_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pl.concat([pl.read_csv(raw_dir / f, schema_overrides=LOG_SCHEMA) for f in PURE_LOGS], how="vertical")
    ev = clean_events(raw)
    build_user(raw_dir, out_dir / "user.parquet", file=PURE_USER_FILE)
    build_video(raw_dir, out_dir / "video.parquet", out_dir / "video_vocab.json", file=PURE_VIDEO_FILE)
    video = pl.read_parquet(out_dir / "video.parquet")
    users = ev.select("user_id").unique().sort("user_id").with_row_index("u")
    vids = pl.concat([ev.select("video_id"), video.select("video_id")]).unique().sort("video_id").with_row_index("i")
    ev = ev.join(users, on="user_id").join(vids, on="video_id").sort(["u", "time_ms", "i"])
    ev.write_parquet(out_dir / "events.parquet", compression="zstd")
    users.write_parquet(out_dir / "user_index.parquet")
    vids.write_parquet(out_dir / "video_index.parquet")
    stats = {
        "rows_raw": raw.height, "rows": ev.height, "duplicates_removed": raw.height - ev.height,
        "users": users.height, "videos": vids.height,
        "date_mismatch_rows": int((ev["date"] != ev["bj_date"]).sum()),
        "rows_by_split_rand": {f"{s}_rand{r}": n for s, r, n in
                               ev.group_by("split", "is_rand").len().sort("split", "is_rand").iter_rows()},
    }
    (out_dir / "build_stats.json").write_text(json.dumps(stats, indent=1))
    return stats
