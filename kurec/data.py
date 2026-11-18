"""CSV -> parquet with compact dtypes. Log: dedupe exact duplicates, time-sort, add row_id/ts/split."""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from kurec.config import LOG_FILES, PROCESSED_DIR, RAW_DIR, USER_FILE, VIDEO_FILE
from kurec.split import SPLIT_NAMES, split_expr

LOG_SCHEMA = {
    "user_id": pl.UInt32, "video_id": pl.UInt32, "date": pl.Int32, "hourmin": pl.Int16, "time_ms": pl.Int64,
    "is_click": pl.Int8, "is_like": pl.Int8, "is_follow": pl.Int8, "is_comment": pl.Int8, "is_forward": pl.Int8,
    "is_hate": pl.Int8, "long_view": pl.Int8, "play_time_ms": pl.Int64, "duration_ms": pl.Int64,
    "profile_stay_time": pl.Int64, "comment_stay_time": pl.Int64, "is_profile_enter": pl.Int8,
    "is_rand": pl.Int8, "tab": pl.Int8,
}
LABELS = ["is_click", "is_like", "is_follow", "is_comment", "is_forward", "is_hate", "long_view", "is_profile_enter"]
ACTIVE_DEGREE_CODES = {
    "full_active": 0, "high_active": 1, "middle_active": 2, "low_active": 3,
    "2_14_day_new": 4, "single_low_active": 5, "30day_retention": 6, "UNKNOWN": 7,
}
VIDEO_TYPE_CODES = {"NORMAL": 0, "AD": 1, "UNKNOWN": 2}
ONEHOT = [f"onehot_feat{i}" for i in range(18)]


def read_log(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, schema_overrides=LOG_SCHEMA)


def build_log(raw_dir: Path, out_path: Path) -> dict:
    files = [raw_dir / f for f in LOG_FILES["standard"] + LOG_FILES["random"]]
    df = pl.concat([read_log(f) for f in files], how="vertical")
    n_raw = df.height
    df = df.unique()
    df = (
        df.with_columns(split_expr())
        .sort(["time_ms", "user_id", "video_id"])
        .with_columns(
            row_id=pl.int_range(pl.len(), dtype=pl.UInt32),
            ts=pl.from_epoch("time_ms", time_unit="ms").cast(pl.Datetime("ms")),
        )
    )
    df.write_parquet(out_path, compression="zstd")
    by_split = df.group_by("split").len().sort("split")
    return {
        "rows_raw": n_raw,
        "rows": df.height,
        "duplicates_removed": n_raw - df.height,
        "rows_by_split": {SPLIT_NAMES[int(s)]: int(n) for s, n in by_split.iter_rows()},
        "users": df["user_id"].n_unique(),
        "videos": df["video_id"].n_unique(),
    }


def build_user(raw_dir: Path, out_path: Path, file: str = USER_FILE) -> dict:
    uf = pl.read_csv(raw_dir / file)
    out = uf.select(
        pl.col("user_id").cast(pl.UInt32),
        pl.col("user_active_degree").fill_null("UNKNOWN").replace_strict(ACTIVE_DEGREE_CODES, default=7, return_dtype=pl.UInt8),
        pl.when(pl.col("is_live_streamer") < 0).then(2).otherwise(pl.col("is_live_streamer")).cast(pl.UInt8).alias("is_live_streamer"),
        pl.col("is_video_author").fill_null(0).cast(pl.UInt8),
        pl.col("follow_user_num", "fans_user_num", "friend_user_num", "register_days").fill_null(-1).cast(pl.Int32),
        *[pl.col(c).fill_null(-1).cast(pl.Int16) for c in ONEHOT],
    )
    out.write_parquet(out_path)
    return {"users": out.height}


def build_video(raw_dir: Path, out_path: Path, vocab_path: Path, file: str = VIDEO_FILE) -> dict:
    vf = pl.read_csv(
        raw_dir / file,
        columns=["video_id", "author_id", "video_type", "upload_dt", "upload_type", "visible_status",
                 "video_duration", "server_width", "server_height", "music_type", "tag"],
        schema_overrides={
            "video_id": pl.UInt32, "author_id": pl.UInt32, "video_type": pl.Utf8, "upload_dt": pl.Utf8,
            "upload_type": pl.Utf8, "visible_status": pl.Float32, "video_duration": pl.Float32,
            "server_width": pl.Float32, "server_height": pl.Float32, "music_type": pl.Float32, "tag": pl.Utf8,
        },
    )
    counts = vf["upload_type"].fill_null("UNKNOWN").value_counts(sort=True)
    upload_vocab = {t: i for i, t in enumerate(counts["upload_type"].to_list())}
    upload_vocab.setdefault("UNKNOWN", len(upload_vocab))
    tags = pl.col("tag").str.split(",")
    out = vf.select(
        "video_id",
        "author_id",
        pl.col("video_type").fill_null("UNKNOWN").replace_strict(VIDEO_TYPE_CODES, default=2, return_dtype=pl.UInt8),
        pl.col("upload_type").fill_null("UNKNOWN").replace_strict(upload_vocab, default=upload_vocab["UNKNOWN"], return_dtype=pl.UInt16),
        pl.col("upload_dt").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
        pl.col("visible_status").fill_null(-1).cast(pl.Int8),
        pl.col("video_duration"),
        (pl.col("server_height") / pl.when(pl.col("server_width") > 0).then(pl.col("server_width")).otherwise(None)).cast(pl.Float32).alias("aspect"),
        pl.col("music_type").fill_null(-1).cast(pl.Int16),
        tags.list.first().cast(pl.Int16, strict=False).fill_null(-1).alias("tag_first"),
        tags.list.len().fill_null(0).cast(pl.UInt8).alias("n_tags"),
    )
    out.write_parquet(out_path)
    vocab_path.write_text(json.dumps({"upload_type": upload_vocab, "video_type": VIDEO_TYPE_CODES}, indent=1))
    return {"videos": out.height, "authors": out["author_id"].n_unique(), "upload_types": len(upload_vocab)}


def build_all(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> dict:
    processed_dir.mkdir(parents=True, exist_ok=True)
    stats = {"log": build_log(raw_dir, processed_dir / "log.parquet")}
    stats["user"] = build_user(raw_dir, processed_dir / "user.parquet")
    stats["video"] = build_video(raw_dir, processed_dir / "video.parquet", processed_dir / "video_vocab.json")
    (processed_dir / "build_stats.json").write_text(json.dumps(stats, indent=1))
    return stats
