"""Point-in-time features. Every statistic for a row uses only rows with ts strictly earlier (same request excluded).

Layout on disk (all sorted by row_id, aligned 1:1 with log.parquet):
  feat_<group>.parquet  Int32 counts  <group>_{n,click,lv}_{1d,7d,all}  (+ user_gap_s for the user group)
  priors.json           train-set base rates used for smoothing and the tab prior
load_split() fills a float32 matrix column by column so the full table never sits in memory.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from kurec.config import PROCESSED_DIR
from kurec.split import SPLIT_CODES

SMOOTH_A = 20.0
WINDOWS_FULL = {"1d": "1d", "7d": "7d", "all": None}
STAT_SRC = {"n": "one", "click": "click", "lv": "lv"}
ROLLING_GROUPS = {  # prefix: (key columns, windows)
    "video": (["video_id"], WINDOWS_FULL),
    "author": (["author_id"], WINDOWS_FULL),
    "user": (["user_id"], {"1d": "1d", "7d": "7d"}),
    "utab": (["user_id", "tab"], {"all": None}),
    "ua": (["user_id", "author_id"], {"all": None}),
    "utag": (["user_id", "tag_first"], {"all": None}),
    "uv": (["user_id", "video_id"], {"all": None}),
}
LABELS_EVAL = ["is_click", "long_view", "is_like", "is_follow"]
META_COLS = ["row_id", "user_id", "video_id", "tab", "split", *LABELS_EVAL]

USER_STATIC = ["user_active_degree", "is_live_streamer", "is_video_author", "follow_user_num", "fans_user_num",
               "friend_user_num", "register_days", *[f"onehot_feat{i}" for i in range(18)]]
VIDEO_STATIC = ["upload_type", "video_type", "tag_first", "n_tags", "music_type", "aspect", "visible_status", "video_age_days"]
CONTEXT = ["tab", "hour", "weekday", "duration_ms", "tab_prior_click", "user_gap_s"]
ROLLING = (
    [f"video_{s}_{w}" for w in ("1d", "7d", "all") for s in ("n", "click", "lv")]
    + ["video_ctr_7d", "video_ctr_all", "video_lvr_7d", "video_lvr_all"]
    + [f"author_{s}_{w}" for w in ("1d", "7d", "all") for s in ("n", "click", "lv")]
    + ["author_ctr_7d", "author_ctr_all", "author_lvr_7d", "author_lvr_all"]
    + [f"user_{s}_{w}" for w in ("1d", "7d") for s in ("n", "click", "lv")]
    + ["user_ctr_7d", "user_lvr_7d"]
    + ["utab_n_all", "utab_click_all", "utab_ctr_all"]
    + ["ua_n_all", "ua_click_all", "ua_lv_all", "ua_ctr_all"]
    + ["utag_n_all", "utag_click_all", "utag_ctr_all"]
    + ["uv_n_all"]
)
F1_FEATURES = CONTEXT + USER_STATIC + VIDEO_STATIC + ROLLING
F1_CATEGORICAL = ["tab", "weekday", "user_active_degree", "is_live_streamer", *[f"onehot_feat{i}" for i in range(18)],
                  "upload_type", "video_type", "tag_first", "music_type"]
FEATURE_SETS = {"F1": (F1_FEATURES, F1_CATEGORICAL)}


def strictly_before_stats(df: pl.DataFrame, key: list[str], prefix: str, windows: dict[str, str | None]) -> pl.DataFrame:
    """row_id + Int32 columns f"{prefix}_{n|click|lv}_{window}" over rows with the same key and ts < this row's ts.

    Works on the (key, ts)-aggregated table so the same-timestamp block is excluded by construction, and avoids
    `Expr.over(key)` (which materialises per group and blows up with millions of keys): cumulative sums use a
    forward-filled group offset on the sorted table, time windows use DataFrame.rolling(group_by=key, closed="left").
    """
    srcs = list(STAT_SRC.values())
    rows = df.select(
        "row_id", *key, "ts",
        pl.lit(1, dtype=pl.Int32).alias("one"),
        pl.col("is_click").cast(pl.Int32).alias("click"),
        pl.col("long_view").cast(pl.Int32).alias("lv"),
    )
    agg = rows.group_by([*key, "ts"]).agg([pl.col(c).sum() for c in srcs]).sort([*key, "ts"])
    new_group = pl.any_horizontal([pl.col(k) != pl.col(k).shift(1, fill_value=None) for k in key]).fill_null(True)
    out = agg.select(*key, "ts")
    for w, period in windows.items():
        names = {src: f"{prefix}_{stat}_{w}" for stat, src in STAT_SRC.items()}
        if period is None:  # strictly-before cumulative = global cum_sum - own value - offset at the group start
            exprs = []
            for src in srcs:
                cum = pl.col(src).cum_sum()
                offset = pl.when(new_group).then(cum - pl.col(src)).otherwise(None).forward_fill()
                exprs.append((cum - pl.col(src) - offset).cast(pl.Int32).alias(names[src]))
            out = out.hstack(agg.select(exprs))
        else:
            win = agg.rolling(index_column="ts", period=period, group_by=key, closed="left").agg(
                [pl.col(src).sum().cast(pl.Int32).alias(names[src]) for src in srcs]
            )
            out = out.join(win, on=[*key, "ts"], how="left")
    stat_cols = [c for c in out.columns if c not in key and c != "ts"]
    return rows.select("row_id", *key, "ts").join(out, on=[*key, "ts"], how="left").select("row_id", *stat_cols)


def _user_gap(base: pl.DataFrame) -> pl.DataFrame:
    """Seconds since the user's previous distinct request timestamp (null for the first)."""
    req = (
        base.select("user_id", "ts").unique().sort(["user_id", "ts"])
        .with_columns(user_gap_s=(pl.col("ts") - pl.col("ts").shift(1).over("user_id")).dt.total_seconds().cast(pl.Float32))
    )
    return base.select("row_id", "user_id", "ts").join(req, on=["user_id", "ts"], how="left").select("row_id", "user_gap_s")


def build_rolling_features(processed_dir: Path = PROCESSED_DIR) -> dict:
    log = pl.read_parquet(processed_dir / "log.parquet", columns=["row_id", "user_id", "video_id", "ts", "tab", "split", "is_click", "long_view"])
    video = pl.read_parquet(processed_dir / "video.parquet", columns=["video_id", "author_id", "tag_first"])
    train = log.filter(pl.col("split") == SPLIT_CODES["train"])
    tab_rates = train.group_by("tab").agg(click=pl.col("is_click").mean(), lv=pl.col("long_view").mean())
    priors = {
        "click": float(train["is_click"].mean()),
        "lv": float(train["long_view"].mean()),
        "tab_click": {str(int(t)): float(c) for t, c, _ in tab_rates.iter_rows()},
        "tab_lv": {str(int(t)): float(v) for t, _, v in tab_rates.iter_rows()},
        "smooth_a": SMOOTH_A,
    }
    (processed_dir / "priors.json").write_text(json.dumps(priors, indent=1))
    del train
    base = log.join(video, on="video_id", how="left")
    del log
    stats = {}
    for prefix, (key, windows) in ROLLING_GROUPS.items():
        t0 = time.time()
        feat = strictly_before_stats(base, key, prefix, windows)
        if prefix == "user":
            feat = feat.join(_user_gap(base), on="row_id", how="left")
        feat = feat.sort("row_id")
        feat.write_parquet(processed_dir / f"feat_{prefix}.parquet", compression="zstd")
        stats[prefix] = {"columns": feat.width - 1, "seconds": round(time.time() - t0, 1)}
        print(f"feat_{prefix}: {feat.width - 1} columns in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        del feat
    return stats


def _rate(num: str, den: str, prior: float) -> pl.Expr:
    return ((pl.col(num) + SMOOTH_A * prior) / (pl.col(den) + SMOOTH_A)).cast(pl.Float32)


def _derived_rates(prefix: str, windows: list[str], priors: dict) -> list[pl.Expr]:
    exprs = []
    for w in windows:
        exprs.append(_rate(f"{prefix}_click_{w}", f"{prefix}_n_{w}", priors["click"]).alias(f"{prefix}_ctr_{w}"))
        exprs.append(_rate(f"{prefix}_lv_{w}", f"{prefix}_n_{w}", priors["lv"]).alias(f"{prefix}_lvr_{w}"))
    return exprs


def load_split(processed_dir: Path, split_codes: list[int], feature_names: list[str]) -> tuple[np.ndarray, pl.DataFrame]:
    """Float32 matrix (rows of the given splits x feature_names) plus a meta frame (META_COLS), same row order."""
    log = pl.read_parquet(processed_dir / "log.parquet",
                          columns=["row_id", "user_id", "video_id", "date", "hourmin", "tab", "split", "duration_ms", *LABELS_EVAL])
    mask = log["split"].is_in(split_codes)
    log = log.filter(mask)
    meta = log.select(META_COLS)
    col = {c: i for i, c in enumerate(feature_names)}
    X = np.full((log.height, len(feature_names)), np.nan, dtype=np.float32)
    filled = set()

    def put(df: pl.DataFrame) -> None:
        for c in df.columns:
            if c in col:
                X[:, col[c]] = df[c].cast(pl.Float32).to_numpy()
                filled.add(c)

    priors = json.loads((processed_dir / "priors.json").read_text())
    tab_prior = {int(k): v for k, v in priors["tab_click"].items()}
    date = pl.col("date").cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d")
    put(log.select(
        "tab",
        hour=(pl.col("hourmin") // 100).cast(pl.Int8),
        weekday=date.dt.weekday().cast(pl.Int8),
        duration_ms=pl.when(pl.col("duration_ms") > 0).then(pl.col("duration_ms")).otherwise(None),
        tab_prior_click=pl.col("tab").cast(pl.Int64).replace_strict(tab_prior, default=priors["click"], return_dtype=pl.Float32),
    ))
    user = pl.read_parquet(processed_dir / "user.parquet")
    put(log.select("user_id").join(user, on="user_id", how="left").drop("user_id"))
    del user
    video = pl.read_parquet(processed_dir / "video.parquet")
    put(log.select("video_id", "date").join(video, on="video_id", how="left")
        .with_columns(video_age_days=(date - pl.col("upload_dt")).dt.total_days().cast(pl.Float32))
        .drop("video_id", "date", "upload_dt", "author_id"))
    del video
    row_ids = log["row_id"]
    for prefix, (_, windows) in ROLLING_GROUPS.items():
        wanted = [c for c in feature_names if c.startswith(prefix + "_")]
        if not wanted:
            continue
        f = pl.read_parquet(processed_dir / f"feat_{prefix}.parquet").filter(mask)
        assert f["row_id"].equals(row_ids), f"feat_{prefix}.parquet is not aligned with log.parquet"
        rate_windows = [w for w in windows if prefix in ("video", "author", "user", "utab", "ua", "utag") and w != "1d"]
        if rate_windows:
            f = f.with_columns(_derived_rates(prefix, rate_windows, priors))
        put(f)
        del f
    missing = [c for c in feature_names if c not in filled]
    assert not missing, f"features not produced: {missing}"
    return X, meta
