# Day 1 Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the raw KuaiRand-1K CSVs into a leak-free feature pipeline, a tested metrics module, and two baselines (B0 heuristic scorers, B1 LightGBM), each archived under `runs/` with a row in `docs/EXPERIMENT_LOG.md`.

**Architecture:** `kurec/data.py` converts CSVs to compact parquet (dedup, time-sorted, `row_id`); `kurec/features.py` computes per-key "strictly before `ts`" rolling statistics into per-group parquet files aligned on `row_id`, and assembles a float32 matrix per split without ever holding the full 11.7M × 80 table; `kurec/metrics.py` implements AUC/GAUC/LogLoss/calibration/bootstrap; `kurec/train.py` runs a config (column scorer or LightGBM), evaluates on test / test-tab1 / random for both labels, and writes the run archive. Memory ceiling: ~2.5 GB peak (PLAN §8).

**Tech Stack:** Python 3.11 (conda `rec`: `D:/code/miniconda3/envs/rec/python.exe`), polars 2.0, numpy, scipy, lightgbm 4.7, pytest. Spec: `docs/BASELINE.zh-CN.md` §3, data facts: `docs/EDA.zh-CN.md` §7–8. CLAUDE.md says **commit only when asked**, so tasks end with "run the full suite", not with a commit.

Run every command from `D:\sideProjects\kuairank` with `PY=D:/code/miniconda3/envs/rec/python.exe`. Tests: `$PY -m pytest -q`.

---

## File structure

| File | Responsibility |
| --- | --- |
| `pyproject.toml` | pytest config (`testpaths`, `pythonpath`) |
| `kurec/__init__.py` | package marker |
| `kurec/config.py` | paths (env-overridable for Kaggle), raw file names |
| `kurec/split.py` | split constants + `split_expr()` |
| `kurec/data.py` | CSV schemas, `build_log` / `build_user` / `build_video` / `build_all` |
| `kurec/metrics.py` | `auc`, `per_group_auc`, `gauc`, `gauc_bootstrap`, `logloss`, `calibration_ratio`, `ece`, `evaluate` |
| `kurec/features.py` | `strictly_before_stats`, `build_rolling_features`, `load_split`, `F1_FEATURES`, `F1_CATEGORICAL` |
| `kurec/models/__init__.py` | package marker |
| `kurec/models/lgbm.py` | `fit`, `predict`, `importance` |
| `kurec/train.py` | `run_experiment(config)` → `runs/<id>/` |
| `scripts/build_data.py`, `scripts/build_features.py`, `scripts/run_experiment.py` | thin CLIs |
| `configs/b0_*.json`, `configs/b1_*.json` | one file per run |
| `tests/conftest.py`, `tests/test_*.py` | synthetic fixtures + unit tests |

---

### Task 1: Package skeleton, config, split

**Files:**
- Create: `pyproject.toml`, `kurec/__init__.py`, `kurec/config.py`, `kurec/split.py`, `tests/conftest.py`, `tests/test_split.py`

- [x] **Step 1: Write pytest config and package markers**

`pyproject.toml`:
```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
filterwarnings = ["ignore::DeprecationWarning"]
```
`kurec/__init__.py`: empty file.

- [x] **Step 2: Write the shared fixture**

`tests/conftest.py`:
```python
"""Synthetic fixtures. tiny_log has a timestamp tie (rows 0/1 = one request) and one random row."""
import polars as pl
import pytest


@pytest.fixture
def tiny_log() -> pl.DataFrame:
    return pl.DataFrame({
        "user_id": [1, 1, 1, 2, 2, 1],
        "video_id": [10, 11, 10, 12, 10, 13],
        "date": [20220408, 20220408, 20220422, 20220429, 20220429, 20220430],
        "hourmin": [900, 900, 1200, 800, 800, 2300],
        "time_ms": [1000, 1000, 2000, 3000, 3000, 4000],
        "is_click": [1, 0, 1, 0, 1, 0],
        "is_like": [0, 0, 0, 0, 1, 0],
        "is_follow": [0] * 6,
        "is_comment": [0] * 6,
        "is_forward": [0] * 6,
        "is_hate": [0] * 6,
        "long_view": [1, 0, 0, 0, 1, 0],
        "is_profile_enter": [0] * 6,
        "play_time_ms": [5000, 0, 9000, 0, 20000, 0],
        "duration_ms": [7000, 8000, 9000, 0, 11000, 12000],
        "profile_stay_time": [0] * 6,
        "comment_stay_time": [0] * 6,
        "is_rand": [0, 0, 0, 0, 0, 1],
        "tab": [1, 1, 0, 1, 1, 1],
    })


@pytest.fixture
def tiny_users() -> pl.DataFrame:
    onehot = {f"onehot_feat{i}": [i % 3, None] for i in range(18)}
    return pl.DataFrame({
        "user_id": [1, 2],
        "user_active_degree": ["full_active", "2_14_day_new"],
        "is_lowactive_period": [0, 0],
        "is_live_streamer": [-124, 1],
        "is_video_author": [1, 0],
        "follow_user_num": [514, 3],
        "follow_user_num_range": ["500+", "(0,10]"],
        "fans_user_num": [150, 0],
        "fans_user_num_range": ["[100,1k)", "0"],
        "friend_user_num": [34, 0],
        "friend_user_num_range": ["[30,60)", "0"],
        "register_days": [799, 25],
        "register_days_range": ["730+", "15-30"],
        **onehot,
    })


@pytest.fixture
def tiny_videos() -> pl.DataFrame:
    return pl.DataFrame({
        "video_id": [10, 11, 12, 13],
        "author_id": [100, 100, 200, 300],
        "video_type": ["NORMAL", "AD", None, "NORMAL"],
        "upload_dt": ["2022-04-07", "2022-04-01", None, "2022-04-30"],
        "upload_type": ["LongImport", "Kmovie", "LongImport", None],
        "visible_status": [0.0, 1.0, None, 0.0],
        "video_duration": [7000.0, 8000.0, None, 12000.0],
        "server_width": [720.0, 0.0, 1080.0, None],
        "server_height": [1280.0, 1280.0, 1920.0, 1280.0],
        "music_id": [1, 2, 3, 4],
        "music_type": [9.0, None, 4.0, 4.0],
        "tag": ["12,65", "3", None, "7,8,9"],
    })
```

- [x] **Step 3: Write the failing split test**

`tests/test_split.py`:
```python
import polars as pl

from kurec.split import SPLIT_CODES, split_expr


def test_split_codes_are_stable():
    assert SPLIT_CODES == {"train": 0, "valid": 1, "test": 2, "random": 3}


def test_split_by_date_then_random_overrides(tiny_log):
    out = tiny_log.with_columns(split_expr())
    assert out["split"].to_list() == [0, 0, 1, 2, 2, 3]
    assert out["split"].dtype == pl.UInt8
```

- [x] **Step 4: Run it to verify it fails**

Run: `$PY -m pytest tests/test_split.py -q`
Expected: `ModuleNotFoundError: No module named 'kurec.split'`

- [x] **Step 5: Write config and split**

`kurec/config.py`:
```python
"""Paths and raw file names. Override DATA/RUNS dirs with env vars on Kaggle."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("KUREC_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw" / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = Path(os.environ.get("KUREC_RUNS_DIR", PROJECT_ROOT / "runs"))

LOG_FILES = {
    "standard": ["log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv"],
    "random": ["log_random_4_22_to_5_08_1k.csv"],
}
USER_FILE = "user_features_1k.csv"
VIDEO_FILE = "video_features_basic_1k.csv"
```

`kurec/split.py`:
```python
"""Fixed evaluation protocol (PLAN §4): time split by `date`; random-exposure rows are their own split."""
from __future__ import annotations

import polars as pl

TRAIN_END = 20220421
VALID_END = 20220428
SPLIT_CODES = {"train": 0, "valid": 1, "test": 2, "random": 3}
SPLIT_NAMES = {v: k for k, v in SPLIT_CODES.items()}


def split_expr(date: str = "date", is_rand: str = "is_rand") -> pl.Expr:
    return (
        pl.when(pl.col(is_rand) == 1).then(pl.lit(SPLIT_CODES["random"]))
        .when(pl.col(date) <= TRAIN_END).then(pl.lit(SPLIT_CODES["train"]))
        .when(pl.col(date) <= VALID_END).then(pl.lit(SPLIT_CODES["valid"]))
        .otherwise(pl.lit(SPLIT_CODES["test"]))
        .cast(pl.UInt8)
        .alias("split")
    )
```

- [x] **Step 6: Run the test to verify it passes**

Run: `$PY -m pytest tests/test_split.py -q`
Expected: `2 passed`

---

### Task 2: Data pipeline (CSV → parquet)

**Files:**
- Create: `kurec/data.py`, `tests/test_data.py`

- [x] **Step 1: Write the failing tests**

`tests/test_data.py`:
```python
import json

import polars as pl

from kurec.config import LOG_FILES, USER_FILE, VIDEO_FILE
from kurec.data import build_log, build_user, build_video


def write_raw(tmp_path, tiny_log, tiny_users, tiny_videos):
    raw = tmp_path / "raw"
    raw.mkdir()
    std = tiny_log.filter(pl.col("is_rand") == 0)
    std = pl.concat([std, std.head(1)])  # one exact duplicate row, like tab 5/6 in the real data
    std.filter(pl.col("date") <= 20220421).write_csv(raw / LOG_FILES["standard"][0])
    std.filter(pl.col("date") > 20220421).write_csv(raw / LOG_FILES["standard"][1])
    tiny_log.filter(pl.col("is_rand") == 1).write_csv(raw / LOG_FILES["random"][0])
    tiny_users.write_csv(raw / USER_FILE)
    tiny_videos.write_csv(raw / VIDEO_FILE)
    return raw


def test_build_log_dedupes_sorts_and_labels(tmp_path, tiny_log, tiny_users, tiny_videos):
    raw = write_raw(tmp_path, tiny_log, tiny_users, tiny_videos)
    out = tmp_path / "log.parquet"
    stats = build_log(raw, out)
    df = pl.read_parquet(out)
    assert stats["rows_raw"] == 7 and stats["rows"] == 6 and stats["duplicates_removed"] == 1
    assert df["time_ms"].is_sorted()
    assert df["row_id"].to_list() == [0, 1, 2, 3, 4, 5]
    assert df["split"].to_list() == [0, 0, 1, 2, 2, 3]
    assert df["ts"].dtype == pl.Datetime("ms")
    assert df["user_id"].dtype == pl.UInt32 and df["is_click"].dtype == pl.Int8 and df["tab"].dtype == pl.Int8
    assert stats["rows_by_split"] == {"train": 2, "valid": 1, "test": 2, "random": 1}


def test_build_user_encodes_sentinels(tmp_path, tiny_log, tiny_users, tiny_videos):
    raw = write_raw(tmp_path, tiny_log, tiny_users, tiny_videos)
    build_user(raw, tmp_path / "user.parquet")
    u = pl.read_parquet(tmp_path / "user.parquet")
    assert u["user_active_degree"].to_list() == [0, 4]
    assert u["is_live_streamer"].to_list() == [2, 1]  # -124 -> 2 (unknown)
    assert u["onehot_feat0"].to_list() == [0, -1]  # null -> -1
    assert "is_lowactive_period" not in u.columns and "follow_user_num_range" not in u.columns
    assert u["user_id"].dtype == pl.UInt32


def test_build_video_encodes_tags_types_dates(tmp_path, tiny_log, tiny_users, tiny_videos):
    raw = write_raw(tmp_path, tiny_log, tiny_users, tiny_videos)
    build_video(raw, tmp_path / "video.parquet", tmp_path / "video_vocab.json")
    v = pl.read_parquet(tmp_path / "video.parquet").sort("video_id")
    vocab = json.loads((tmp_path / "video_vocab.json").read_text())
    assert v["tag_first"].to_list() == [12, 3, -1, 7]
    assert v["n_tags"].to_list() == [2, 1, 0, 3]
    assert v["video_type"].to_list() == [0, 1, 2, 0]
    assert vocab["upload_type"]["LongImport"] == 0  # most frequent first
    assert v["upload_type"].to_list() == [0, vocab["upload_type"]["Kmovie"], 0, vocab["upload_type"]["UNKNOWN"]]
    assert v["upload_dt"].dtype == pl.Date and v["upload_dt"][2] is None
    assert v["aspect"][1] is None and abs(v["aspect"][0] - 1280 / 720) < 1e-6
    assert v["music_type"].to_list() == [9, -1, 4, 4]
    assert v["author_id"].dtype == pl.UInt32
```

- [x] **Step 2: Run to verify they fail**

Run: `$PY -m pytest tests/test_data.py -q`
Expected: `ModuleNotFoundError: No module named 'kurec.data'`

- [x] **Step 3: Write `kurec/data.py`**

```python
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
            ts=pl.from_epoch("time_ms", time_unit="ms"),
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


def build_user(raw_dir: Path, out_path: Path) -> dict:
    uf = pl.read_csv(raw_dir / USER_FILE)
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


def build_video(raw_dir: Path, out_path: Path, vocab_path: Path) -> dict:
    vf = pl.read_csv(
        raw_dir / VIDEO_FILE,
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
```

- [x] **Step 4: Run tests**

Run: `$PY -m pytest tests/test_data.py -q`
Expected: `3 passed`

---

### Task 3: Metrics

**Files:**
- Create: `kurec/metrics.py`, `tests/test_metrics.py`

- [x] **Step 1: Write the failing tests**

`tests/test_metrics.py`:
```python
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from kurec.metrics import auc, calibration_ratio, ece, evaluate, gauc, gauc_bootstrap, logloss, per_group_auc

# user 1: AUC 1 (n=2, pos=1); user 2: AUC 5/6 (n=5, pos=2); user 3: all negative -> skipped
Y = np.array([0, 1, 0, 1, 1, 0, 0, 0, 0])
S = np.array([0.2, 0.9, 0.5, 0.4, 0.9, 0.1, 0.3, 0.3, 0.7])
G = np.array([1, 1, 2, 2, 2, 2, 2, 3, 3])


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = rng.integers(0, 10, 500) / 10
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert np.isnan(auc(np.zeros(5), s[:5]))


def test_per_group_auc_skips_single_class_users():
    ids, aucs, ns, npos = per_group_auc(Y, S, G)
    assert ids.tolist() == [1, 2]
    assert aucs.tolist() == pytest.approx([1.0, 5 / 6])
    assert ns.tolist() == [2, 5] and npos.tolist() == [1, 2]


def test_gauc_weightings():
    assert gauc(Y, S, G, "sample") == pytest.approx((1 * 2 + 5 / 6 * 5) / 7)
    assert gauc(Y, S, G, "none") == pytest.approx((1 + 5 / 6) / 2)
    assert gauc(Y, S, G, "positive") == pytest.approx((1 * 1 + 5 / 6 * 2) / 3)
    assert np.isnan(gauc(np.zeros(3), S[:3], G[:3]))


def test_gauc_bootstrap_brackets_point_estimate():
    point, lo, hi = gauc_bootstrap(Y, S, G, n_boot=200, seed=1)
    assert point == pytest.approx(gauc(Y, S, G))
    assert lo <= point <= hi
    y = np.array([0, 1, 0, 1]); s = np.array([0.1, 0.9, 0.2, 0.8]); g = np.array([1, 1, 2, 2])
    assert gauc_bootstrap(y, s, g, n_boot=50) == (1.0, 1.0, 1.0)


def test_logloss_calibration_ece():
    assert logloss(np.array([1, 0]), np.array([0.5, 0.5])) == pytest.approx(np.log(2))
    assert calibration_ratio(np.array([1, 0, 0, 0]), np.full(4, 0.5)) == pytest.approx(2.0)
    assert ece(np.array([0, 1] * 5), np.full(10, 0.5)) == pytest.approx(0.0)
    assert ece(np.array([0, 0, 1, 1]), np.array([0.05, 0.05, 0.95, 0.95])) == pytest.approx(0.05)


def test_evaluate_bundle_keys_and_coverage():
    m = evaluate(Y, S, G, bootstrap=20)
    for k in ["auc", "gauc", "gauc_positive", "gauc_lo", "gauc_hi", "logloss", "calib_ratio", "ece", "n", "n_users", "coverage"]:
        assert k in m
    assert m["n"] == 9 and m["n_users"] == 2 and m["coverage"] == pytest.approx(7 / 9)
    assert evaluate(Y, S, G)["gauc_lo"] is None
```

- [x] **Step 2: Run to verify they fail**

Run: `$PY -m pytest tests/test_metrics.py -q`
Expected: `ModuleNotFoundError: No module named 'kurec.metrics'`

- [x] **Step 3: Write `kurec/metrics.py`**

```python
"""Ranking metrics. GAUC = per-user AUC averaged with weights (default: user sample count), users with one class skipped."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auc(y, s) -> float:
    y = np.asarray(y).astype(np.int8)
    s = np.asarray(s, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)  # average ranks -> ties count 0.5, same as ROC AUC
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def per_group_auc(y, s, g):
    """Return (group_ids, auc, n, n_pos) over groups that contain both classes."""
    y = np.asarray(y).astype(np.int8)
    s = np.asarray(s, dtype=np.float64)
    g = np.asarray(g)
    order = np.argsort(g, kind="stable")
    y, s, g = y[order], s[order], g[order]
    bounds = np.flatnonzero(np.diff(g)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [g.size]])
    ids, aucs, ns, npos = [], [], [], []
    for a, b in zip(starts, ends):
        yy = y[a:b]
        p = int(yy.sum())
        if p == 0 or p == b - a:
            continue
        ids.append(g[a])
        aucs.append(auc(yy, s[a:b]))
        ns.append(b - a)
        npos.append(p)
    return np.array(ids), np.array(aucs, dtype=np.float64), np.array(ns, dtype=np.int64), np.array(npos, dtype=np.int64)


def _weights(ns, npos, weighting: str):
    if weighting == "sample":
        return ns.astype(np.float64)
    if weighting == "positive":
        return npos.astype(np.float64)
    if weighting == "none":
        return np.ones(ns.size)
    raise ValueError(f"unknown weighting {weighting!r}")


def gauc(y, s, g, weighting: str = "sample") -> float:
    _, aucs, ns, npos = per_group_auc(y, s, g)
    if aucs.size == 0:
        return float("nan")
    return float(np.average(aucs, weights=_weights(ns, npos, weighting)))


def gauc_bootstrap(y, s, g, n_boot: int = 1000, seed: int = 0, weighting: str = "sample"):
    """Resample users with replacement; per-user AUCs are fixed so this is cheap. Returns (point, lo95, hi95)."""
    _, aucs, ns, npos = per_group_auc(y, s, g)
    if aucs.size == 0:
        return float("nan"), float("nan"), float("nan")
    w = _weights(ns, npos, weighting)
    point = float(np.average(aucs, weights=w))
    rng = np.random.default_rng(seed)
    k = aucs.size
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, k, k)
        vals[i] = np.average(aucs[idx], weights=w[idx])
    return point, float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def logloss(y, p, eps: float = 1e-7) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_ratio(y, p) -> float:
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(p) / np.mean(y)) if y.mean() > 0 else float("nan")


def ece(y, p, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def evaluate(y, s, g, weighting: str = "sample", bootstrap: int = 0, seed: int = 0) -> dict:
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    g = np.asarray(g)
    _, aucs, ns, npos = per_group_auc(y, s, g)
    out = {
        "auc": auc(y, s),
        "gauc": float(np.average(aucs, weights=_weights(ns, npos, weighting))) if aucs.size else float("nan"),
        "gauc_positive": float(np.average(aucs, weights=npos)) if aucs.size else float("nan"),
        "gauc_lo": None,
        "gauc_hi": None,
        "logloss": logloss(y, s),
        "calib_ratio": calibration_ratio(y, s),
        "ece": ece(y, s),
        "pos_rate": float(np.mean(y)),
        "n": int(y.size),
        "n_users": int(aucs.size),
        "coverage": float(ns.sum() / y.size) if y.size else float("nan"),
    }
    if bootstrap:
        _, lo, hi = gauc_bootstrap(y, s, g, n_boot=bootstrap, seed=seed, weighting=weighting)
        out["gauc_lo"], out["gauc_hi"] = lo, hi
    return out
```

- [x] **Step 4: Run tests**

Run: `$PY -m pytest tests/test_metrics.py -q`
Expected: `6 passed`

---

### Task 4: Strictly-before rolling features

**Files:**
- Create: `kurec/features.py`, `tests/test_features.py`

- [x] **Step 1: Write the failing tests**

`tests/test_features.py`:
```python
import numpy as np
import polars as pl
import pytest

from kurec.data import build_all
from kurec.features import F1_FEATURES, build_rolling_features, load_split, strictly_before_stats
from kurec.split import SPLIT_CODES
from tests.test_data import write_raw

H = 3_600_000  # ms per hour


def frame(ts_ms, key, click, lv):
    return pl.DataFrame({
        "row_id": pl.Series(range(len(ts_ms)), dtype=pl.UInt32),
        "k": key,
        "ts": pl.Series(ts_ms, dtype=pl.Int64),
        "is_click": pl.Series(click, dtype=pl.Int8),
        "long_view": pl.Series(lv, dtype=pl.Int8),
    }).with_columns(pl.from_epoch("ts", time_unit="ms"))


def test_strictly_before_excludes_ties_and_respects_windows():
    df = frame([0, 0, 25 * H, 26 * H, 0], [1, 1, 1, 1, 2], [1, 0, 1, 1, 1], [1, 1, 0, 1, 0])
    out = strictly_before_stats(df, ["k"], "v", {"1d": "1d", "7d": "7d", "all": None}).sort("row_id")
    assert out["v_n_all"].to_list() == [0, 0, 2, 3, 0]
    assert out["v_click_all"].to_list() == [0, 0, 1, 2, 0]
    assert out["v_lv_all"].to_list() == [0, 0, 2, 2, 0]
    assert out["v_n_1d"].to_list() == [0, 0, 0, 1, 0]
    assert out["v_click_1d"].to_list() == [0, 0, 0, 1, 0]
    assert out["v_lv_1d"].to_list() == [0, 0, 0, 0, 0]
    assert out["v_n_7d"].to_list() == [0, 0, 2, 3, 0]
    assert out["v_n_all"].dtype == pl.Int32


def test_strictly_before_matches_brute_force_with_random_ties():
    rng = np.random.default_rng(3)
    n = 300
    ts = rng.integers(0, 10 * 24, n) * H  # hourly grid -> many ties
    key = rng.integers(0, 5, n)
    click = rng.integers(0, 2, n)
    lv = rng.integers(0, 2, n)
    df = frame(ts.tolist(), key.tolist(), click.tolist(), lv.tolist())
    out = strictly_before_stats(df, ["k"], "x", {"1d": "1d", "all": None}).sort("row_id")
    for w, span in [("1d", 24 * H), ("all", None)]:
        for i in range(n):
            m = (key == key[i]) & (ts < ts[i])
            if span is not None:
                m &= ts >= ts[i] - span
            assert out[f"x_n_{w}"][i] == m.sum()
            assert out[f"x_click_{w}"][i] == click[m].sum()


@pytest.fixture
def processed(tmp_path, tiny_log, tiny_users, tiny_videos):
    raw = write_raw(tmp_path, tiny_log, tiny_users, tiny_videos)
    proc = tmp_path / "processed"
    build_all(raw, proc)
    build_rolling_features(proc)
    return proc


def test_build_rolling_features_aligns_on_row_id(processed):
    v = pl.read_parquet(processed / "feat_video.parquet")
    assert v["row_id"].to_list() == [0, 1, 2, 3, 4, 5]
    # row 3 = (t=3000, user 2, video 10); earlier video-10 rows: row0 (click) and row2 (click)
    assert v["video_n_all"][3] == 2 and v["video_click_all"][3] == 2
    u = pl.read_parquet(processed / "feat_user.parquet")
    assert u["user_gap_s"][0] is None and u["user_gap_s"][2] == pytest.approx(1.0)
    assert u["user_n_7d"][2] == 2  # user 1 saw rows 0,1 before t=2000
    for p in ["author", "utab", "ua", "utag", "uv"]:
        assert (processed / f"feat_{p}.parquet").exists()


def test_load_split_builds_float32_matrix(processed):
    X, meta = load_split(processed, [SPLIT_CODES["test"]], F1_FEATURES)
    assert X.dtype == np.float32 and X.shape == (2, len(F1_FEATURES))
    assert meta["row_id"].to_list() == [3, 4] and meta["user_id"].to_list() == [2, 2]
    col = {c: i for i, c in enumerate(F1_FEATURES)}
    assert X[0, col["hour"]] == 8 and X[0, col["tab"]] == 1
    assert X[0, col["video_n_all"]] == 2 and X[0, col["video_ctr_all"]] == pytest.approx((2 + 20 * 0.5) / (2 + 20))
    assert np.isnan(X[0, col["duration_ms"]]) and X[1, col["duration_ms"]] == 11000
    assert X[0, col["tab_prior_click"]] == pytest.approx(0.5)  # train rows (0,1) are tab 1 with clicks 1,0
    assert X[0, col["video_age_days"]] == 22  # 2022-04-29 - 2022-04-07
    assert X[0, col["user_active_degree"]] == 4 and X[0, col["is_live_streamer"]] == 1
    X1, _ = load_split(processed, [SPLIT_CODES["train"], SPLIT_CODES["valid"]], ["video_n_all"])
    assert X1.shape == (3, 1)
```

- [x] **Step 2: Run to verify they fail**

Run: `$PY -m pytest tests/test_features.py -q`
Expected: `ModuleNotFoundError: No module named 'kurec.features'`

- [x] **Step 3: Write `kurec/features.py`**

```python
"""Point-in-time features. Every statistic for a row uses only rows with ts strictly earlier (same request excluded).

Layout on disk (all sorted by row_id, aligned 1:1 with log.parquet):
  feat_<group>.parquet  Int32 counts  <group>_{n,click,lv}_{1d,7d,all}  (+ user_gap_s for the user group)
  priors.json           train-set base rates used for smoothing and the tab prior
load_split() fills a float32 matrix column by column so the full table never sits in memory.
"""
from __future__ import annotations

import json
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
    """row_id + Int32 columns f"{prefix}_{n|click|lv}_{window}" over rows with the same key and ts < this row's ts."""
    base = (
        df.select(
            "row_id", *key, "ts",
            pl.lit(1, dtype=pl.Int32).alias("one"),
            pl.col("is_click").cast(pl.Int32).alias("click"),
            pl.col("long_view").cast(pl.Int32).alias("lv"),
        )
        .sort([*key, "ts"], maintain_order=True)
    )
    exprs = []
    for w, period in windows.items():
        for stat, src in STAT_SRC.items():
            name = f"{prefix}_{stat}_{w}"
            if period is None:  # all history: cumulative minus the same-timestamp block
                e = pl.col(src).cum_sum().over(key) - pl.col(src).cum_sum().over([*key, "ts"])
            else:
                e = pl.col(src).rolling_sum_by("ts", period, closed="left").over(key)
            exprs.append(e.cast(pl.Int32).alias(name))
    return base.select("row_id", *exprs)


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
        feat = strictly_before_stats(base, key, prefix, windows)
        if prefix == "user":
            feat = feat.join(_user_gap(base), on="row_id", how="left")
        feat = feat.sort("row_id")
        feat.write_parquet(processed_dir / f"feat_{prefix}.parquet", compression="zstd")
        stats[prefix] = feat.width - 1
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
    """Float32 matrix (rows of the given splits × feature_names) plus a meta frame (META_COLS), same row order."""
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
```

- [x] **Step 4: Run tests**

Run: `$PY -m pytest tests/test_features.py -q`
Expected: `4 passed`. If polars rejects `rolling_sum_by(...).over(key)` with a "by column must be sorted" error, the frame is already sorted by `[*key, "ts"]`; add `.set_sorted("ts")` is not valid per group, so instead switch that branch to `base.rolling(index_column="ts", period=period, group_by=key, closed="left").agg(...)` and `hstack` the aggregate columns (ties share identical windows, so order within ties is irrelevant) — then re-run the brute-force test, which is the ground truth.

---

### Task 5: LightGBM wrapper

**Files:**
- Create: `kurec/models/__init__.py`, `kurec/models/lgbm.py`, `tests/test_lgbm.py`

- [x] **Step 1: Write the failing test**

`tests/test_lgbm.py`:
```python
import numpy as np

from kurec.metrics import auc
from kurec.models.lgbm import fit, importance, predict


def test_fit_predict_separable_data_with_nan_and_categorical():
    rng = np.random.default_rng(0)
    n = 4000
    x0 = rng.normal(size=n)
    cat = rng.integers(0, 4, n)
    y = ((x0 + (cat == 2) * 1.5 + rng.normal(scale=0.5, size=n)) > 0).astype(np.int8)
    X = np.column_stack([x0, cat, rng.normal(size=n)]).astype(np.float32)
    X[rng.random(n) < 0.1, 0] = np.nan
    names = ["x0", "cat", "noise"]
    booster, info = fit(X[:3000], y[:3000], X[3000:], y[3000:], names, ["cat"],
                        params={"min_data_in_leaf": 5, "num_leaves": 15}, num_rounds=200, early_stopping=20, log_fn=lambda *_: None)
    p = predict(booster, X[3000:])
    assert p.shape == (1000,) and 0 <= p.min() and p.max() <= 1
    assert auc(y[3000:], p) > 0.85
    assert 0 < info["best_iteration"] <= 200
    imp = importance(booster)
    assert imp[0][0] in ("x0", "cat") and imp[-1][0] == "noise"
```

- [x] **Step 2: Run to verify it fails**

Run: `$PY -m pytest tests/test_lgbm.py -q`
Expected: `ModuleNotFoundError: No module named 'kurec.models'`

- [x] **Step 3: Write the model wrapper**

`kurec/models/__init__.py`: empty.

`kurec/models/lgbm.py`:
```python
"""LightGBM binary classifier on a float32 matrix (NaN = missing)."""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np

DEFAULT_PARAMS = {
    "objective": "binary", "metric": "auc", "learning_rate": 0.05, "num_leaves": 127, "min_data_in_leaf": 200,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "num_threads": 16, "verbose": -1, "seed": 0, "max_bin": 255,
}


def fit(X_tr, y_tr, X_va, y_va, feature_names, categorical, params=None, num_rounds=2000, early_stopping=50, log_fn=print):
    p = {**DEFAULT_PARAMS, **(params or {})}
    ds_tr = lgb.Dataset(X_tr, label=y_tr, feature_name=list(feature_names), categorical_feature=list(categorical), free_raw_data=True)
    ds_va = lgb.Dataset(X_va, label=y_va, reference=ds_tr, free_raw_data=True)
    t0 = time.time()
    booster = lgb.train(
        p, ds_tr, num_boost_round=num_rounds, valid_sets=[ds_va], valid_names=["valid"],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False), lgb.log_evaluation(50)] if log_fn else [lgb.early_stopping(early_stopping, verbose=False)],
    )
    info = {"best_iteration": int(booster.best_iteration), "best_valid": {k: float(v) for k, v in booster.best_score["valid"].items()},
            "train_seconds": time.time() - t0, "params": p}
    log_fn(f"lgbm best_iteration={info['best_iteration']} valid={info['best_valid']} in {info['train_seconds']:.0f}s")
    return booster, info


def predict(booster, X) -> np.ndarray:
    return booster.predict(X, num_iteration=booster.best_iteration or None)


def importance(booster) -> list[tuple[str, float]]:
    gains = booster.feature_importance(importance_type="gain")
    pairs = sorted(zip(booster.feature_name(), gains.tolist()), key=lambda t: -t[1])
    return [(n, float(g)) for n, g in pairs]
```

- [x] **Step 4: Run test**

Run: `$PY -m pytest tests/test_lgbm.py -q`
Expected: `1 passed`

---

### Task 6: Experiment runner

**Files:**
- Create: `kurec/train.py`, `tests/test_train.py`

- [x] **Step 1: Write the failing tests (end-to-end on a synthetic 3,000-row dataset)**

`tests/test_train.py`:
```python
import json

import numpy as np
import polars as pl
import pytest

from kurec.config import LOG_FILES, USER_FILE, VIDEO_FILE
from kurec.data import build_all
from kurec.features import build_rolling_features
from kurec.train import run_experiment


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory, request):
    """20 users, 60 videos, 3,000 exposures over 4/08-5/08; click prob depends on a hidden video quality + hour."""
    root = tmp_path_factory.mktemp("syn")
    raw = root / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    n = 3000
    dates = np.array(sorted(rng.choice(np.arange(20220408, 20220431 + 8), n)))  # 4/08 .. 5/08 (int dates, gaps are fine)
    dates = np.where(dates > 20220430, dates - 20220430 + 20220500, dates)
    user = rng.integers(1, 21, n)
    video = rng.integers(0, 60, n)
    quality = rng.random(60)
    hour = rng.integers(0, 24, n)
    time_ms = (np.arange(n) * 60_000 + 1_649_000_000_000).astype(np.int64)
    pclick = 1 / (1 + np.exp(-(3 * (quality[video] - 0.5) + (hour > 18) * 0.5)))
    click = (rng.random(n) < pclick).astype(int)
    lv = (click & (rng.random(n) < 0.7)).astype(int)
    is_rand = ((dates >= 20220422) & (rng.random(n) < 0.05)).astype(int)
    log = pl.DataFrame({
        "user_id": user, "video_id": video, "date": dates, "hourmin": hour * 100, "time_ms": time_ms,
        "is_click": click, "is_like": (click & (rng.random(n) < 0.05)).astype(int), "is_follow": np.zeros(n, int),
        "is_comment": np.zeros(n, int), "is_forward": np.zeros(n, int), "is_hate": np.zeros(n, int), "long_view": lv,
        "is_profile_enter": np.zeros(n, int), "play_time_ms": click * 9000, "duration_ms": rng.integers(5000, 60000, n),
        "profile_stay_time": np.zeros(n, int), "comment_stay_time": np.zeros(n, int), "is_rand": is_rand, "tab": rng.integers(0, 2, n),
    })
    std = log.filter(pl.col("is_rand") == 0)
    std.filter(pl.col("date") <= 20220421).write_csv(raw / LOG_FILES["standard"][0])
    std.filter(pl.col("date") > 20220421).write_csv(raw / LOG_FILES["standard"][1])
    log.filter(pl.col("is_rand") == 1).write_csv(raw / LOG_FILES["random"][0])
    onehot = {f"onehot_feat{i}": rng.integers(0, 3, 20) for i in range(18)}
    pl.DataFrame({
        "user_id": np.arange(1, 21), "user_active_degree": ["full_active"] * 20, "is_lowactive_period": [0] * 20,
        "is_live_streamer": [-124] * 20, "is_video_author": [1] * 20, "follow_user_num": [5] * 20, "follow_user_num_range": ["(0,10]"] * 20,
        "fans_user_num": [0] * 20, "fans_user_num_range": ["0"] * 20, "friend_user_num": [0] * 20, "friend_user_num_range": ["0"] * 20,
        "register_days": [100] * 20, "register_days_range": ["91-180"] * 20, **onehot,
    }).write_csv(raw / USER_FILE)
    pl.DataFrame({
        "video_id": np.arange(60), "author_id": rng.integers(0, 10, 60), "video_type": ["NORMAL"] * 60, "upload_dt": ["2022-04-01"] * 60,
        "upload_type": ["LongImport"] * 60, "visible_status": [0.0] * 60, "video_duration": [10000.0] * 60, "server_width": [720.0] * 60,
        "server_height": [1280.0] * 60, "music_id": np.arange(60), "music_type": [4.0] * 60, "tag": [str(i % 7) for i in range(60)],
    }).write_csv(raw / VIDEO_FILE)
    proc = root / "processed"
    build_all(raw, proc)
    build_rolling_features(proc)
    return root, proc


def test_column_model_run(synthetic):
    root, proc = synthetic
    config = {"name": "b0_video_ctr", "label": "is_click", "feature_set": "F1",
              "model": {"type": "column", "column": "video_ctr_all"}, "eval": {"bootstrap": 20}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    m = json.loads((run_dir / "metrics.json").read_text())
    for name in ["test", "test_tab1", "random"]:
        assert set(m["results"][name]) == {"is_click", "long_view", "is_like", "is_follow"}
    assert m["results"]["test"]["is_click"]["gauc"] > 0.55  # quality signal is learnable from history
    assert m["results"]["random"]["is_click"]["gauc_lo"] is not None
    assert (run_dir / "config.json").exists() and (run_dir / "log.txt").exists() and (run_dir / "log_row.md").exists()


def test_lgbm_model_run(synthetic):
    root, proc = synthetic
    config = {"name": "b1_lgbm", "label": "is_click", "feature_set": "F1",
              "model": {"type": "lgbm", "params": {"min_data_in_leaf": 10, "num_leaves": 15}, "num_rounds": 100, "early_stopping": 20},
              "eval": {"bootstrap": 20}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["model"]["best_iteration"] > 0
    assert m["results"]["test"]["is_click"]["auc"] > 0.6
    assert (run_dir / "model.txt").exists() and (run_dir / "importance.csv").exists()
    assert "video_ctr_all" in [row.split(",")[0] for row in (run_dir / "importance.csv").read_text().splitlines()[1:]]
```

- [x] **Step 2: Run to verify they fail**

Run: `$PY -m pytest tests/test_train.py -q`
Expected: `ModuleNotFoundError: No module named 'kurec.train'`

- [x] **Step 3: Write `kurec/train.py`**

```python
"""config -> train -> evaluate -> runs/<timestamp>_<name>/{config.json, metrics.json, log.txt, log_row.md, model.txt, importance.csv}."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from kurec.config import PROCESSED_DIR, RUNS_DIR
from kurec.features import FEATURE_SETS, LABELS_EVAL, load_split
from kurec.metrics import evaluate
from kurec.models import lgbm
from kurec.split import SPLIT_CODES

EVAL_SETS = {  # name: (split codes, tab filter)
    "test": ([SPLIT_CODES["test"]], None),
    "test_tab1": ([SPLIT_CODES["test"]], 1),
    "random": ([SPLIT_CODES["random"]], None),
}


class Logger:
    def __init__(self, path: Path):
        self.path = path
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        line = f"[{time.time() - self.t0:7.1f}s] {msg}"
        print(line)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _column_scorer(column: str):
    def score(X, names):
        return X[:, names.index(column)].astype(np.float64)
    return score


def _nan_to_none(d):
    if isinstance(d, dict):
        return {k: _nan_to_none(v) for k, v in d.items()}
    if isinstance(d, float) and np.isnan(d):
        return None
    return d


def run_experiment(config: dict, processed_dir: Path = PROCESSED_DIR, runs_dir: Path = RUNS_DIR) -> Path:
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{config['name']}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    log = Logger(run_dir / "log.txt")
    label = config["label"]
    names, categorical = FEATURE_SETS[config.get("feature_set", "F1")]
    model_cfg = config["model"]
    model_info: dict = {"type": model_cfg["type"]}

    if model_cfg["type"] == "column":
        names = [model_cfg["column"]]
        scorer = _column_scorer(model_cfg["column"])
    elif model_cfg["type"] == "lgbm":
        X_tr, meta_tr = load_split(processed_dir, [SPLIT_CODES["train"]], names)
        y_tr = meta_tr[label].to_numpy()
        log(f"train matrix {X_tr.shape}, pos_rate={y_tr.mean():.4f}")
        X_va, meta_va = load_split(processed_dir, [SPLIT_CODES["valid"]], names)
        y_va = meta_va[label].to_numpy()
        log(f"valid matrix {X_va.shape}, pos_rate={y_va.mean():.4f}")
        del meta_tr, meta_va
        booster, info = lgbm.fit(X_tr, y_tr, X_va, y_va, names, [c for c in categorical if c in names],
                                 params=model_cfg.get("params"), num_rounds=model_cfg.get("num_rounds", 2000),
                                 early_stopping=model_cfg.get("early_stopping", 50), log_fn=log)
        del X_tr, X_va
        booster.save_model(str(run_dir / "model.txt"))
        imp = lgbm.importance(booster)
        (run_dir / "importance.csv").write_text("feature,gain\n" + "\n".join(f"{n},{g:.1f}" for n, g in imp))
        model_info.update(info)
        model_info["top_features"] = imp[:30]
        scorer = lambda X, _names: lgbm.predict(booster, X)  # noqa: E731
    else:
        raise ValueError(f"unknown model type {model_cfg['type']!r}")

    bootstrap = int(config.get("eval", {}).get("bootstrap", 1000))
    results: dict = {}
    for set_name, (splits, tab) in EVAL_SETS.items():
        X, meta = load_split(processed_dir, splits, names)
        if tab is not None:
            keep = (meta["tab"] == tab).to_numpy()
            X, meta = X[keep], meta.filter(pl.Series(keep))
        p = scorer(X, names)
        results[set_name] = {
            lab: evaluate(meta[lab].to_numpy(), p, meta["user_id"].to_numpy(), bootstrap=bootstrap if set_name == "random" else 0)
            for lab in LABELS_EVAL
        }
        log(f"{set_name}: n={meta.height} " + " ".join(f"gauc[{lab}]={results[set_name][lab]['gauc']:.4f}" for lab in ("is_click", "long_view")))
        del X, meta, p

    metrics = _nan_to_none({"run_id": run_id, "label": label, "feature_set": config.get("feature_set", "F1"),
                            "model": model_info, "results": results, "seconds": time.time() - log.t0})
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (run_dir / "log_row.md").write_text(log_row(metrics, config) + "\n")
    log("done")
    return run_dir


def _f(x) -> str:
    return "nan" if x is None else f"{x:.4f}"


def log_row(metrics: dict, config: dict) -> str:
    r = metrics["results"]
    rnd = r["random"]["is_click"]
    ci = f" [{_f(rnd['gauc_lo'])}, {_f(rnd['gauc_hi'])}]" if rnd.get("gauc_lo") is not None else ""
    click = f"{_f(r['test']['is_click']['gauc'])} / {_f(r['test_tab1']['is_click']['gauc'])} / {_f(rnd['gauc'])}{ci}"
    lv = f"{_f(r['test']['long_view']['gauc'])} / {_f(r['test_tab1']['long_view']['gauc'])} / {_f(r['random']['long_view']['gauc'])}"
    desc = config["model"].get("column") if config["model"]["type"] == "column" else f"lgbm(label={config['label']})"
    secs = metrics["model"].get("train_seconds", 0.0)
    return (f"| | {datetime.now():%Y-%m-%d} | {metrics['run_id']} | Day 1 | {config['name']}: {desc} | {metrics['feature_set']} "
            f"| {click} | {lv} | {_f(r['test']['is_click']['logloss'])} | {secs:.0f}s | |")
```

- [x] **Step 4: Run tests**

Run: `$PY -m pytest tests/test_train.py -q`
Expected: `2 passed` (takes ~10 s).

- [x] **Step 5: Run the full suite**

Run: `$PY -m pytest -q`
Expected: all tests pass (18 total).

---

### Task 7: Thin scripts and configs

**Files:**
- Create: `scripts/build_data.py`, `scripts/build_features.py`, `scripts/run_experiment.py`, `configs/b0_tab_prior.json`, `configs/b0_video_ctr.json`, `configs/b0_author_ctr.json`, `configs/b0_ua_ctr.json`, `configs/b1_lgbm_f1_click.json`, `configs/b1_lgbm_f1_long_view.json`

- [x] **Step 1: Scripts**

`scripts/build_data.py`:
```python
"""csv -> data/processed/{log,user,video}.parquet. Usage: python scripts/build_data.py"""
import json

from kurec.data import build_all

if __name__ == "__main__":
    print(json.dumps(build_all(), indent=1))
```

`scripts/build_features.py`:
```python
"""Rolling point-in-time features -> data/processed/feat_*.parquet. Usage: python scripts/build_features.py"""
import json
import time

from kurec.features import build_rolling_features

if __name__ == "__main__":
    t0 = time.time()
    print(json.dumps(build_rolling_features(), indent=1))
    print(f"done in {time.time() - t0:.0f}s")
```

`scripts/run_experiment.py`:
```python
"""Usage: python scripts/run_experiment.py configs/<name>.json [more configs...]"""
import json
import sys
from pathlib import Path

from kurec.train import run_experiment

if __name__ == "__main__":
    for cfg_path in sys.argv[1:]:
        run_dir = run_experiment(json.loads(Path(cfg_path).read_text()))
        print((run_dir / "log_row.md").read_text())
```

- [x] **Step 2: Configs**

`configs/b0_tab_prior.json`:
```json
{"name": "b0_tab_prior", "label": "is_click", "feature_set": "F1",
 "model": {"type": "column", "column": "tab_prior_click"}, "eval": {"bootstrap": 1000}}
```
`configs/b0_video_ctr.json`: same with `"name": "b0_video_ctr"`, `"column": "video_ctr_all"`.
`configs/b0_author_ctr.json`: `"name": "b0_author_ctr"`, `"column": "author_ctr_all"`.
`configs/b0_ua_ctr.json`: `"name": "b0_ua_ctr"`, `"column": "ua_ctr_all"`.

`configs/b1_lgbm_f1_click.json`:
```json
{"name": "b1_lgbm_f1_click", "label": "is_click", "feature_set": "F1",
 "model": {"type": "lgbm", "params": {"num_leaves": 127, "learning_rate": 0.05, "min_data_in_leaf": 200, "num_threads": 16},
           "num_rounds": 2000, "early_stopping": 50},
 "eval": {"bootstrap": 1000}}
```
`configs/b1_lgbm_f1_long_view.json`: same with `"name": "b1_lgbm_f1_long_view"`, `"label": "long_view"`.

- [x] **Step 3: Smoke-test the CLI on the synthetic data path**

Run: `$PY -c "import scripts.run_experiment"` is not needed; instead run `$PY -m pytest -q` again to confirm nothing broke (`18 passed`).

---

### Task 8: Build real data and run baselines

- [x] **Step 1: Build parquet (≈2 min, peak ≈2 GB)**

Run: `$PY -X utf8 scripts/build_data.py`
Expected: `log.rows == 11_618_821` (11,713,045 − 94,224 duplicates), `rows_by_split` ≈ train 5.0M / valid 2.5M / test 4.1M / random 43,028 minus any random duplicates; `user.users == 1000`; `video.videos == 4,371,868`. Check `ls -la data/processed` (log.parquet ≈ 300–500 MB).

- [x] **Step 2: Build rolling features (expect 3–10 min)**

Run: `$PY -X utf8 scripts/build_features.py`
Expected: seven `feat_*.parquet` files, `priors.json` with `click ≈ 0.379`, `lv ≈ 0.264`. If `video`/`uv` groups are slow (>10 min), note the time in the log and continue; optimisation is a follow-up.

- [x] **Step 3: Run B0 (four column scorers; each ≈1 min)**

Run: `$PY -X utf8 scripts/run_experiment.py configs/b0_tab_prior.json configs/b0_video_ctr.json configs/b0_author_ctr.json configs/b0_ua_ctr.json`
Expected: four `runs/` dirs; `b0_tab_prior` GAUC on `test_tab1` ≈ 0.5 (constant within tab); `b0_video_ctr` test GAUC clearly > 0.5 and random GAUC lower.

- [x] **Step 4: Run B1 (two LightGBM runs; expect 5–15 min each)**

Run: `$PY -X utf8 scripts/run_experiment.py configs/b1_lgbm_f1_click.json configs/b1_lgbm_f1_long_view.json`
Expected: valid AUC in the 0.70–0.78 band; if click AUC > 0.80 or GAUC > 0.70, stop and audit for leakage (BASELINE §4).

- [x] **Step 5: Record**

Append the six `log_row.md` lines to the table in `docs/EXPERIMENT_LOG.md` (update the header to `GAUC click test / tab1 / rand`), update "当前最佳" and "下一步", and write the three Day-1 answers (BASELINE §3.4) under the run table.

---

## Self-review

- Spec coverage: data (dedupe, dtypes, parquet) ✓ Task 2; split ✓ Task 1; metrics incl. bootstrap and weighting ✓ Task 3; strictly-before rolling features for video/author/user/user×author/user×tag/user×video/user×tab plus gap and tab prior ✓ Task 4; static user/video/context features ✓ Task 4 `load_split`; B0 scorers ✓ configs (column model); B1 LightGBM with early stopping, importance, model saved ✓ Tasks 5–6; three eval sets × four labels, run archive, log row ✓ Task 6; acceptance numbers ✓ Task 8.
- Placeholders: none; every code step is complete.
- Type consistency: `strictly_before_stats(df, key, prefix, windows)` used identically in tests and `build_rolling_features`; `load_split(processed_dir, split_codes, feature_names) -> (X, meta)` used by `train.py` and tests; `lgbm.fit(...) -> (booster, info)`; `evaluate(...)` keys match `log_row`.
