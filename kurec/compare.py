"""Paired comparison of two runs on one eval set (default random): same users resampled for both, CI of the GAUC difference.

Two runs' separate bootstrap intervals overlap even when one model is consistently better per user; the paired
difference is the right test (docs/DEEP_CTR.zh-CN.md). Random and test-tab-1 predictions are cached as runs/<id>/pred_<set>.parquet
(rebuilt from the saved model for runs that predate the cache).
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from kurec.config import PROCESSED_DIR
from kurec.metrics import gauc_diff_bootstrap
from kurec.train import EVAL_SETS, load_predictor, prediction_frame, write_predictions


def predictions(run_dir: Path, set_name: str = "random", processed_dir: Path = PROCESSED_DIR) -> pl.DataFrame:
    """Scores of one run on one eval set: the run's pred_<set>.parquet cache if present (random, test_tab1), else
    re-predicted from the saved model; the random set is cached on first use."""
    path = Path(run_dir) / f"pred_{set_name}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    p, meta = load_predictor(run_dir, processed_dir)(*EVAL_SETS[set_name])
    df = prediction_frame(meta, p, json.loads((Path(run_dir) / "config.json").read_text()))
    if set_name == "random":
        write_predictions(df, path)
    return df


def random_predictions(run_dir: Path, processed_dir: Path = PROCESSED_DIR) -> pl.DataFrame:
    return predictions(run_dir, "random", processed_dir)


def compare_runs(run_a: Path, run_b: Path, processed_dir: Path = PROCESSED_DIR, n_boot: int = 1000, seed: int = 0,
                 labels=("is_click", "long_view"), set_name: str = "random") -> dict:
    """{label: {diff, lo, hi}} for GAUC(a) - GAUC(b) on one of train.EVAL_SETS.

    A multi-task run is scored on each label with its own head (column p_<label>); otherwise its primary score p.
    """
    a = predictions(run_a, set_name, processed_dir)
    b = predictions(run_b, set_name, processed_dir)
    df = a.join(b.select("row_id", *[pl.col(c).alias(f"{c}__b") for c in b.columns if c == "p" or c.startswith("p_")]),
                on="row_id", how="inner")
    assert df.height == a.height, f"runs were scored on different {set_name} rows"
    out = {}
    for lab in labels:
        col_a = f"p_{lab}" if f"p_{lab}" in a.columns else "p"
        col_b = (f"p_{lab}" if f"p_{lab}" in b.columns else "p") + "__b"
        d, lo, hi = gauc_diff_bootstrap(df[lab].to_numpy(), df[col_a].to_numpy(), df[col_b].to_numpy(), df["user_id"].to_numpy(),
                                        n_boot=n_boot, seed=seed)
        out[lab] = {"diff": d, "lo": lo, "hi": hi}
    return out
