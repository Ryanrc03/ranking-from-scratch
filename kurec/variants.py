"""Seed variants (docs/ROADMAP_1K.zh-CN.md §1.2): a variant is one config run with several seeds, runs/<stamp>_<name>_s<k>.

summary(): per metric, mean and std over the seeds' metrics.json. compare(): paired user bootstrap of GAUC(variant) -
GAUC(baseline) on the seed-averaged scores; on test tab 1 also grouped by request, resampling whole users.

The user bootstrap does not cover training-seed noise: two disjoint seed subsets of the same config differ
"significantly" on it (docs/MODULES.zh-CN.md §3.1). So every diff also carries seed_se = sigma * sqrt(1/n + 1/n) (both sides average n seeds),
sigma = the baseline's seed std of that metric, and [lo_all, hi_all] = diff +- sqrt(bootstrap half width^2 +
(1.96 seed_se)^2); `significant` uses this combined interval.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from kurec.config import PROCESSED_DIR, RUNS_DIR
from kurec.features import LABELS_EVAL
from kurec.metrics import gauc_diff_bootstrap

METRICS = {  # summary key: (eval set, label, metrics.json field)
    "click_tab1": ("test_tab1", "is_click", "gauc"),
    "click_tab1_req": ("test_tab1", "is_click", "gauc_request"),
    "click_random": ("random", "is_click", "gauc"),
    "lv_tab1": ("test_tab1", "long_view", "gauc"),
    "lv_random": ("random", "long_view", "gauc"),
    "like_tab1": ("test_tab1", "is_like", "gauc"),
    "follow_tab1": ("test_tab1", "is_follow", "gauc"),
    "click_logloss": ("test", "is_click", "logloss"),
}


def seeded(config: dict, seed: int) -> dict:
    c = copy.deepcopy(config)
    c["name"] = f"{config['name']}_s{seed}"
    c["model"]["seed"] = seed
    return c


def seed_runs(name: str, runs_dir: Path = RUNS_DIR) -> list[Path]:
    """The latest run of each seed of variant `name`, ordered by seed."""
    pat = re.compile(r"^\d{8}_\d{6}_" + re.escape(name) + r"_s(\d+)$")
    latest: dict[int, Path] = {}
    for d in sorted(Path(runs_dir).iterdir()):
        m = pat.match(d.name)
        if m and (d / "metrics.json").exists():
            latest[int(m.group(1))] = d  # sorted by timestamp: later runs overwrite
    return [latest[k] for k in sorted(latest)]


def summary(runs: list[Path]) -> dict[str, tuple[float, float, int]]:
    out = {}
    res = [json.loads((r / "metrics.json").read_text())["results"] for r in runs]
    for key, (set_name, lab, field) in METRICS.items():
        v = np.array([x[set_name][lab].get(field) for x in res], dtype=np.float64)
        v = v[~np.isnan(v)]
        out[key] = (float(v.mean()) if v.size else float("nan"), float(v.std(ddof=1)) if v.size > 1 else float("nan"), int(v.size))
    return out


def averaged(runs: list[Path], set_name: str, labels=LABELS_EVAL, processed_dir: Path = PROCESSED_DIR) -> pl.DataFrame:
    """row_id, user_id, labels and s_<label> = the seeds' mean score for that label (own head if trained, else p)."""
    from kurec.compare import predictions

    frames = [predictions(r, set_name, processed_dir) for r in runs]
    base = frames[0].select("row_id", "user_id", *LABELS_EVAL)
    for lab in labels:
        cols = [f[f"p_{lab}"] if f"p_{lab}" in f.columns else f["p"] for f in frames]
        assert all(f["row_id"].equals(frames[0]["row_id"]) for f in frames), "seed runs scored different rows"
        base = base.with_columns(pl.Series(f"s_{lab}", np.mean([c.to_numpy().astype(np.float64) for c in cols], axis=0)))
    return base


def compare(base_runs: list[Path], runs: list[Path], set_name: str, labels=("is_click", "long_view"),
            processed_dir: Path = PROCESSED_DIR, n_boot: int = 1000, seed: int = 0) -> dict:
    """{label: {"user": {diff, lo, hi}, "request": {...} (test sets only)}} for variant - baseline."""
    from kurec.train import request_ids

    # averaging k seeds' scores is a k-model ensemble and lifts GAUC by itself, so both sides average the same number
    # of seeds (the baseline's first len(runs)); all baseline seeds still estimate the seed noise
    paired_base = base_runs[:len(runs)]
    a = averaged(runs, set_name, labels, processed_dir)
    b = averaged(paired_base, set_name, labels, processed_dir).select("row_id", *[pl.col(f"s_{lab}").alias(f"b_{lab}") for lab in labels])
    df = a.join(b, on="row_id", how="inner", maintain_order="left")
    assert df.height == a.height, "variants were scored on different rows"
    user = df["user_id"].to_numpy()
    req = None if set_name == "random" else request_ids(df, processed_dir)
    base_res = [json.loads((r / "metrics.json").read_text())["results"][set_name] for r in base_runs]

    def cell(lab, field, d, lo, hi):
        v = np.array([x[lab].get(field) for x in base_res], dtype=np.float64)
        v = v[~np.isnan(v)]
        se = float(v.std(ddof=1) * np.sqrt(1 / len(runs) + 1 / len(paired_base))) if v.size > 1 else 0.0
        hw = np.sqrt(((hi - lo) / 2) ** 2 + (1.96 * se) ** 2)
        return {"diff": d, "lo": lo, "hi": hi, "seed_se": se, "lo_all": d - hw, "hi_all": d + hw,
                "significant": bool(d - hw > 0 or d + hw < 0)}

    out = {}
    for lab in labels:
        y, sa, sb = df[lab].to_numpy(), df[f"s_{lab}"].to_numpy(), df[f"b_{lab}"].to_numpy()
        out[lab] = {"user": cell(lab, "gauc", *gauc_diff_bootstrap(y, sa, sb, user, n_boot=n_boot, seed=seed))}
        if req is not None:
            out[lab]["request"] = cell(lab, "gauc_request", *gauc_diff_bootstrap(y, sa, sb, req, n_boot=n_boot, seed=seed, cluster=user))
    return out
