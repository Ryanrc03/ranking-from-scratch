"""Variant comparisons for the Pure ranker: seed means, and paired user bootstraps of GAUC differences."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from kurec.pure.recall.analysis import paired_bootstrap


def collect(runs_dir: Path, prefix: str = "pure_rank_") -> dict[str, dict[int, Path]]:
    """{variant: {seed: run dir}} for runs named <timestamp>_<prefix><variant>_s<seed> that finished (metrics.json);
    a later run of the same variant and seed replaces an earlier one."""
    out: dict[str, dict[int, Path]] = {}
    for d in sorted(Path(runs_dir).glob(f"*_{prefix}*_s[0-9]*")):
        m = re.fullmatch(rf"\d{{8}}_\d{{6}}_{re.escape(prefix)}(.+)_s(\d+)", d.name)
        if m and (d / "metrics.json").exists():
            out.setdefault(m.group(1), {})[int(m.group(2))] = d
    return out


def seed_stats(run_dirs: list[Path], split: str, keys: list[str]) -> dict[str, tuple[float, float]]:
    """{key: (mean, std over seeds)}; keys under metrics[split], or top-level ones such as n_params."""
    ms = [json.loads((d / "metrics.json").read_text()) for d in run_dirs]
    out = {}
    for k in keys:
        v = [m[split][k] if k in m.get(split, {}) else m.get(k) for m in ms]
        if all(x is not None for x in v):
            out[k] = (float(np.mean(v)), float(np.std(v)))
    return out


def seed_mean_auc(per_user: list[dict], key: str):
    """Mean over seeds of the per-user AUC `key` (users are the same in every seed), and the per-user counts."""
    return np.mean([p[key] for p in per_user], axis=0), per_user[0][f"{key}_n"]


def paired_seed_diff(a: list[dict], b: list[dict], key: str, n_boot: int = 1000, seed: int = 0):
    """GAUC(a) - GAUC(b) with a 95% interval from resampling users. Each side is the mean over the same number of seeds
    (the first min(len) of each: averaging more seeds on one side would compare unequal amounts of smoothing)."""
    k = min(len(a), len(b))
    ua, n = seed_mean_auc(a[:k], key)
    ub, _ = seed_mean_auc(b[:k], key)
    return paired_bootstrap(ua, ub, n_boot=n_boot, seed=seed, weights=n)
