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


def attention_profile(w: np.ndarray, mask: np.ndarray, groups: dict[str, np.ndarray]) -> dict:
    """Where the candidate token of a sequence transformer looks. w [N, 1 + n]: its attention weights over itself
    (column 0) and the n events, most recent first; mask [N, n] valid events; groups: integer codes [N, n] per event.

    Every event's weight is expressed relative to a uniform spread over the row's events (its share of the attention
    on events times the number of events), so 1.0 means "no preference". Returns the mean weight on the candidate
    itself ("self"), the mean relative weight per recency rank ("rank") and per code of every group, with event
    counts under "<group>_n". Rows without events are left out."""
    has = mask.any(1)
    w, mask = w[has], mask[has]
    ev = w[:, 1:] * mask
    rel = ev / np.clip(ev.sum(1, keepdims=True), 1e-12, None) * mask.sum(1, keepdims=True)
    out = {"rows": int(has.sum()), "self": float(w[:, 0].mean()),
           "rank": [float(rel[mask[:, r], r].mean()) if mask[:, r].any() else float("nan") for r in range(mask.shape[1])]}
    for name, codes in groups.items():
        codes = codes[has]
        vals = np.unique(codes[mask])
        out[name] = {int(v): float(rel[mask & (codes == v)].mean()) for v in vals}
        out[f"{name}_n"] = {int(v): int((mask & (codes == v)).sum()) for v in vals}
    return out


def gate_summary(g: np.ndarray) -> dict:
    """How far LHUC gates g [rows, units] move from 1. across_rows: the mean over units of the standard deviation
    across rows, i.e. how much a gate depends on its context; across_units: the standard deviation of the per-unit
    means, a fixed rescaling of units that the next layer's weights could absorb. q01 / q50 / q99 over all entries."""
    q = np.quantile(g, [0.01, 0.5, 0.99], method="nearest")
    return {"mean": float(g.mean()), "across_rows": float(g.std(0).mean()), "across_units": float(g.mean(0).std()),
            "q01": float(q[0]), "q50": float(q[1]), "q99": float(q[2])}
