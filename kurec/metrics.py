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


def gauc_diff_bootstrap(y, s_a, s_b, g, n_boot: int = 1000, seed: int = 0, weighting: str = "sample", cluster=None):
    """Paired GAUC(a) - GAUC(b): both models are scored on the same resampled users, so user-level variance cancels.

    Use this, not two overlapping gauc_bootstrap intervals, to decide whether two runs differ on the random set.
    cluster: optional id per row (e.g. user) constant within each group g (e.g. request); then whole clusters are
    resampled, since the groups of one cluster are not independent. Returns (point, lo95, hi95).
    """
    ids, auc_a, ns, npos = per_group_auc(y, s_a, g)
    _, auc_b, _, _ = per_group_auc(y, s_b, g)  # same groups: the skip rule depends on y only
    if auc_a.size == 0:
        return float("nan"), float("nan"), float("nan")
    w = _weights(ns, npos, weighting)
    diff = auc_a - auc_b
    point = float(np.average(diff, weights=w))
    if cluster is None:
        wd, ww = w * diff, w
    else:  # per-cluster sums of w * diff and w; resample clusters, GAUC diff = ratio of the sums
        g_arr, c_arr = np.asarray(g), np.asarray(cluster)
        first = np.unique(g_arr, return_index=True)
        c_of = c_arr[first[1][np.searchsorted(first[0], ids)]]
        _, cidx = np.unique(c_of, return_inverse=True)
        wd, ww = np.bincount(cidx, weights=w * diff), np.bincount(cidx, weights=w)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, wd.size, wd.size)
        vals[i] = wd[idx].sum() / ww[idx].sum()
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


def evaluate(y, s, g, weighting: str = "sample", bootstrap: int = 0, seed: int = 0, request=None) -> dict:
    """request: optional request ids (one per (user, time_ms)); adds gauc_request = GAUC grouped by request, which holds
    the user's state fixed and only rewards ranking the candidates shown together (docs/DIN_SEQ.zh-CN.md §7)."""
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
    if request is not None:
        _, raucs, rns, rnpos = per_group_auc(y, s, np.asarray(request))
        out["gauc_request"] = float(np.average(raucs, weights=_weights(rns, rnpos, weighting))) if raucs.size else float("nan")
        out["n_requests"] = int(raucs.size)
    return out
