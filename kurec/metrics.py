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


def topk_hits(topk, gt_keys, n_items: int) -> np.ndarray:
    """hits[u, r] = True when (u, topk[u, r]) is a ground-truth pair. gt_keys: sorted unique `u * n_items + i`."""
    topk = np.asarray(topk, dtype=np.int64)
    keys = np.arange(topk.shape[0], dtype=np.int64)[:, None] * n_items + topk
    gt_keys = np.asarray(gt_keys, dtype=np.int64)
    if gt_keys.size == 0:
        return np.zeros(topk.shape, dtype=bool)
    pos = np.minimum(np.searchsorted(gt_keys, keys), gt_keys.size - 1)
    return gt_keys[pos] == keys


def ranking_metrics(hits, n_pos, ks=(10, 50, 100, 500)) -> dict[str, np.ndarray]:
    """Per-user recall@k / hr@k / ndcg@k (binary relevance) from a ranked hit matrix. Users with n_pos == 0 get NaN."""
    hits = np.asarray(hits, dtype=bool)
    n_pos = np.asarray(n_pos, dtype=np.float64)
    valid = n_pos > 0
    disc = 1.0 / np.log2(np.arange(hits.shape[1]) + 2.0)
    cum_hits = np.cumsum(hits, axis=1)
    cum_dcg = np.cumsum(hits * disc, axis=1)
    cum_ideal = np.concatenate([[0.0], np.cumsum(disc)])
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in ks:
            k = min(k, hits.shape[1])
            h = cum_hits[:, k - 1].astype(np.float64)
            idcg = cum_ideal[np.minimum(n_pos, k).astype(np.int64)]
            out[f"recall@{k}"] = np.where(valid, h / n_pos, np.nan)
            out[f"hr@{k}"] = np.where(valid, (h > 0).astype(np.float64), np.nan)
            out[f"ndcg@{k}"] = np.where(valid, cum_dcg[:, k - 1] / idcg, np.nan)
    return out


def grouped_auc_sorted(y, s, g):
    """Vectorised per-group AUC (ties get average rank). Returns (auc, n, n_pos) per distinct group in sorted order,
    NaN where a group has a single class. Same numbers as per_group_auc, without the Python loop."""
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    g = np.asarray(g)
    order = np.lexsort((s, g))
    y, s, g = y[order], s[order], g[order]
    n_all = y.size
    new_g = np.r_[True, g[1:] != g[:-1]]
    g_start = np.flatnonzero(new_g)
    gid = np.cumsum(new_g) - 1
    pos_in_g = np.arange(n_all) - g_start[gid] + 1.0
    new_run = new_g | np.r_[True, s[1:] != s[:-1]]
    r_start = np.flatnonzero(new_run)
    rid = np.cumsum(new_run) - 1
    r_len = np.diff(np.r_[r_start, n_all])
    avg_rank = (pos_in_g[r_start] + (r_len - 1) / 2.0)[rid]
    n = np.diff(np.r_[g_start, n_all]).astype(np.float64)
    n_pos = np.add.reduceat(y, g_start)
    rank_sum = np.add.reduceat(avg_rank * y, g_start)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc_g = (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * (n - n_pos))
    auc_g[(n_pos == 0) | (n_pos == n)] = np.nan
    return auc_g, n, n_pos


def rank_metrics(ranks, ks=(10, 50), cap: int | None = None) -> dict[str, np.ndarray]:
    """Per-row hr@k, ndcg@k and mrr of a single relevant item at 1-based `ranks`. Ranks beyond `cap` count as cap + 1
    (the HSTU code base only looks at the first 2500 results)."""
    r = np.asarray(ranks, dtype=np.float64)
    if cap is not None:
        r = np.where(r > cap, cap + 1.0, r)
    out = {}
    for k in ks:
        out[f"hr@{k}"] = (r <= k).astype(np.float64)
        out[f"ndcg@{k}"] = np.where(r <= k, 1.0 / np.log2(r + 1.0), 0.0)
    out["mrr"] = 1.0 / r
    return out
