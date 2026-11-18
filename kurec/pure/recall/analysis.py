"""Comparisons between retrieval channels: paired bootstrap, bucketed recall, overlap, unique hits, merging."""
from __future__ import annotations

import numpy as np
import torch


def pair_keys(topk: np.ndarray, n_items: int, k: int | None = None) -> np.ndarray:
    """Flat `u * n_items + i` keys of the first k columns."""
    top = topk[:, :k].astype(np.int64)
    return (np.arange(top.shape[0], dtype=np.int64)[:, None] * n_items + top).ravel()


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0, weights: np.ndarray | None = None):
    """Mean of (a - b) over users, with a 95% interval from resampling users. NaN rows (no positives) are dropped.
    With `weights` the statistic is the difference of weighted means (used for sample-weighted GAUC)."""
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    w = np.ones(a.size) if weights is None else weights[keep].astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    d = ((a - b) * w)[idx].sum(1) / w[idx].sum(1)
    point = float(((a - b) * w).sum() / w.sum())
    return point, float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def hit_mask(topk: np.ndarray, gt_keys: np.ndarray, n_items: int, k: int, device: str | None = None) -> np.ndarray:
    """For each ground-truth pair, whether it is inside the first k columns. `device` uses a dense GPU lookup
    (n_users * n_items bools) instead of np.isin, which is slow for millions of keys."""
    if device is None:
        return np.isin(gt_keys, pair_keys(topk, n_items, k))
    return _member(topk, n_items, k, device)[torch.as_tensor(gt_keys, device=device)].cpu().numpy()


def _member(topk, n_items, k, device):
    m = torch.zeros(topk.shape[0] * n_items, dtype=torch.bool, device=device)
    m[torch.as_tensor(pair_keys(topk, n_items, k), device=device)] = True
    return m


def bucketed_recall(hit: np.ndarray, gt_keys: np.ndarray, n_items: int, bucket_of_item: np.ndarray | None = None,
                    bucket_of_user: np.ndarray | None = None) -> dict[int, tuple[float, int]]:
    """Micro recall per bucket: hits / positives among the ground-truth pairs whose item (or user) is in the bucket."""
    b = bucket_of_item[gt_keys % n_items] if bucket_of_item is not None else bucket_of_user[gt_keys // n_items]
    return {int(x): (float(hit[b == x].mean()), int((b == x).sum())) for x in np.unique(b)}


def overlap(a: np.ndarray, b: np.ndarray, n_items: int, k: int, device: str | None = None) -> float:
    """Mean fraction of a user's top-k shared by both lists."""
    if device is None:
        return float(np.isin(pair_keys(a, n_items, k), pair_keys(b, n_items, k)).mean())
    return float((_member(a, n_items, k, device) & _member(b, n_items, k, device)).sum().item() / (a.shape[0] * k))


def unique_hits(hit: dict[str, np.ndarray]) -> dict[str, dict]:
    """Per channel: hits, and hits no other channel has. `hit` maps channel -> hit_mask over the same ground truth."""
    union = np.any(list(hit.values()), axis=0)
    out = {}
    for n, h in hit.items():
        others = np.any([v for m, v in hit.items() if m != n], axis=0) if len(hit) > 1 else np.zeros_like(h)
        out[n] = {"hits": int(h.sum()), "unique": int((h & ~others).sum()), "share_of_union": float(h.sum() / max(union.sum(), 1))}
    out["_union"] = {"hits": int(union.sum()), "positives": int(union.size)}
    return out


def merge(tops: list[np.ndarray], n_items: int, k: int, quotas: list[int] | None = None, weights: list[float] | None = None,
          rrf_k: float = 60.0, chunk: int = 4096, device: str = "cpu", fill: np.ndarray | None = None) -> np.ndarray:
    """Merge ranked lists per user. Reciprocal-rank fusion: score = sum_c w_c / (rrf_k + rank_c).
    With `quotas`, the first q_c items of channel c are guaranteed a slot (ordered by their best rank).
    `fill` (one score per item, e.g. popularity) only breaks ties among items no channel returned."""
    n_users = tops[0].shape[0]
    weights = weights or [1.0] * len(tops)
    out = np.empty((n_users, k), dtype=np.int16)
    tie = None if fill is None else torch.as_tensor(fill / (np.abs(fill).max() + 1e-12) * 1e-9, device=device, dtype=torch.float64)
    for lo in range(0, n_users, chunk):
        hi = min(lo + chunk, n_users)
        s = torch.zeros(hi - lo, n_items, dtype=torch.float64, device=device)
        for c, t in enumerate(tops):
            idx = torch.as_tensor(t[lo:hi].astype(np.int64), device=device)
            ranks = torch.arange(idx.shape[1], dtype=torch.float64, device=device)
            s.scatter_add_(1, idx, (weights[c] / (rrf_k + ranks))[None, :].expand(idx.shape[0], -1))
            if quotas is not None and quotas[c] > 0:
                q = min(quotas[c], idx.shape[1])
                s.scatter_reduce_(1, idx[:, :q], (1e4 - ranks[:q])[None, :].expand(idx.shape[0], -1), reduce="amax")
        if tie is not None:
            s = s + tie[None, :]
        out[lo:hi] = s.topk(k, dim=1).indices.cpu().numpy().astype(np.int16)
    return out
