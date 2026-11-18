"""Popularity, ItemCF and UserCF on dense GPU matrices (27k users x 7.6k items fits easily)."""
from __future__ import annotations

import numpy as np
import torch

from kurec.pure.snapshot import EventIndex

DAY_MS = 86400 * 1000


def click_matrix(u, i, n_users: int, n_items: int, device: str = "cuda") -> torch.Tensor:
    """Binary [n_users, n_items]; repeated clicks collapse to 1."""
    x = torch.zeros(n_users, n_items, device=device)
    x[torch.as_tensor(np.asarray(u), device=device).long(), torch.as_tensor(np.asarray(i), device=device).long()] = 1.0
    return x


def trigger_matrix(index: EventIndex, t: int, n_users: int, n_items: int, n_recent: int | None = None,
                   half_life_days: float | None = None, device: str = "cuda") -> torch.Tensor:
    """[n_users, n_items] weights of each user's clicks strictly before t: the most recent `n_recent`, decayed by age."""
    lo, hi = index.pointers(np.arange(n_users), np.full(n_users, t))
    n = int((hi - lo).max()) if n_recent is None else n_recent
    idx, mask = EventIndex.last(lo, hi, max(n, 1))
    w = np.ones(idx.shape, dtype=np.float32)
    if half_life_days is not None:
        w = np.power(0.5, (t - index.time[idx]) / (half_life_days * DAY_MS)).astype(np.float32)
    w = np.where(mask, w, 0.0).astype(np.float32)
    rows = np.repeat(np.arange(n_users), idx.shape[1])
    key = torch.as_tensor(rows * n_items + index.item[idx].ravel(), device=device)
    out = torch.zeros(n_users * n_items, device=device)
    out.scatter_reduce_(0, key, torch.as_tensor(w.ravel(), device=device), reduce="amax")
    return out.view(n_users, n_items)


def popularity(u, i, t, n_items: int, t_ref: int, half_life_days: float | None = None) -> np.ndarray:
    """Click counts per item, optionally decayed by age relative to t_ref."""
    w = np.ones(len(i)) if half_life_days is None else np.power(0.5, (t_ref - np.asarray(t)) / (half_life_days * DAY_MS))
    return np.bincount(np.asarray(i), weights=w, minlength=n_items)


def itemcf_sim(x: torch.Tensor, iuf: bool = True, alpha: float = 0.5, shrink: float = 0.0,
               topk: int | None = None) -> torch.Tensor:
    """sim[i, j]: trigger i -> candidate j.  c_ij / (n_i^(1-alpha) * n_j^alpha), c_ij optionally IUF-weighted.

    alpha = 0.5 is cosine; alpha > 0.5 penalises popular candidates. shrink multiplies by c/(c + shrink) on raw co-counts.
    """
    n = x.sum(0)
    xw = x / torch.log1p(x.sum(1, keepdim=True).clamp(min=1.0)) if iuf else x
    c = xw.T @ x
    sim = c / (n.clamp(min=1.0).pow(1 - alpha)[:, None] * n.clamp(min=1.0).pow(alpha)[None, :])
    if shrink > 0:
        raw = x.T @ x if iuf else c
        sim = sim * raw / (raw + shrink)
    sim.fill_diagonal_(0.0)
    if topk is not None and topk < sim.shape[1]:
        kth = sim.topk(topk, dim=1).values[:, -1:]
        sim = torch.where(sim >= kth, sim, torch.zeros_like(sim))
    return sim


def swing_sim(x: torch.Tensor, alpha: float = 1.0, max_users: int = 2000) -> torch.Tensor:
    """Swing: sim[i, j] = sum over ordered user pairs (u, v) that both clicked i and j of
    w_u * w_v / (alpha + |I_u & I_v|), with w_u = 1 / sqrt(|I_u|). Very popular items sample `max_users` clickers."""
    n_items = x.shape[1]
    w = 1.0 / x.sum(1).clamp(min=1.0).sqrt()
    sim = torch.zeros(n_items, n_items, device=x.device)
    for i in range(n_items):
        users = x[:, i].nonzero().squeeze(1)
        if users.numel() < 2:
            continue
        if users.numel() > max_users:
            users = users[torch.randperm(users.numel(), device=x.device)[:max_users]]
        xu = x[users]
        pair = (xu @ xu.T + alpha).reciprocal() * (w[users][:, None] * w[users][None, :])
        pair.fill_diagonal_(0.0)
        sim[i] = ((pair @ xu) * xu).sum(0)
    sim.fill_diagonal_(0.0)
    return sim


def itemcf_scorer(trig: torch.Tensor, sim: torch.Tensor, fallback: torch.Tensor):
    return lambda u: trig[u] @ sim + fallback


def usercf_scorer(x: torch.Tensor, query: torch.Tensor, k: int = 100, iif: bool = True, power: float = 1.0,
                  x_score: torch.Tensor | None = None, fallback: torch.Tensor | None = None):
    """Neighbours by cosine over (optionally IIF-weighted) click vectors; score = sum of sim^power over the k nearest
    users that clicked the item. `query` is the user vector at the snapshot, `x` holds the train clicks of neighbours."""
    wi = (1.0 / torch.log1p(x.sum(0).clamp(min=1.0))).sqrt() if iif else torch.ones(x.shape[1], device=x.device)
    xn = torch.nn.functional.normalize(x * wi, dim=1)
    xs = x if x_score is None else x_score

    def score(u):
        s = torch.nn.functional.normalize(query[u] * wi, dim=1) @ xn.T
        s[torch.arange(u.numel(), device=u.device), u] = 0.0
        v, idx = s.topk(k, dim=1)
        nb = torch.zeros_like(s).scatter_(1, idx, v.clamp(min=0).pow(power))
        out = nb @ xs
        return out if fallback is None else out + fallback
    return score
