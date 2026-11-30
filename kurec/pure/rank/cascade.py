"""Retrieval scores as ranking features without leakage.

A two-tower fitted on the whole train window has seen the clicks of the train rows it would score, so its score is an
in-sample feature there and an out-of-sample one at evaluation. Instead one tower is fitted per cut inside the train
window, on the events before the cut only, and scores every (user, item) at the cut; a train row takes the scores of
the latest cut before its time. Evaluation rows take the scores of the tower fitted on the whole train window, at the
snapshot of their window.
"""
from __future__ import annotations

import copy

import numpy as np
import polars as pl
import torch

N_RANK = 32  # rank codes 0..31; code N_RANK = no snapshot before the sample


def fold_data(data, cut: int):
    """A copy of PureData whose train split ends at `cut`: later train rows keep their events (they are never before
    a sample they could leak into) but leave the training set (split 3)."""
    out = copy.copy(data)
    out.ev = data.ev.with_columns(pl.when((pl.col("split") == 0) & (pl.col("time_ms") >= cut)).then(3).otherwise(pl.col("split"))
                                  .cast(data.ev.schema["split"]).alias("split"))
    out.train_pos = data.train_pos.filter(pl.col("time_ms") < cut)
    out.item_clicks = np.bincount(out.train_pos["i"].to_numpy(), minlength=data.n_items).astype(np.float64)
    return out


def rank_codes(scores: torch.Tensor) -> torch.Tensor:
    """[U, I] scores -> uint8 codes of each item's rank within its user's row: floor(2.4 * log2(rank + 1)), 0 = best."""
    rank = torch.empty_like(scores, dtype=torch.long)
    order = scores.argsort(dim=1, descending=True)
    rank.scatter_(1, order, torch.arange(scores.shape[1], device=scores.device).expand_as(order))
    return (2.4 * torch.log2(rank.float() + 1.0)).long().clamp(max=N_RANK - 1).to(torch.uint8)


def candidate_lists(codes, max_code: int) -> torch.Tensor:
    """[U, I] rank codes -> [U, M] int16 item ids whose code is at most max_code: each user's first M items of that
    snapshot (ranks are a permutation, so M is the same for every user; code 18 keeps the first 241)."""
    keep = torch.as_tensor(np.asarray(codes)) <= max_code
    m = int(keep[0].sum())
    if not bool((keep.sum(1) == m).all()):
        raise ValueError("rank codes are not a permutation code per user")
    return keep.nonzero()[:, 1].view(keep.shape[0], m).to(torch.int16)


@torch.no_grad()
def score_matrix(score_fn, n_users: int, chunk: int = 2048, device: str = "cuda") -> torch.Tensor:
    """Rank codes [n_users, n_items] of score_fn(u) -> [c, n_items]."""
    return torch.cat([rank_codes(score_fn(torch.arange(lo, min(lo + chunk, n_users), device=device)).float())
                      for lo in range(0, n_users, chunk)])
