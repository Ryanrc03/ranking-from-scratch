"""Leave-one-out evaluation of the public next-item benchmark, as in the HSTU code base (generative_recommenders/data/
eval.py): the target is the last row of the window, every item is a candidate, the items of the history window are
removed from the candidates (so a target that is in its own history fails), and ranks beyond the first 2500 count as 2501.
"""
from __future__ import annotations

import numpy as np
import torch

from kurec.metrics import rank_metrics

RANK_CAP = 2500
KS = (10, 50)


def ranks_from_scores(scores: torch.Tensor, target: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    """Rank of `target` [B] among items 1..N by scores [B, N + 1], history [B, W] (0 = padding) removed.

    Ties count against the target; a target that is in its history gets N + 1."""
    scores = scores.float().clone()
    scores[:, 0] = float("-inf")
    rows = torch.arange(scores.shape[0], device=scores.device)
    own = scores[rows, target]
    in_hist = (history == target[:, None]).any(1)
    scores.scatter_(1, history, float("-inf"))
    rank = (scores >= own[:, None]).sum(1) + 1 - (~in_hist).long()  # the target itself is one of the >= when kept
    return torch.where(in_hist, torch.full_like(rank, scores.shape[1]), rank)


@torch.no_grad()
def evaluate(model, data, drop: int, batch: int = 1024) -> np.ndarray:
    """Rank of each user's target: the last row once `drop` rows are removed (0 = test, 1 = validation)."""
    model.eval()
    out = []
    for users in torch.arange(data.n_users).split(batch):
        w = data.window(users, drop, model.cfg["max_len"])
        rows = torch.arange(users.numel(), device=w["item"].device)
        target = w["item"][rows, w["n"] - 1]
        history = w["item"].clone()
        history[rows, w["n"] - 1] = 0
        out.append(ranks_from_scores(model.score(w), target, history).cpu())
    return torch.cat(out).numpy()


def summarize(ranks: np.ndarray) -> dict[str, float]:
    return {k: float(v.mean()) for k, v in rank_metrics(ranks, KS, RANK_CAP).items()}
