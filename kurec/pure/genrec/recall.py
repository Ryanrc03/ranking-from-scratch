"""The generative model as a retrieval channel of the KuaiRand-Pure funnel (snapshot protocol of kurec/pure/evaluate.py).

Training sequences are each user's clicks of the training window in time order; at a snapshot every user gets one
more row, the request at the snapshot time, and the model scores all items for it.
"""
from __future__ import annotations

import numpy as np
import torch


def click_sequences(u, i, t, n_users: int, n_items: int) -> dict:
    """Arrays for SeqData over all users 0..n_users-1 (a user without rows has an empty span); rows by (user, time).
    Items are i + 1 (0 pads), `video` lists every item so that the model's item ids cover the whole pool."""
    order = np.lexsort((t, u))
    u, i, t = np.asarray(u)[order], np.asarray(i)[order], np.asarray(t)[order]
    count = np.bincount(u, minlength=n_users)
    return {"user": np.arange(n_users), "offset": np.concatenate([[0], np.cumsum(count)]).astype(np.int64),
            "video": np.arange(n_items), "item": (i + 1).astype(np.int32), "time": t.astype(np.int64)}


def with_request_row(seq: dict, t: int) -> dict:
    """One more row at the end of every user's span: the request at time t. Its item is a placeholder that no state
    reads (a state only reads the rows before the one it predicts)."""
    count = np.diff(seq["offset"])
    offset = np.concatenate([[0], np.cumsum(count + 1)]).astype(np.int64)
    item, time = np.ones(offset[-1], dtype=np.int32), np.full(offset[-1], t, dtype=np.int64)
    pos = np.arange(len(seq["item"])) + np.repeat(np.arange(len(count)), count)
    item[pos], time[pos] = seq["item"], seq["time"]
    return {**seq, "offset": offset, "item": item, "time": time}


@torch.no_grad()
def snapshot_scores(model, data, users: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
    """Scores [len(users), n_items] for the request row of each user (data built by with_request_row); a user with no
    row before the request gets `prior` [n_items]."""
    w = data.window(users, 0, model.cfg["max_len"])
    has = w["n"] >= 2
    out = prior.to(w["n"].device).float()[None].repeat(users.numel(), 1)
    if bool(has.any()):
        out[has] = model.score({k: v[has] for k, v in w.items()})[:, 1:].float()
    return out


def gauc_by_item_group(y, s, u, group) -> dict:
    """Within-user AUC of scores s against labels y, separately for the rows of each item group (rows sorted by user):
    {group: (row-weighted mean over the users that have both classes in that slice, rows counted)}."""
    from kurec.metrics import grouped_auc_sorted
    y, s, u, group = np.asarray(y), np.asarray(s), np.asarray(u), np.asarray(group)
    out = {}
    for g in dict.fromkeys(group.tolist()):
        m = group == g
        a, n, _ = grouped_auc_sorted(y[m], s[m], u[m])
        keep = ~np.isnan(a)
        out[g] = (float(np.average(a[keep], weights=n[keep])) if keep.any() else float("nan"), int(n[keep].sum()))
    return out
