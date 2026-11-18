"""Retrieval losses on L2-normalised vectors. All return a per-sample loss vector.

listwise  : full-catalogue softmax with per-item weights, or in-batch softmax with logQ correction
pairwise  : BPR, hinge
pointwise : BCE
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

NEG_INF = float("-inf")


def full_softmax_loss(uv, v, target, tau: float, fn_mask=None, hard_mask=None, hard_alpha: float = 1.0, prior=None):
    """-s(u, i+) + log sum_j w_j exp(s(u, j)).  w_j = 0 where fn_mask (never the target), hard_alpha where hard_mask."""
    logits = uv @ v.T / tau
    if logits.dim() == 3:  # multi-interest [B, K, I]: each item is scored by its best-matching interest
        logits = logits.max(1).values
    if prior is not None:  # per-item log-prior absorbed at train time (e.g. exposure propensity), dropped at inference
        logits = logits + prior[None, :]
    rows = torch.arange(target.numel(), device=target.device)
    if hard_mask is not None and hard_alpha != 1.0:
        logits = logits + math.log(hard_alpha) * hard_mask
    if fn_mask is not None:
        fn = fn_mask.clone()
        fn[rows, target] = False
        logits = logits.masked_fill(fn, NEG_INF)
    return F.cross_entropy(logits, target, reduction="none")


def inbatch_softmax_loss(uv, vb, items, tau: float, logq=None, fn_mask=None):
    """In-batch negatives. Other rows holding the same item are removed; logq (per batch item) corrects popularity
    sampling; fn_mask[b, b'] removes negatives that the user of row b is known to like."""
    n = items.numel()
    logits = uv @ vb.T / tau
    if logq is not None:
        logits = logits - logq[None, :]
    eye = torch.eye(n, dtype=torch.bool, device=items.device)
    drop = (items[:, None] == items[None, :]) & ~eye
    if fn_mask is not None:
        drop = drop | (fn_mask & ~eye)
    return F.cross_entropy(logits.masked_fill(drop, NEG_INF), torch.arange(n, device=items.device), reduction="none")


def bpr_loss(s_pos, s_neg, tau: float, neg_valid=None):
    """-log sigmoid((s+ - s-) / tau), averaged over the valid negatives of each row."""
    loss = F.softplus(-(s_pos[:, None] - s_neg) / tau)
    return _row_mean(loss, neg_valid)


def hinge_loss(s_pos, s_neg, margin: float, neg_valid=None):
    return _row_mean(F.relu(margin - s_pos[:, None] + s_neg), neg_valid)


def bce_loss(logit, label):
    return F.binary_cross_entropy_with_logits(logit, label, reduction="none")


def _row_mean(loss, valid):
    if valid is None:
        return loss.mean(1)
    valid = valid.float()
    return (loss * valid).sum(1) / valid.sum(1).clamp(min=1.0)
