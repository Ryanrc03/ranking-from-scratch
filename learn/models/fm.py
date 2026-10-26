"""E2.1 · 特征交叉01 FM / DeepFM (TODO).

    FM:      logit = b + sum_i w_i x_i + sum_{i<j} <v_i, v_j> x_i x_j
    O(nk):   sum_{i<j} <v_i, v_j> = 0.5 * ((sum_i v_i)^2 - sum_i v_i^2), summed over the d dimensions
    DeepFM:  logit_k = FM part + tower_k(MLP(x0)), the FM and MLP sharing the field embeddings

Inputs gives the field vectors e [B, F, d]; a dense column j can join the FM as x_j * v_j with its own learned v_j.
Check the O(nk) form against the explicit double loop on a random [2, 5, 3] tensor first (a 3-line test).
Reference on the same F1 features (single task, click): DeepFM #8 tab1 0.6529 / random 0.6223, MLP #7 0.6545 / 0.6220.
"""
from __future__ import annotations

import torch
from torch import nn


def fm_pairwise(e: torch.Tensor) -> torch.Tensor:
    """sum over field pairs i<j of <e_i, e_j>: [B, F, d] -> [B]."""
    raise NotImplementedError


class DeepFM(nn.Module):
    def __init__(self, cardinalities, n_dense, n_tasks, dim=16, bottom=(512, 256), tower=(128,), dropout=0.1):
        super().__init__()
        raise NotImplementedError

    def forward(self, cat: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
