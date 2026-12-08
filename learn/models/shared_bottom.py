"""E1.1 · 排序01 多目标模型: shared bottom + one tower per target.

    x0 = [field embeddings, dense]  ->  shared MLP  ->  tower_k  ->  logit_k,  p_k = sigmoid(logit_k)
    loss = sum_k w_k * BCE(p_k, y_k)

Every task reads the same bottom, so the tasks compete for it: this is the baseline MMoE (E1.3) tries to beat.
"""
from __future__ import annotations

import torch
from torch import nn

from learn.models.common import Inputs, Towers, mlp


class SharedBottom(nn.Module):
    def __init__(self, cardinalities, n_dense, n_tasks, dim=16, bottom=(512, 256), tower=(128,), dropout=0.1):
        super().__init__()
        self.inputs = Inputs(cardinalities, n_dense, dim)
        self.bottom, out = mlp(self.inputs.out_dim, bottom, dropout)
        self.towers = Towers(out, n_tasks, tower, dropout)

    def forward(self, cat: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        _, x0 = self.inputs(cat, dense)
        return self.towers(self.bottom(x0))
