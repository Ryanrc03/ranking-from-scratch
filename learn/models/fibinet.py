"""E2.4 · 特征交叉04 SENet + Bilinear (FiBiNet) (TODO). Not tried in the earlier module study.

    SENet:     z = mean_d(e) [B, F] -> FC (F -> F/r) -> ReLU -> FC (F/r -> F) -> sigmoid = field weights a [B, F]
               e' = a[:, :, None] * e                  re-weight each field vector
    Bilinear:  p_ij = e_i * (W e_j) for i < j            (W shared, or one per field i)  -> F(F-1)/2 vectors of size d
    FiBiNet:   concat(bilinear(e), bilinear(e'), dense) -> MLP -> towers

To look at: the average SENet weight per field -- which of the 27 fields the model leans on. Define
diagnose(cat, dense, tasks) -> {field name: mean weight} and train.run saves it to diagnostics.json.
With F = 27 there are 351 field pairs; that is the cost of the bilinear part.
"""
from __future__ import annotations

import torch
from torch import nn


class FiBiNet(nn.Module):
    def __init__(self, cardinalities, n_dense, n_tasks, field_names=None, dim=16, reduction=3, bilinear="all",
                 bottom=(512, 256), tower=(128,), dropout=0.1):
        super().__init__()
        raise NotImplementedError

    def forward(self, cat: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
