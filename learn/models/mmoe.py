"""E1.3 · 排序02 MMoE (TODO: write this one yourself after watching the lecture).

    experts:  h_i = Expert_i(x0),            i = 1..n_experts        (each an MLP, same shape as the shared bottom)
    gates:    g_k = softmax(W_k x0),          k = 1..n_tasks         ([B, n_experts], one gate per task)
    task k:   z_k = sum_i g_k[i] * h_i  ->  tower_k  ->  logit_k

To look at after training: the average gate weights per task. 极化 (polarization) = one expert gets ~1 and the
others ~0, so MMoE degenerates into separate or shared bottoms. The lecture's fix: dropout on the softmax output
(gate_dropout, e.g. 0.1). Compare with E1.1 (shared bottom) on the same tasks and seed.
"""
from __future__ import annotations

import torch
from torch import nn


class MMoE(nn.Module):
    def __init__(self, cardinalities, n_dense, n_tasks, dim=16, n_experts=4, expert=(512, 256), tower=(128,), dropout=0.1,
                 gate_dropout=0.0):
        super().__init__()
        raise NotImplementedError("E1.3: Inputs -> n_experts MLPs -> one softmax gate per task -> Towers(per_task=True)")

    def forward(self, cat: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
