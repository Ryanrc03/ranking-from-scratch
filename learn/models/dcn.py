"""E2.2 · 特征交叉02 DCN (TODO).

    cross layer:  x_{l+1} = x_0 * (W_l x_l + b_l) + x_l        (* = element-wise; W_l is [D, D])
    model:        x0 -> n_cross cross layers -> (in parallel with, or followed by) the MLP -> towers

The residual "+ x_l" keeps layer l's input, so stacking L layers gives interactions up to order L+1.
Try n_cross = 1 / 2 / 3. Reference (single task, click, F1): DCN-v2 #9 tab1 0.6536 / random 0.6252;
module study (B0 with sequence + PLE): 1-4 layers all within the seed noise of each other.
"""
from __future__ import annotations

import torch
from torch import nn


class DCN(nn.Module):
    def __init__(self, cardinalities, n_dense, n_tasks, dim=16, n_cross=3, bottom=(512, 256), tower=(128,), dropout=0.1):
        super().__init__()
        raise NotImplementedError

    def forward(self, cat: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
