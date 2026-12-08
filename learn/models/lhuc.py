"""E2.3 · 特征交叉03 LHUC / PPNet (TODO).

    gate_l = 2 * sigmoid(MLP_l(user features))        values in (0, 2), ~1 at init
    h_l    = gate_l * ReLU(W_l h_{l-1})                  scale every hidden layer of the bottom per user

The user-side fields are passed in as field_names (user_active_degree, is_live_streamer, onehot_feat0..17, and
user_id when trained with --ids); pick their columns of the Inputs field vectors as the gate input.
PPNet (快手) = the same gate per task tower. Reference: module study M3, LHUC / PPNet within +-0.001 of B0.
"""
from __future__ import annotations

import torch
from torch import nn

USER_FIELDS = {"user_active_degree", "is_live_streamer", "user_id", *[f"onehot_feat{i}" for i in range(18)]}


class LHUC(nn.Module):
    def __init__(self, cardinalities, n_dense, n_tasks, field_names, dim=16, bottom=(512, 256), tower=(128,), dropout=0.1):
        super().__init__()
        raise NotImplementedError

    def forward(self, cat: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
