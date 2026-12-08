"""Building blocks every learning model shares. Interface of a model: forward(cat [B, F] long, dense [B, D]) -> logits [B, T]."""
from __future__ import annotations

import torch
from torch import nn


class Inputs(nn.Module):
    """One embedding table per categorical field. Returns the field vectors [B, F, d] (for FM / SENet / bilinear,
    which work field by field) and the flat input x0 = [all field vectors, dense] [B, F*d + D] (for MLP / DCN)."""

    def __init__(self, cardinalities: list[int], n_dense: int, dim: int = 16):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(c, dim) for c in cardinalities])
        for t in self.tables:
            nn.init.normal_(t.weight, std=0.01)
        self.n_fields, self.dim, self.out_dim = len(cardinalities), dim, len(cardinalities) * dim + n_dense

    def forward(self, cat: torch.Tensor, dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = torch.stack([t(cat[:, j]) for j, t in enumerate(self.tables)], dim=1)
        return e, torch.cat([e.flatten(1), dense], dim=1)


def mlp(in_dim: int, hidden, dropout: float = 0.1) -> tuple[nn.Sequential, int]:
    """Linear-ReLU-Dropout stack; returns the stack and its output width."""
    layers = []
    for h in hidden:
        layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
        in_dim = h
    return nn.Sequential(*layers), in_dim


class Towers(nn.Module):
    """One small MLP + logit per task, all reading the same (or, with per_task=True, their own) representation."""

    def __init__(self, in_dim: int, n_tasks: int, hidden=(128,), dropout: float = 0.1):
        super().__init__()
        self.towers = nn.ModuleList()
        for _ in range(n_tasks):
            stack, out = mlp(in_dim, hidden, dropout)
            self.towers.append(nn.Sequential(stack, nn.Linear(out, 1)))

    def forward(self, h: torch.Tensor | list[torch.Tensor], per_task: bool = False) -> torch.Tensor:
        return torch.cat([t(h[k] if per_task else h) for k, t in enumerate(self.towers)], dim=1)
