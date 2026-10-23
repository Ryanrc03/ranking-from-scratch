"""Multi-task ranking on the Day 3 input (docs/MTL.zh-CN.md §3): one logit per task, [B, T].

The shared input is SeqDCN.encode (F1 embeddings + target item + pooled history + cross layers). On top:
  shared  one shared MLP bottom, a small tower per task (shared-bottom, Caruana 1997)
  mmoe    n_experts expert MLPs, a softmax gate per task over the experts, then the task tower (Ma et al. 2018)
  ple     one CGC layer: n_specific experts per task + n_experts shared ones, each task gates over its own and the
          shared experts (Tang et al. 2020, single level)
esmm = {child: parent} turns a child task into p(child) = p(parent) * p(child | parent), learned on all exposures
(Ma et al. 2018, ESMM); used for long_view given click, which is nested in click for 99% of positives.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from kurec.models.deep import mlp
from kurec.models.din import SeqDCN


class MultiTaskSeq(SeqDCN):
    def __init__(self, cardinalities, n_dense, item_cardinalities, hist_items, hist_fb, n_tasks: int, arch: str = "mmoe",
                 expert_hidden=(512, 256), tower_hidden=(128,), n_experts: int = 4, n_specific: int = 1, esmm=None,
                 dropout: float = 0.1, **seq_kw):
        super().__init__(cardinalities, n_dense, item_cardinalities, hist_items, hist_fb, dropout=dropout, single_head=False, **seq_kw)
        if arch not in ("shared", "mmoe", "ple"):
            raise ValueError(f"unknown arch {arch!r}")
        self.arch, self.n_tasks = arch, n_tasks
        self.esmm = {int(k): int(v) for k, v in (esmm or {}).items()}
        n_shared = 1 if arch == "shared" else n_experts
        experts = [mlp(self.in_dim, expert_hidden, dropout) for _ in range(n_shared + (n_specific * n_tasks if arch == "ple" else 0))]
        self.experts = nn.ModuleList([e for e, _ in experts])
        out = experts[0][1]
        self.n_shared, self.n_specific = n_shared, n_specific
        if arch != "shared":
            n_gate = n_shared + (n_specific if arch == "ple" else 0)
            self.gates = nn.ModuleList([nn.Linear(self.in_dim, n_gate) for _ in range(n_tasks)])
        towers = [mlp(out, tower_hidden, dropout) for _ in range(n_tasks)]
        self.towers = nn.ModuleList([t for t, _ in towers])
        self.heads = nn.ModuleList([nn.Linear(towers[0][1], 1) for _ in range(n_tasks)])

    def _expert_ids(self, task: int) -> list[int]:
        shared = list(range(self.n_shared))
        if self.arch != "ple":
            return shared
        start = self.n_shared + task * self.n_specific
        return list(range(start, start + self.n_specific)) + shared

    def _mix(self, x: torch.Tensor):
        """Per task: (gate weights [B, E_t] or None, mixed expert output [B, out])."""
        outs = [e(x) for e in self.experts]
        if self.arch == "shared":
            return [(None, outs[0])] * self.n_tasks
        mixed = []
        for t in range(self.n_tasks):
            g = torch.softmax(self.gates[t](x), dim=-1)
            stack = torch.stack([outs[i] for i in self._expert_ids(t)], dim=1)  # [B, E_t, out]
            mixed.append((g, (g.unsqueeze(-1) * stack).sum(1)))
        return mixed

    @torch.no_grad()
    def gate_weights(self, cat, dense, ptr) -> torch.Tensor:
        return torch.stack([g for g, _ in self._mix(self.encode(cat, dense, ptr))])

    def forward(self, cat, dense, ptr):
        mixed = self._mix(self.encode(cat, dense, ptr))
        logits = [self.heads[t](self.towers[t](h)).squeeze(-1) for t, (_, h) in enumerate(mixed)]
        for child, parent in self.esmm.items():  # logit of p_parent * p_child|parent, computed in log space
            log_p = F.logsigmoid(logits[parent]) + F.logsigmoid(logits[child])
            log_p = log_p.clamp(max=-1e-7)
            logits[child] = log_p - torch.log1p(-torch.exp(log_p))
        return torch.stack(logits, dim=1)


def build_model(cardinalities, n_dense: int, item_cardinalities, hist_items, hist_fb, seed: int = 0, **kw) -> MultiTaskSeq:
    torch.manual_seed(seed)
    return MultiTaskSeq(list(cardinalities), n_dense, list(item_cardinalities), hist_items, hist_fb, **kw)
