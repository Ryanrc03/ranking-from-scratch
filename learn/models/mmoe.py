"""E1.3 · 排序02 MMoE: several experts, one softmax gate and one output head per target.

    experts:  h_i = Expert_i(x0),            i = 1..n_experts        (each an MLP, same shape as the shared bottom)
    gates:    g_k = softmax(W_k x0),          k = 1..n_tasks         ([B, n_experts], one gate per task)
    task k:   z_k = sum_i g_k[i] * h_i  ->  tower_k  ->  logit_k

Shared bottom is the special case n_experts = 1: every task then reads the same z. With several experts each task
mixes its own z, so click and follow no longer have to share one representation.

To look at after training: the average gate weights per task. 极化 (polarization) = one expert gets ~1 and the
others ~0, so MMoE degenerates into separate or shared bottoms. The lecture's fix: dropout on the softmax output
(gate_dropout, e.g. 0.1). diagnose() returns those numbers; train.run saves them to diagnostics.json.

learned_gate=False is the capacity control: same experts, every gate fixed to 1/n_experts, so all tasks read one
equal average. MMoE minus this control = what the per-task gates add beyond having 4 experts' worth of parameters.
"""
from __future__ import annotations

import torch
from torch import nn

from learn.models.common import Inputs, Towers, mlp


class MMoE(nn.Module):
    def __init__(self, cardinalities, n_dense, n_tasks, dim=16, n_experts=4, expert=(512, 256), tower=(128,), dropout=0.1,
                 gate_dropout=0.0, learned_gate=True):
        super().__init__()
        self.inputs = Inputs(cardinalities, n_dense, dim)
        self.experts = nn.ModuleList()
        for _ in range(n_experts):
            stack, out = mlp(self.inputs.out_dim, expert, dropout)
            self.experts.append(stack)
        # one linear gate per task, all in one matrix: x0 -> n_tasks * n_experts logits
        self.gate = nn.Linear(self.inputs.out_dim, n_tasks * n_experts) if learned_gate else None
        self.gate_dropout = nn.Dropout(gate_dropout)
        self.towers = Towers(out, n_tasks, tower, dropout)  # the four output heads
        self.n_tasks, self.n_experts = n_tasks, n_experts

    def gates(self, x0: torch.Tensor) -> torch.Tensor:
        """[B, n_tasks, n_experts]; each row sums to 1 (before gate dropout)."""
        if self.gate is None:
            return x0.new_full((x0.shape[0], self.n_tasks, self.n_experts), 1 / self.n_experts)
        return self.gate(x0).view(-1, self.n_tasks, self.n_experts).softmax(-1)

    def forward(self, cat: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        _, x0 = self.inputs(cat, dense)
        h = torch.stack([e(x0) for e in self.experts], dim=1)  # [B, n_experts, d]
        g = self.gate_dropout(self.gates(x0))  # training only: zero a weight now and then so no expert is relied on alone
        z = torch.einsum("bte,bed->btd", g, h)  # task k's own mix of the experts, [B, n_tasks, d]
        return self.towers(z.unbind(1), per_task=True)

    @torch.no_grad()
    def diagnose(self, cat: torch.Tensor, dense: torch.Tensor, tasks: list[str]) -> dict:
        """Per task: mean gate weight per expert, mean of the row-wise max weight (1/n_experts = uniform, 1 = fully
        polarized) and the share of rows whose top expert takes > 0.9."""
        g = self.gates(self.inputs(cat, dense)[1])
        top = g.max(-1).values
        return {t: {"mean": g[:, k].mean(0).tolist(), "max_mean": top[:, k].mean().item(),
                    "share_top_gt_0.9": (top[:, k] > 0.9).float().mean().item()} for k, t in enumerate(tasks)}
