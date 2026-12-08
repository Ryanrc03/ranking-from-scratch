"""Preference alignment by reinforcement, after the supervised stage (GRPO as used by MiniOneRec).

For each request the model proposes a group of items (its best unseen ones: what a full-width constrained beam search
returns). An item earns 1 when it is the item the user was shown next; any other item earns a penalty that grows with
how highly the model ranked it, -(1 / log(rank + 1)) / sum_j (1 / log(j + 1)). The advantage is the reward centred
(and scaled) inside the group, and the loss is -advantage * log p(item): with one update per group the importance
ratio of GRPO is 1, so this is the policy gradient with a group baseline.
"""
from __future__ import annotations

import torch


def grpo_advantage(cand: torch.Tensor, target: torch.Tensor, normalize: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Advantage and reward [B, G] of the candidates cand [B, G] (best first) for the targets [B]."""
    g = cand.shape[1]
    pen = 1.0 / torch.log(torch.arange(1, g + 1, device=cand.device).float() + 1.0)
    pen = -(pen / pen.sum())
    reward = torch.where(cand == target[:, None], torch.ones_like(pen)[None], pen[None])
    adv = reward - reward.mean(1, keepdim=True)
    if normalize:
        adv = adv / (reward.std(1, keepdim=True) + 1e-6)
    return adv, reward


def grpo_loss(model, w: dict, group: int = 16, force_target: bool = False, return_group: bool = False):
    """-mean(advantage * log p) over the `group` best unseen items of each window (its last row is the target).
    force_target puts the target in place of the last candidate when the group missed it, so every group has a reward
    of 1 to learn from (not part of GRPO: a sampled-softmax-like variant)."""
    rows = torch.arange(w["n"].numel(), device=w["n"].device)
    logp = model.score(w)
    target = w["item"][rows, w["n"] - 1]
    hist = w["item"].clone()
    hist[rows, w["n"] - 1] = 0
    with torch.no_grad():
        cand = logp.detach().clone().scatter_(1, hist, float("-inf")).topk(group, dim=1).indices
        if force_target:
            miss = ~(cand == target[:, None]).any(1)
            cand[miss, -1] = target[miss]
        adv, _ = grpo_advantage(cand, target)
    loss = -(adv * logp.gather(1, cand)).mean()
    return (loss, cand) if return_group else loss
