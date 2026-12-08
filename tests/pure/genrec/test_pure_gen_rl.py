"""Preference alignment by reinforcement (GRPO, the third stage of MiniOneRec) for the generative model."""
import math

import numpy as np
import pytest
import torch

from kurec.pure.genrec.model import GEN_DEFAULTS, SidNextItem
from kurec.pure.genrec.rl import grpo_advantage, grpo_loss
from kurec.pure.genrec.sid import random_codes
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.evaluate import evaluate, summarize
from kurec.pure.nextitem.train import train

N, K, L = 30, 4, 3
T0, H = 1_649_433_600_000, 3_600_000
SMALL = {"dim": 8, "layers": 2, "heads": 2, "max_len": 6, "dropout": 0.0}


def test_reward_is_one_for_the_hit_and_a_rank_weighted_penalty_for_the_rest():
    cand = torch.tensor([[7, 3, 9], [1, 2, 4]])
    adv, reward = grpo_advantage(cand, torch.tensor([3, 8]), normalize=False)
    w = [1 / math.log(r + 1) for r in (1, 2, 3)]
    z = sum(w)
    assert reward[0].tolist() == pytest.approx([-w[0] / z, 1.0, -w[2] / z])  # the hit earns 1, the others their penalty
    assert reward[1].tolist() == pytest.approx([-w[0] / z, -w[1] / z, -w[2] / z])  # no hit: the top negative costs most
    assert torch.allclose(adv, reward - reward.mean(1, keepdim=True))


def test_normalised_advantage_has_zero_mean_and_unit_scale_per_group():
    cand = torch.tensor([[7, 3, 9, 5], [1, 2, 4, 6]])
    adv, _ = grpo_advantage(cand, torch.tensor([3, 8]))
    assert torch.allclose(adv.mean(1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(adv.std(1), torch.ones(2), atol=1e-3)
    assert int(adv[0].argmax()) == 1 and int(adv[1].argmin()) == 0


def _model_and_window():
    torch.manual_seed(0)
    m = SidNextItem({**GEN_DEFAULTS, **SMALL}, N, T0, T0 + 30 * 24 * H, codes=random_codes(N, L, K, seed=0), k=K).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1:
                p.mul_(20.0)
    g = torch.Generator().manual_seed(0)
    item = torch.stack([torch.randperm(N, generator=g)[:6] + 1 for _ in range(3)])
    n = torch.tensor([6, 4, 5])
    valid = torch.arange(6)[None, :] < n[:, None]
    return m, {"n": n, "item": item * valid, "time": (T0 + torch.arange(6)[None, :] * H).expand(3, -1) * valid}


def test_grpo_loss_is_minus_advantage_times_log_probability_of_the_best_unseen_items():
    m, w = _model_and_window()
    loss = grpo_loss(m, w, group=5)
    rows = torch.arange(3)
    logp = m.score(w)
    target = w["item"][rows, w["n"] - 1]
    hist = w["item"].clone()
    hist[rows, w["n"] - 1] = 0
    ranked = logp.detach().clone().scatter_(1, hist, float("-inf"))
    cand = ranked.topk(5, dim=1).indices
    assert not (cand[:, :, None] == hist[:, None, :]).any()
    adv, _ = grpo_advantage(cand, target)
    assert float(loss) == pytest.approx(float(-(adv * logp.gather(1, cand)).mean()), rel=1e-5)


def test_forcing_the_target_into_the_group_replaces_the_last_candidate_when_it_was_missed():
    m, w = _model_and_window()
    rows = torch.arange(3)
    target = w["item"][rows, w["n"] - 1]
    loss, cand = grpo_loss(m, w, group=3, force_target=True, return_group=True)
    assert bool((cand == target[:, None]).any(1).all())
    assert torch.isfinite(loss)


def test_training_can_start_from_given_weights_and_add_the_reinforcement_term():
    rng = np.random.default_rng(0)
    users, length = 64, 8
    start = rng.integers(1, N + 1, users)
    item = ((start[:, None] - 1 + 3 * np.arange(length)[None, :]) % N + 1).reshape(-1)
    data = SeqData({"user": np.arange(users), "offset": np.arange(users + 1) * length, "video": np.arange(N),
                    "item": item.astype(np.int32), "time": (T0 + np.tile(np.arange(length) * H, users)).astype(np.int64)})
    codes = random_codes(N, L, K, seed=1)
    make = lambda *a: SidNextItem(*a, codes=codes, k=K)  # noqa: E731
    cfg = {**GEN_DEFAULTS, **SMALL, "dim": 16, "max_len": 8, "epochs": 30, "batch": 32, "lr": 5e-3, "eval_every": 30, "patience": 0, "amp": False}
    model, hist = train(cfg, data, drop=1, eval_drop=0, model_fn=make, log=lambda s: None)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    before = summarize(evaluate(model, data, 0))["ndcg@10"]
    tuned, hist2 = train({**cfg, "epochs": 1, "lr": 0.0, "rl_w": 1.0, "rl_group": 4, "eval_every": 1}, data, drop=1, eval_drop=0,
                         model_fn=make, init=state, log=lambda s: None)
    assert hist2[-1]["ndcg@10"] == pytest.approx(before)  # zero learning rate: the given weights, unchanged
    tuned, hist3 = train({**cfg, "epochs": 5, "lr": 1e-3, "rl_w": 1.0, "rl_group": 4, "rl_force": True, "eval_every": 5}, data, drop=1,
                         eval_drop=0, model_fn=make, init=state, log=lambda s: None)
    assert hist3[-1]["ndcg@10"] >= before - 0.05  # the extra term does not wreck a trained model
