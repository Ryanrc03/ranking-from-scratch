"""Day C pieces: task-loss weighting, in-request listwise loss, grouped batches, PLE levels / HoME groups / STEM task
embeddings in kurec.models.rank."""
import numpy as np
import pytest
import torch

from kurec.metrics import auc
from kurec.models import deep, rank
from kurec.tensors import ChunkStream

BASE = ["tab", "user_active_degree"]


def small(mtl_cfg, n_tasks=3, seed=0):
    rng = np.random.default_rng(0)
    items = np.stack([rng.integers(0, 6, 20), rng.integers(0, 4, 20)], axis=1).astype(np.int32)
    ev = {"all": {"items": items, "fb": rng.integers(1, 9, 20).astype(np.int32), "time": np.arange(20, dtype=np.int64)}}
    return rank.build_model(BASE, [3, 5], 3, [6, 4], ev, {"dim": 4, "dropout": 0.0, "seq": [{"type": "mean", "len": 4}],
                            "backbone": {"type": "dcn", "layers": 1}, "mtl": mtl_cfg}, n_tasks=n_tasks, seed=seed)


def inputs(b=6):
    cat = torch.stack([torch.randint(0, 3, (b,)), torch.randint(0, 5, (b,)), torch.randint(0, 6, (b,)), torch.randint(0, 4, (b,))], 1)
    lo = torch.randint(0, 10, (b,))
    hi = lo + torch.randint(0, 6, (b,))
    return cat, torch.randn(b, 3), torch.stack([lo, hi, lo, hi], 1)


MTLS = [{"type": "ple", "levels": 2, "n_experts": 2, "n_specific": 1, "expert_hidden": [8], "tower_hidden": [4]},
        {"type": "ple", "levels": 1, "groups": [[0, 1], [2]], "n_group": 1, "expert_act": "swish_bn", "n_experts": 1,
         "expert_hidden": [8], "tower_hidden": [4]},
        {"type": "ple", "levels": 2, "task_emb": [2], "n_experts": 2, "expert_hidden": [8], "tower_hidden": [4]}]


@pytest.mark.parametrize("cfg", MTLS, ids=["ple2", "home", "stem"])
def test_extended_ple_variants_output_one_logit_per_task_and_train(cfg):
    model = small(cfg)
    out = model(*inputs())
    assert out.shape == (6, 3)
    out.sum().backward()
    assert all(p.grad is not None for n, p in model.named_parameters() if n.startswith("mtl.") and "running" not in n)


def test_home_groups_restrict_each_task_gate_to_its_own_group():
    model = small(MTLS[1]).eval()
    ext = model.mtl
    # per task: 1 specific + 1 group expert + 1 shared expert
    assert [len(ext.task_expert_ids(0, t)) for t in range(3)] == [3, 3, 3]
    g0, g2 = set(ext.task_expert_ids(0, 0)), set(ext.task_expert_ids(0, 2))
    shared = set(ext.shared_ids(0))
    assert (g0 & g2) == shared  # tasks in different groups share only the global experts


def test_stem_task_embeddings_get_gradient_only_from_their_task():
    model = small(MTLS[2])
    out = model(*inputs())
    out[:, 0].sum().backward()  # click head only
    assert model.task_emb[0].weight.grad is None or model.task_emb[0].weight.grad.abs().sum() == 0
    model.zero_grad()
    model(*inputs())[:, 2].sum().backward()
    assert model.task_emb[0].weight.grad.abs().sum() > 0


def test_listwise_loss_is_softmax_cross_entropy_inside_groups_with_both_classes():
    logit = torch.tensor([2.0, 0.0, 1.0, 5.0, -1.0, 3.0])
    y = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    g = torch.tensor([7, 7, 7, 9, 9, 4])  # group 4 has only a positive: skipped
    l7 = -(2.0 - torch.logsumexp(torch.tensor([2.0, 0.0, 1.0]), 0))
    l9 = -(5.0 - torch.logsumexp(torch.tensor([5.0, -1.0]), 0))
    torch.testing.assert_close(deep.listwise_loss(logit, y, g), (l7 + l9) / 2)
    assert deep.listwise_loss(logit, torch.zeros(6), g) == 0


def test_grouped_stream_keeps_each_group_contiguous_and_yields_group_ids():
    n = 1000
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 120, n)
    cat = np.arange(n, dtype=np.int32)[:, None]
    stream = ChunkStream(cat, np.zeros((n, 1), np.float32), np.zeros((n, 1), np.int8), batch_size=64, chunk_rows=n,
                         seed=0, groups=groups)
    assert stream.has_groups
    seen, order = [], []
    for c, d, y, g in stream.epoch(0):
        np.testing.assert_array_equal(groups[c[:, 0]], g)
        order.append(g)
        seen.append(c[:, 0])
    g_all = np.concatenate(order)
    changes = np.flatnonzero(np.diff(g_all)) + 1
    assert len(changes) + 1 == np.unique(groups).size  # every group appears as one run
    assert sorted(np.concatenate(seen).tolist()) == list(range(n))


def toy(n, rng):
    x = rng.normal(size=(n, 3)).astype(np.float32)
    y0 = rng.random(n) < 1 / (1 + np.exp(-3 * x[:, 0]))
    y1 = rng.random(n) < 1 / (1 + np.exp(-3 * x[:, 1]))
    y2 = rng.random(n) < 1 / (1 + np.exp(-3 * x[:, 2]))
    cat = np.zeros((n, 4), dtype=np.int32)
    ptr = np.zeros((n, 4), dtype=np.int32)
    return cat, x, np.stack([y0, y1, y2], 1).astype(np.int8), ptr


@pytest.mark.parametrize("loss", [{"task_weights": [1.0, 1.0, 5.0]}, {"uncertainty": True},
                                  {"listwise": {"weight": 0.5, "task": 0}}])
def test_fit_with_task_weights_uncertainty_or_listwise_still_learns_every_task(loss):
    rng = np.random.default_rng(0)
    cat, x, y, ptr = toy(14000, rng)
    groups = np.repeat(np.arange(14000 // 7), 7)
    tr, va = slice(0, 12000), slice(12000, None)
    model = small({"type": "ple", "n_experts": 2, "expert_hidden": [16], "tower_hidden": [8]})
    stream = ChunkStream(cat[tr], x[tr], y[tr], batch_size=140, chunk_rows=12000, seed=0, extra=[ptr[tr]],
                         groups=groups[tr] if "listwise" in loss else None)
    model, info = deep.fit(model, stream, (cat[va], x[va], y[va], ptr[va]), label_col=[0, 1, 2], lr=3e-3, epochs=2,
                           evals_per_epoch=1, patience=10, device="cpu", log_fn=None, loss=loss)
    p = deep.predict(model, cat[va], x[va], ptr[va], device="cpu")
    assert min(auc(y[va, k], p[:, k]) for k in range(3)) > 0.75
    if loss.get("uncertainty"):
        assert len(info["log_vars"]) == 3
