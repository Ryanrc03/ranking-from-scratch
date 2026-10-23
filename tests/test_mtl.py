import numpy as np
import pytest
import torch

from kurec.metrics import auc
from kurec.models import deep, mtl
from kurec.tensors import ChunkStream


def small(arch, n_tasks=3, esmm=None, pooling="mean"):
    rng = np.random.default_rng(0)
    items = rng.integers(0, 4, (20, 1)).astype(np.int32)
    fb = rng.integers(1, 9, 20).astype(np.int8)
    return mtl.build_model([3, 5], 3, [4], items, fb, n_tasks=n_tasks, arch=arch, esmm=esmm, pooling=pooling, seq_len=4,
                           dim=4, expert_hidden=[8], tower_hidden=[4], n_experts=3, dropout=0.0, seed=0)


def inputs(b=6):
    cat = torch.stack([torch.randint(0, 3, (b,)), torch.randint(0, 5, (b,)), torch.randint(0, 4, (b,))], 1)
    lo = torch.randint(0, 10, (b,))
    return cat, torch.randn(b, 3), torch.stack([lo, lo + torch.randint(0, 6, (b,))], 1)


@pytest.mark.parametrize("arch", ["shared", "mmoe", "ple"])
def test_multitask_model_outputs_one_logit_per_task(arch):
    assert small(arch)(*inputs()).shape == (6, 3)


@pytest.mark.parametrize("arch", ["shared", "mmoe", "ple"])
def test_esmm_child_probability_never_exceeds_parent(arch):
    model = small(arch, esmm={1: 0}).eval()
    with torch.no_grad():
        p = torch.sigmoid(model(*inputs(200)))
    assert (p[:, 1] <= p[:, 0] + 1e-6).all()
    assert not torch.allclose(p[:, 1], p[:, 0])


def test_mmoe_gates_are_a_distribution_over_experts():
    model = small("mmoe").eval()
    cat, dense, ptr = inputs()
    with torch.no_grad():
        g = model.gate_weights(cat, dense, ptr)  # [tasks, B, experts]
    assert g.shape == (3, 6, 3)
    torch.testing.assert_close(g.sum(-1), torch.ones(3, 6))


def toy(n, rng):
    """Two dense columns; task 0 depends on x0, task 1 on x1, task 2 = task 0 AND a coin (nested, like long_view)."""
    x = rng.normal(size=(n, 3)).astype(np.float32)
    y0 = rng.random(n) < 1 / (1 + np.exp(-3 * x[:, 0]))
    y1 = rng.random(n) < 1 / (1 + np.exp(-3 * x[:, 1]))
    y2 = y0 & (rng.random(n) < 1 / (1 + np.exp(-3 * x[:, 2])))
    cat = np.zeros((n, 3), dtype=np.int32)
    ptr = np.zeros((n, 2), dtype=np.int32)
    return cat, x, np.stack([y0, y1, y2], 1).astype(np.int8), ptr


@pytest.mark.parametrize("arch", ["shared", "mmoe", "ple"])
def test_fit_learns_every_task_and_records_per_task_auc(arch):
    cat, x, y, ptr = toy(14000, np.random.default_rng(0))
    tr, va = slice(0, 12000), slice(12000, None)
    model = small(arch, esmm={2: 0})
    stream = ChunkStream(cat[tr], x[tr], y[tr], batch_size=128, chunk_rows=4096, seed=0, extra=[ptr[tr]])
    model, info = deep.fit(model, stream, (cat[va], x[va], y[va], ptr[va]), label_col=[0, 1, 2], lr=3e-3, epochs=2,
                           evals_per_epoch=1, patience=10, device="cpu", log_fn=None)
    p = deep.predict(model, cat[va], x[va], ptr[va], device="cpu")
    assert p.shape == (2000, 3)
    aucs = [auc(y[va, k], p[:, k]) for k in range(3)]
    assert min(aucs) > 0.75
    h = info["history"][-1]
    assert h["valid_auc"] == pytest.approx(np.mean([h["valid_auc_0"], h["valid_auc_1"], h["valid_auc_2"]]))
