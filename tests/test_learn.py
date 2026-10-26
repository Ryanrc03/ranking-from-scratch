"""learn/: model interface, training loop and score mapping on synthetic data (no cached tensors needed)."""
import numpy as np
import polars as pl
import torch

from learn import data
from learn.models.common import Inputs, Towers
from learn.models.shared_bottom import SharedBottom
from learn.train import fit, predict, score

CARDS, N_DENSE = [5, 7, 3], 4


def _split(n: int, seed: int) -> data.Split:
    rng = np.random.default_rng(seed)
    cat = np.stack([rng.integers(0, c, n) for c in CARDS], axis=1).astype(np.int32)
    dense = rng.normal(size=(n, N_DENSE)).astype(np.float32)
    click = (rng.random(n) < 1 / (1 + np.exp(-(2 * dense[:, 0] + (cat[:, 0] == 1))))).astype(np.float32)
    lv = (click * (rng.random(n) < 0.5)).astype(np.float32)
    return data.Split(cat, dense, np.stack([click, lv], axis=1), pl.DataFrame({"user_id": rng.integers(0, 10, n)}))


def test_inputs_shapes():
    e, x0 = Inputs(CARDS, N_DENSE, dim=8)(torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, N_DENSE))
    assert e.shape == (2, 3, 8) and x0.shape == (2, 3 * 8 + N_DENSE)


def test_towers_per_task():
    t = Towers(6, n_tasks=2, hidden=(4,))
    assert t(torch.zeros(3, 6)).shape == (3, 2)
    assert t([torch.zeros(3, 6), torch.ones(3, 6)], per_task=True).shape == (3, 2)


def test_shared_bottom_learns_synthetic_signal():
    torch.manual_seed(0)
    model = SharedBottom(CARDS, N_DENSE, n_tasks=2, dim=4, bottom=(16,), tower=(8,), dropout=0.0)
    tr, va = _split(4000, 0), _split(1000, 1)
    info = fit(model, tr, va, lr=1e-2, epochs=2, batch_size=256, evals_per_epoch=1, device="cpu", log=lambda _: None)
    assert len(info["curve"]) == 2 and info["best_valid_gauc"] > 0.7
    p = predict(model, va.cat, va.dense, "cpu")
    assert p.shape == (1000, 2) and ((p > 0) & (p < 1)).all()


def test_score_uses_own_head_else_first():
    p = np.array([[0.1, 0.2], [0.3, 0.4]])
    s = score(p, ["is_click", "long_view"])
    assert (s["long_view"] == p[:, 1]).all() and (s["is_like"] == p[:, 0]).all()


def test_targets_soft_label_registry(monkeypatch):
    meta = pl.DataFrame({"x": [0.0, 3.0]})
    monkeypatch.setitem(data.TARGETS, "toy", lambda m: (m["x"] / (1 + m["x"])).to_numpy())
    y = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.int8)
    out = data.targets(y, meta, ["long_view", "toy"])
    assert out.tolist() == [[0.0, 0.0], [1.0, 0.75]]
