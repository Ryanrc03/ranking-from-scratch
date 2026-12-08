"""learn/: model interface, training loop and score mapping on synthetic data (no cached tensors needed)."""
import numpy as np
import polars as pl
import torch

from learn import data
from learn.models.common import Inputs, Towers
from learn.models.mmoe import MMoE
from learn.models.shared_bottom import SharedBottom
from learn.plots import plot_gates, plot_run
from learn.train import calibrate, fit, predict, reliability_bins, score, selection_score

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
    info = fit(model, tr, va, tasks=["is_click", "long_view"], lr=1e-2, epochs=2, batch_size=256, evals_per_epoch=2,
               device="cpu", log=lambda _: None)
    assert len(info["curve"]) == 4 and info["best_valid_gauc"] > 0.7
    point = info["curve"][-1]
    assert {"epoch", "seconds", "train_loss/long_view", "valid_gauc/long_view", "valid_logloss/is_click"} <= point.keys()
    assert info["curve"][-1]["train_loss/is_click"] < info["curve"][0]["train_loss/is_click"] + 0.05
    p = predict(model, va.cat, va.dense, "cpu")
    assert p.shape == (1000, 2) and ((p > 0) & (p < 1)).all()


def test_calibrate_inverts_negative_downsampling():
    true, alpha = 0.1, 0.2
    sampled = true / (true + alpha * (1 - true))  # rate seen after keeping alpha of the negatives
    assert np.isclose(calibrate(np.array([sampled]), alpha)[0], true)
    p = np.array([0.0, 0.3, 0.9])
    assert np.allclose(calibrate(p, 1.0), p)


def test_neg_rate_raises_mean_prediction_and_calibrate_restores_it():
    tr, va = _split(6000, 0), _split(2000, 1)
    means = {}
    for alpha in (1.0, 0.25):
        torch.manual_seed(0)
        model = SharedBottom(CARDS, N_DENSE, n_tasks=2, dim=4, bottom=(16,), tower=(8,), dropout=0.0)
        fit(model, tr, va, neg_rate=[alpha, 1.0], lr=1e-2, epochs=2, batch_size=256, evals_per_epoch=1, device="cpu",
            log=lambda _: None)
        p = predict(model, va.cat, va.dense, "cpu")[:, 0]
        means[alpha] = (p.mean(), calibrate(p, alpha).mean())
    base_rate = va.Y[:, 0].mean()
    assert means[0.25][0] > means[1.0][0] + 0.1  # trained on fewer negatives -> over-predicts
    assert abs(means[0.25][1] - base_rate) < 0.05  # calibrated back to the true rate


def test_selection_score_first_mean_and_tab1():
    point = {"valid_gauc/a": 0.70, "valid_gauc/b": 0.60, "valid_gauc_tab1/a": 0.65, "valid_gauc_tab1/b": float("nan")}
    assert selection_score(point, ["a", "b"]) == 0.70
    assert np.isclose(selection_score(point, ["a", "b"], "mean"), 0.65)
    assert selection_score(point, ["a", "b"], "mean", select_tab=1) == 0.65  # NaN (soft target) left out of the mean


def test_reliability_bins_equal_count_and_rates():
    p = np.linspace(0.01, 0.99, 100)
    y = (np.arange(100) >= 50).astype(int)
    bins = reliability_bins(y, p, n_bins=4)
    assert [b["n"] for b in bins] == [25] * 4
    assert [b["y_rate"] for b in bins] == [0.0, 0.0, 1.0, 1.0]
    assert bins[0]["p_mean"] < bins[-1]["p_mean"]


def test_plot_run_writes_figures(tmp_path):
    (tmp_path / "config.json").write_text('{"labels": ["is_click", "toy"]}')
    pl.DataFrame({"epoch": [0.5, 1.0], "seconds": [1.0, 2.0], "train_loss/is_click": [0.6, 0.5],
                  "valid_logloss/is_click": [0.62, 0.55], "valid_gauc/is_click": [0.6, 0.65], "train_loss/toy": [0.3, 0.2],
                  "valid_logloss/toy": [0.31, 0.25], "valid_gauc/toy": [float("nan")] * 2}).write_csv(tmp_path / "curve.csv")
    pl.DataFrame({"set": ["test_tab1"] * 2 + ["random"] * 2, "task": ["is_click"] * 4, "bin": [0, 1, 0, 1], "n": [5] * 4,
                  "p_mean": [0.2, 0.6, 0.2, 0.6], "y_rate": [0.25, 0.55, 0.1, 0.3]}).write_csv(tmp_path / "calibration.csv")
    plot_run(tmp_path)
    assert (tmp_path / "curves.png").stat().st_size > 0 and (tmp_path / "calibration.png").stat().st_size > 0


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


def test_mmoe_gates_are_per_task_distributions():
    torch.manual_seed(0)
    model = MMoE(CARDS, N_DENSE, n_tasks=2, dim=4, n_experts=3, expert=(16,), tower=(8,), gate_dropout=0.5).eval()
    cat, dense = torch.zeros(5, 3, dtype=torch.long), torch.randn(5, N_DENSE)
    assert model(cat, dense).shape == (5, 2)
    g = model.gates(model.inputs(cat, dense)[1])
    assert g.shape == (5, 2, 3) and torch.allclose(g.sum(-1), torch.ones(5, 2))
    d = model.diagnose(cat, dense, ["is_click", "long_view"])
    assert set(d) == {"is_click", "long_view"} and len(d["is_click"]["mean"]) == 3
    assert abs(sum(d["is_click"]["mean"]) - 1) < 1e-5 and 1 / 3 - 1e-6 <= d["is_click"]["max_mean"] <= 1


def test_mmoe_learns_synthetic_signal():
    torch.manual_seed(0)
    model = MMoE(CARDS, N_DENSE, n_tasks=2, dim=4, n_experts=2, expert=(16,), tower=(8,), dropout=0.0, gate_dropout=0.1)
    tr, va = _split(4000, 0), _split(1000, 1)
    info = fit(model, tr, va, tasks=["is_click", "long_view"], lr=1e-2, epochs=2, batch_size=256, evals_per_epoch=1,
               device="cpu", log=lambda _: None)
    assert info["best_valid_gauc"] > 0.7


def test_mmoe_fixed_gate_is_uniform_average_of_experts():
    model = MMoE(CARDS, N_DENSE, n_tasks=2, dim=4, n_experts=4, expert=(16,), tower=(8,), learned_gate=False).eval()
    g = model.gates(model.inputs(torch.zeros(3, 3, dtype=torch.long), torch.randn(3, N_DENSE))[1])
    assert torch.allclose(g, torch.full((3, 2, 4), 0.25)) and model.gate is None


def test_plot_gates_one_panel_per_run(tmp_path):
    import json
    runs = []
    for i in range(2):
        r = tmp_path / f"run{i}"
        r.mkdir()
        (r / "diagnostics.json").write_text(json.dumps({t: {"mean": [0.7, 0.1, 0.1, 0.1], "max_mean": 0.7} for t in ["is_click", "is_like"]}))
        runs.append(r)
    plot_gates(runs, tmp_path / "gates.png", labels=["a", "b"], ncols=2)
    assert (tmp_path / "gates.png").stat().st_size > 0
