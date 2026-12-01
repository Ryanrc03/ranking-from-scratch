"""LHUC-style gates inside the Pure ranker's MLP (cfg["lhuc"], docs/RANK4_LHUC_MIXER.zh-CN.md)."""
import numpy as np
import pytest
import torch

from kurec.pure.rank.model import DEFAULTS, Ranker
from kurec.pure.rank.train import predict, train
from test_pure_rank_data import T0, _data, t

SMALL = {"dim": 4, "bottom": [8, 6], "tower": [4]}
EVERYWHERE = ["input", "bottom", "tower"]


def _model(**kw):
    torch.manual_seed(0)
    d = _data()
    return Ranker({**DEFAULTS, **SMALL, **kw}, d), d


def _batch(d):
    return d.pairs(t(0, 1, 0), t(0, 1, 2), T0 + 20)


def _open(m):
    """Give every gate a non-trivial output (their last layers start at zero, i.e. gate = 1)."""
    torch.manual_seed(1)
    for name, p in m.named_parameters():
        if "gate" in name and name.endswith("net.2.weight"):
            torch.nn.init.normal_(p, std=1.0)


@pytest.mark.parametrize("mtl", ["shared", "mmoe", "ple"])
def test_gated_model_starts_as_the_ungated_model(mtl):
    plain, d = _model(mtl=mtl)
    gated, _ = _model(mtl=mtl, lhuc=EVERYWHERE, lhuc_in=["uid", "user", "iid"])
    missing, unexpected = gated.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all("gate" in k for k in missing)
    b = _batch(d)
    assert torch.allclose(gated(b, d), plain(b, d), atol=1e-6)
    _open(gated)
    assert not torch.allclose(gated(b, d), plain(b, d), atol=1e-3)


@pytest.mark.parametrize("where", EVERYWHERE)
def test_each_gate_position_changes_the_output_and_trains(where):
    m, d = _model(lhuc=[where], lhuc_in=["uid"], expo_head=True)
    b = _batch(d)
    before = m(b, d).detach()
    _open(m)
    out = m(b, d)
    assert out.shape == (3, 4) and not torch.allclose(out, before, atol=1e-5)  # the fields start small (std 0.01)
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_uid_gate_reads_an_embedding_only_the_gates_use():
    m, d = _model(lhuc=["bottom"], lhuc_in=["uid"])
    assert "uid" not in m.feats and m.gate_ids["uid"].weight.shape == (2, 4)
    _open(m)
    b = _batch(d)  # users 0, 1, 0
    before = m(b, d).detach()
    with torch.no_grad():
        m.gate_ids["uid"].weight[1] += torch.arange(4.0)
    after = m(b, d).detach()
    assert torch.allclose(after[[0, 2]], before[[0, 2]]) and not torch.allclose(after[1], before[1], atol=1e-4)


@pytest.mark.parametrize("sg", [True, False])
def test_stop_gradient_between_gates_and_shared_embeddings(sg):
    m, d = _model(lhuc=["bottom"], lhuc_in=["user", "hist"], lhuc_sg=sg)
    b = _batch(d)
    ctx = m.gate_ctx(m.fields(b, d), b)
    n_user = len(d.user_card)
    assert ctx.shape == (3, 4 * (n_user + 1)) and ctx.requires_grad is (not sg)


def test_all_reads_every_field():
    m, d = _model(lhuc=["tower"], lhuc_in=["all"])
    b = _batch(d)
    assert m.gate_ctx(m.fields(b, d), b).shape == (3, 4 * m.n_fields)


def test_gates_are_off_by_default_and_bad_settings_raise():
    m, d = _model()
    assert not [n for n, _ in m.named_parameters() if "gate" in n]
    with pytest.raises(ValueError, match="lhuc"):
        _model(lhuc=["middle"])
    with pytest.raises(ValueError, match="lhuc_in"):
        _model(lhuc=["bottom"], lhuc_in=["cf"])  # a group the model does not read
    with pytest.raises(ValueError, match="lhuc_in"):
        _model(lhuc=["bottom"], lhuc_in=[])


def test_train_with_gates():
    d = _data()

    class Ev:
        def evaluate(self, model):
            return {"sel": float(predict(model, d, d.rows["valid_std"]).mean())}

    cfg = {**SMALL, "lhuc": EVERYWHERE, "lhuc_in": ["uid", "iid", "all"], "epochs": 2, "batch": 2, "evals_per_epoch": 1,
           "patience": 5, "expo_head": True, "neg_ratio": 1.0}
    model, best, hist = train(cfg, d, Ev(), log=lambda *_: None)
    assert len(hist) == 2 and np.isfinite(best["train_loss"])
    p = predict(model, d, d.rows["train"])
    assert p.shape == (4, 3) and np.all((p > 0) & (p < 1))


def test_gate_values_can_be_read_out_per_position():
    m, d = _model(lhuc=EVERYWHERE, lhuc_in=["uid"], expo_head=True)
    b = _batch(d)
    g = m.gate_values(b, d)
    # one gate on the fields, one per hidden layer of the bottom MLP, one per hidden layer of each of the 4 towers
    assert set(g) == {"input", "bottom/0/0", "bottom/0/1", "tower/0/0", "tower/1/0", "tower/2/0", "tower/3/0"}
    assert g["input"].shape == (3, m.n_fields * 4) and g["bottom/0/1"].shape == (3, 6) and g["tower/3/0"].shape == (3, 4)
    assert all(torch.allclose(v, torch.ones_like(v)) for v in g.values())  # every gate starts at 1
    _open(m)
    g = m.gate_values(b, d)
    assert torch.allclose(g["bottom/0/0"][0], g["bottom/0/0"][2]) and not torch.allclose(g["bottom/0/0"][0], g["bottom/0/0"][1])
