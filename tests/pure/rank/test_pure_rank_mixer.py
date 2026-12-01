"""RankMixer-style token backbone of the Pure ranker (kurec/pure/rank/mixer.py; cfg cross = "mix")."""
import numpy as np
import pytest
import torch

from kurec.pure.rank.mixer import Mixer, TokenLinear, token_mix
from kurec.pure.rank.model import DEFAULTS, Ranker
from kurec.pure.rank.train import predict, train
from test_pure_rank_data import T0, _data, t

SMALL = {"dim": 4, "bottom": [8], "tower": [4], "mx_tokens": 4, "mx_dim": 8, "mx_heads": 2, "n_cross": 1}


def _mixer(**kw):
    torch.manual_seed(0)
    cfg = dict(n_in=20, tokens=4, d=8, layers=2, mix="token", ffn="token", ff=2, heads=2, pool="mean")
    return Mixer(**{**cfg, **kw}).eval()


def _ranker(**kw):
    torch.manual_seed(0)
    d = _data()
    return Ranker({**DEFAULTS, **SMALL, "cross": "mix", **kw}, d), d


def test_token_linear_is_one_linear_map_per_token():
    torch.manual_seed(0)
    lin = TokenLinear(3, 4, 5)
    x = torch.randn(2, 3, 4)
    out = lin(x)
    assert out.shape == (2, 3, 5) and not torch.allclose(lin.w[0], lin.w[1])
    for k in range(3):
        assert torch.allclose(out[:, k], x[:, k] @ lin.w[k] + lin.b[k], atol=1e-6)


def test_token_mixing_moves_head_h_of_every_token_into_token_h():
    T, k = 3, 2  # 3 tokens of width 6: 3 heads of width 2 each
    x = torch.arange(T * T * k, dtype=torch.float32).view(1, T, T * k)
    y = token_mix(x)
    for h in range(T):
        assert torch.equal(y[0, h], torch.cat([x[0, tok, h * k:(h + 1) * k] for tok in range(T)]))
    assert torch.equal(token_mix(y), x)  # swapping tokens and heads twice restores the input
    with pytest.raises(ValueError, match="divisible"):
        token_mix(torch.zeros(1, 3, 4))


def test_tokenizer_cuts_the_input_into_equal_chunks_with_their_own_projection():
    m = _mixer(n_in=18)  # 18 values -> 4 chunks of 5, the last one padded
    x = torch.randn(2, 18)
    tok = m.tokens(x)
    x2 = x.clone()
    x2[:, 7] += 1.0  # value 7 lies in chunk 1
    changed = (m.tokens(x2) - tok).abs().amax(dim=(0, 2)) > 1e-6
    assert tok.shape == (2, 4, 8) and changed.tolist() == [False, True, False, False]


@pytest.mark.parametrize("mix,others", [("none", False), ("token", True), ("attn", True)])
def test_tokens_exchange_information_only_through_the_mixing_step(mix, others):
    m = _mixer(mix=mix)
    x = torch.randn(2, 20)
    x2 = x.clone()
    x2[:, 0] += 1.0  # chunk 0
    changed = (m.states(x2) - m.states(x)).abs().amax(dim=(0, 2)) > 1e-6
    assert changed.tolist() == [True] + [others] * 3


def test_per_token_ffn_equals_the_shared_one_when_every_token_holds_the_same_weights():
    own, shared = _mixer(ffn="token"), _mixer(ffn="shared")
    count = lambda m: sum(p.numel() for b in m.blocks for f in (b.ff1, b.ff2) for p in f.parameters())  # noqa: E731
    assert count(own) == 4 * count(shared)
    x = torch.randn(3, 20)
    assert not torch.allclose(own.states(x), shared.states(x), atol=1e-4)
    with torch.no_grad():
        for bo, bs in zip(own.blocks, shared.blocks):
            for a, s in ((bo.ff1, bs.ff1), (bo.ff2, bs.ff2)):
                a.w.copy_(s.weight.T.expand_as(a.w))
                a.b.copy_(s.bias.expand_as(a.b))
    assert torch.allclose(own.states(x), shared.states(x), atol=1e-5)


def test_output_is_the_mean_of_the_tokens_or_all_of_them():
    x = torch.randn(2, 20)
    mean, flat = _mixer(pool="mean"), _mixer(pool="flat")
    assert mean(x).shape == (2, 8) == (2, mean.out_dim) and flat(x).shape == (2, 32) == (2, flat.out_dim)
    assert torch.allclose(mean(x), mean.states(x).mean(1)) and torch.allclose(flat(x), flat.states(x).flatten(1))


@pytest.mark.parametrize("bad", [{"mix": "conv"}, {"ffn": "none"}, {"pool": "max"}, {"tokens": 3}])
def test_bad_mixer_settings_raise(bad):
    with pytest.raises(ValueError):
        _mixer(**bad)  # tokens = 3: token mixing needs a width divisible by the number of tokens


@pytest.mark.parametrize("mix,ffn,pool,bottom,mode", [
    ("token", "token", "mean", [], "stacked"), ("attn", "token", "flat", [8], "stacked"),
    ("token", "shared", "mean", [8], "parallel"), ("none", "token", "mean", [], "stacked"), ("attn", "shared", "mean", [], "stacked")])
def test_mixer_backbone_gives_one_logit_per_task_and_trains(mix, ffn, pool, bottom, mode):
    m, d = _ranker(mx_mix=mix, mx_ffn=ffn, mx_pool=pool, bottom=bottom, cross_mode=mode, expo_head=True)
    out = m(d.pairs(t(0, 1, 0), t(0, 1, 2), T0 + 20), d)
    assert out.shape == (3, 4) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_mixer_is_off_by_default_and_reads_the_candidate_when_on():
    plain, d = _ranker(cross="none")
    assert not hasattr(plain, "xf")
    m, _ = _ranker()
    torch.nn.init.normal_(m.iid.weight, std=1.0)
    m.eval()
    a = m(d.pairs(t(0, 0), t(0, 2), T0 + 20), d)
    assert not torch.allclose(a[0], a[1], atol=1e-5)


def test_train_with_the_mixer_and_gates():
    d = _data()

    class Ev:
        def evaluate(self, model):
            return {"sel": float(predict(model, d, d.rows["valid_std"]).mean())}

    cfg = {**SMALL, "cross": "mix", "bottom": [], "lhuc": ["tower"], "lhuc_in": ["uid"], "epochs": 2, "batch": 2,
           "evals_per_epoch": 1, "patience": 5, "expo_head": True, "neg_ratio": 1.0}
    model, best, hist = train(cfg, d, Ev(), log=lambda *_: None)
    assert len(hist) == 2 and np.isfinite(best["train_loss"])
    p = predict(model, d, d.rows["train"])
    assert p.shape == (4, 3) and np.all((p > 0) & (p < 1))


# ---- token-specific feed-forward nets inside the attention stacks of the last round (cfg xf_ffn = "token")

def test_encoder_with_own_ffns_equals_the_shared_one_when_the_weights_are_tied():
    from kurec.pure.rank.transformer import Encoder
    torch.manual_seed(0)
    shared = Encoder(8, 2, 2, 2, 0.0).eval()
    torch.manual_seed(0)
    own = Encoder(8, 2, 2, 2, 0.0, own=2).eval()  # the last 2 of the 5 tokens get their own feed-forward nets
    own.load_state_dict(shared.state_dict(), strict=False)
    x, allow = torch.randn(3, 5, 8), torch.ones(3, 1, 5, dtype=torch.bool)
    assert not torch.allclose(own(x, allow), shared(x, allow), atol=1e-4)
    with torch.no_grad():
        for bo, bs in zip(own.blocks, shared.blocks):
            for a, s in ((bo.own1, bs.ff[0]), (bo.own2, bs.ff[2])):
                a.w.copy_(s.weight.T.expand_as(a.w))
                a.b.copy_(s.bias.expand_as(a.b))
    assert torch.allclose(own(x, allow), shared(x, allow), atol=1e-5)


@pytest.mark.parametrize("cross", ["tf", "uni"])
def test_attention_stacks_with_one_ffn_per_feature_token_train(cross):
    seq = {"seq_src": "expo", "seq_side": [], "hist_len": 3, "xf_dim": 8, "xf_heads": 2, "xf_tokens": "group"}
    m, d = _ranker(cross=cross, xf_ffn="token", expo_head=True, **seq)
    block = m.xf.enc.blocks[0]
    assert block.own1.w.shape[0] == m.xf.tok.n_tokens and hasattr(block, "ff") is (cross == "uni")  # events share one
    out = m(d.pairs(t(0, 1, 0), t(0, 1, 2), T0 + 3 * 86_400_000), d)
    assert out.shape == (3, 4) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


# ---- one token per feature group instead of equal chunks (cfg mx_tokenizer = "group")

def test_mixer_can_take_one_token_per_listed_slice():
    m = _mixer(n_in=20, sizes=[8, 4, 6, 2], mix="none")  # slices of different widths, each with its own projection
    x = torch.randn(2, 20)
    tok = m.tokens(x)
    x2 = x.clone()
    x2[:, 12] += 1.0  # value 12 lies in the third slice (8 + 4 <= 12 < 18)
    changed = (m.tokens(x2) - tok).abs().amax(dim=(0, 2)) > 1e-6
    assert tok.shape == (2, 4, 8) and changed.tolist() == [False, False, True, False]
    with pytest.raises(ValueError, match="sizes"):
        _mixer(n_in=20, sizes=[8, 4, 6])  # they have to cover the input


def test_group_tokenizer_gives_every_feature_group_a_token():
    from kurec.pure.rank.transformer import split_sizes
    seq = {"seq": "din", "seq_src": "expo", "hist_len": 3, "seq_keep_mean": True}
    m, d = _ranker(mx_tokenizer="group", mx_mix="none", expo_head=True, **seq)
    want = split_sizes(m.group_sizes, m.cfg["xf_group_max"])
    assert m.xf.T == len(want) and m.group_sizes[-2:] == [1, 1]  # the mean-pooled and the DIN vector: a token each
    out = m(d.pairs(t(0, 1, 0), t(0, 1, 2), T0 + 20), d)
    assert out.shape == (3, 4) and torch.isfinite(out).all()
    with pytest.raises(ValueError, match="mx_tokenizer"):
        _ranker(mx_tokenizer="field")
