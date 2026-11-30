import copy

import numpy as np
import pytest
import torch

from kurec.pure.rank.data import DAY_MS
from kurec.pure.rank.model import DEFAULTS, Ranker
from kurec.pure.rank.train import predict, train
from kurec.pure.rank.transformer import Encoder, Tokenizer, split_sizes, unified_allow
from test_pure_rank_data import T0, _data, t

SEQ = {"seq_src": "expo", "seq_side": ["tag", "gap", "fb"], "hist_len": 3}
SMALL = {"dim": 4, "bottom": [8], "tower": [4], "tf_dim": 8, "tf_heads": 2, "xf_dim": 8, "xf_heads": 2, "n_cross": 1}
LATE = T0 + 3 * DAY_MS  # user 0 has three standard exposures before it, user 1 has one


def _ranker(**kw):
    torch.manual_seed(0)
    d = _data()
    m = Ranker({**DEFAULTS, **SMALL, **SEQ, **kw}, d)
    for e in list(m.side.values()) + [m.iid]:  # the default 0.01 init would hide differences below the tolerances
        torch.nn.init.normal_(e.weight, std=1.0)
    return m.eval(), d


def test_encoder_ignores_padded_keys_and_survives_rows_without_any():
    torch.manual_seed(0)
    enc = Encoder(8, layers=2, heads=2, ff=2, dropout=0.0).eval()
    x = torch.randn(2, 3, 8)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    out = enc(x, mask[:, None, :])
    assert out.shape == (2, 3, 8) and torch.isfinite(out).all()
    x2 = x.clone()
    x2[0, 2] = 9.0  # a padded position
    assert torch.allclose(enc(x2, mask[:, None, :])[0, :2], out[0, :2], atol=1e-6)
    wider = torch.cat([x, torch.randn(2, 2, 8)], 1)
    wmask = torch.cat([mask, torch.zeros(2, 2, dtype=torch.bool)], 1)
    assert torch.allclose(enc(wider, wmask[:, None, :])[0, :2], out[0, :2], atol=1e-6)
    with pytest.raises(ValueError):
        Encoder(6, layers=1, heads=4, ff=2, dropout=0.0)


def test_attention_weights_match_the_forward_pass():
    torch.manual_seed(0)
    enc = Encoder(8, layers=2, heads=2, ff=2, dropout=0.0).eval()
    x = torch.randn(2, 4, 8)
    mask = torch.tensor([[True, True, True, False], [True, False, False, False]])
    w = enc.attention(x, mask[:, None, :])  # one [B, heads, L, L] tensor per layer
    assert len(w) == 2 and w[0].shape == (2, 2, 4, 4)
    assert torch.allclose(w[1].sum(-1), torch.ones(2, 2, 4), atol=1e-6)
    assert float(w[1][0, :, :3, 3].abs().max()) == 0.0  # a padded key gets no weight from the other tokens
    block = enc.blocks[0]
    q, k, v = block.qkv_heads(x)
    allow = mask[:, None, :] | torch.eye(4, dtype=torch.bool)
    want = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allow[:, None])
    assert torch.allclose(w[0] @ v, want, atol=1e-6)


def test_candidate_attention_of_the_sequence_transformer():
    m, d = _ranker(seq="tf", tf_mode="target", tf_layers=2)
    b = d.pairs(t(0, 1), t(1, 0), LATE)  # user 0 has 3 events, user 1 has 1
    h, mask = m.sequence("tf", b, d, None)
    w = m.att["tf"].candidate_attention(h, m.token(b["i"], d), mask)  # [B, layers, heads, 1 + n]: candidate first
    assert w.shape == (2, 2, 2, 1 + SEQ["hist_len"]) and torch.allclose(w.sum(-1), torch.ones(2, 2, 2), atol=1e-6)
    assert float(w[1, :, :, 2:].abs().max()) == 0.0 and float(w[0, :, :, 1:].min()) > 0.0


def test_unified_allow_masks():
    mask = torch.tensor([[True, True, False]])  # events most recent first; the oldest slot is padding
    full = unified_allow(mask, n_ns=2, causal=False)
    assert full.shape == (1, 1, 5) and full[0, 0].tolist() == [True, True, False, True, True]
    c = unified_allow(mask, n_ns=2, causal=True)[0]
    # an event sees itself and older valid events only; no feature token
    assert c[0].tolist() == [True, True, False, False, False]
    assert c[1].tolist() == [False, True, False, False, False]
    # feature tokens see the valid events and every feature token
    assert c[3].tolist() == [True, True, False, True, True] and c[4].tolist() == c[3].tolist()


def test_tokenizer_field_and_group():
    assert split_sizes([25, 10, 1, 3], cap=8) == [7, 6, 6, 6, 5, 5, 1, 3]
    e = torch.randn(2, 6, 4)
    f = Tokenizer([4, 2], dim=4, d_model=8, kind="field", cap=8)
    g = Tokenizer([4, 2], dim=4, d_model=8, kind="group", cap=3)
    assert f(e).shape == (2, 6, 8) and f.n_tokens == 6
    assert g(e).shape == (2, 3, 8) and g.n_tokens == 3  # 4 fields split into 2 + 2, then the group of 2
    e2 = e.clone()
    e2[:, 5] += 1.0  # the last field belongs to the last group token only
    assert torch.allclose(g(e2)[:, :2], g(e)[:, :2]) and not torch.allclose(g(e2)[:, 2], g(e)[:, 2])
    with pytest.raises(ValueError):
        Tokenizer([4, 2], 4, 8, "nope", 8)


@pytest.mark.parametrize("mode", ["target", "din", "early"])
def test_sequence_transformer_reads_the_candidate_and_ignores_padding(mode):
    m, d = _ranker(seq="tf", tf_mode=mode, tf_pos=False, seq_keep_mean=True)
    assert m.seq_parts == ["mean", "tf"] and m.n_fields == Ranker({**DEFAULTS, **SMALL, **SEQ}, d).n_fields + 1
    f = m.fields(d.pairs(t(0, 0), t(1, 0), LATE), d)
    assert torch.isfinite(f).all() and not torch.allclose(f[0, -1], f[1, -1])  # same user and history, other candidate
    longer = Ranker({**m.cfg, "hist_len": 7}, d).eval()
    longer.load_state_dict(copy.deepcopy(m.state_dict()))
    b = d.pairs(t(0, 1), t(2, 2), LATE)
    assert torch.allclose(longer.fields(b, d), m.fields(b, d), atol=1e-5)
    empty = m(d.pairs(t(0, 1), t(2, 0), T0), d)  # nothing before T0
    assert empty.shape == (2, 3) and torch.isfinite(empty).all()


@pytest.mark.parametrize("layers", [0, 1])
def test_pool_mode_summarises_the_events_without_looking_at_the_candidate(layers):
    m, d = _ranker(seq="tf", tf_mode="pool", tf_layers=layers, tf_pos=False)
    f = m.fields(d.pairs(t(0, 0), t(1, 0), LATE), d)
    assert torch.isfinite(f).all() and torch.allclose(f[0, -1], f[1, -1], atol=1e-6)  # same user, other candidate
    other = m.fields(d.pairs(t(0, 1), t(1, 1), LATE), d)
    assert not torch.allclose(other[0, -1], other[1, -1], atol=1e-6)  # another user's events: another summary
    with torch.no_grad():  # the feedback of the events is in the summary
        m.side["fb"].weight.copy_(torch.randn_like(m.side["fb"].weight))
    assert not torch.allclose(m.fields(d.pairs(t(0), t(1), LATE), d)[0, -1], f[0, -1], atol=1e-6)
    longer = Ranker({**m.cfg, "hist_len": 7}, d).eval()
    longer.load_state_dict(copy.deepcopy(m.state_dict()))
    b = d.pairs(t(0, 1), t(2, 2), LATE)
    assert torch.allclose(longer.fields(b, d), m.fields(b, d), atol=1e-5)
    assert torch.isfinite(m(d.pairs(t(0, 1), t(2, 0), T0), d)).all()  # no history


def test_isolated_early_fusion_is_a_mean_of_per_event_functions_of_event_and_candidate():
    from kurec.pure.rank.transformer import SeqTransformer
    torch.manual_seed(0)
    h, q, mask = torch.randn(1, 3, 4), torch.randn(1, 4), torch.ones(1, 3, dtype=torch.bool)
    for isolate in (True, False):
        st = SeqTransformer(4, 3, "early", 8, 1, 2, 2, 0.0, pos=False, isolate=isolate).eval()
        whole = st(h, q, mask)
        parts = torch.stack([st(h[:, j:j + 1], q, mask[:, :1]) for j in range(3)]).mean(0)
        assert torch.allclose(whole, parts, atol=1e-5) == isolate  # with attention the events mix; isolated they do not
    m, d = _ranker(seq="tf", tf_mode="early", tf_isolate=True)
    f = m.fields(d.pairs(t(0, 0), t(1, 0), LATE), d)
    assert torch.isfinite(f).all() and not torch.allclose(f[0, -1], f[1, -1])  # still reads the candidate


def test_sequence_transformer_reads_the_events_and_their_order():
    m, d = _ranker(seq="tf", tf_mode="target", tf_pos=True)
    assert m.seq_parts == ["tf"]
    b = d.pairs(t(0), t(1), LATE)
    f = m.fields(b, d)[0, -1]
    with torch.no_grad():
        keep = m.side["fb"].weight.clone()
        m.side["fb"].weight.zero_()
        assert not torch.allclose(m.fields(b, d)[0, -1], f)  # the feedback of the events reaches the output
        m.side["fb"].weight.copy_(keep)
        # position of the most recent event (not a constant shift: the layer norm in front of the attention removes that)
        m.att["tf"].pos.weight[1].add_(torch.arange(8.0))
        assert not torch.allclose(m.fields(b, d)[0, -1], f)
    out = m(b, d)
    m.train()
    m(b, d).sum().backward()
    assert out.shape == (1, 3) and all(p.grad is not None for p in m.att["tf"].parameters())


@pytest.mark.parametrize("tokens,mode", [("field", "stacked"), ("field", "parallel"), ("group", "stacked")])
def test_field_transformer_gives_one_logit_per_task_and_trains(tokens, mode):
    m, d = _ranker(cross="tf", xf_tokens=tokens, cross_mode=mode, expo_head=True, seq_side=[])  # mean-pooled history
    m.train()
    out = m(d.pairs(t(0, 1, 0), t(0, 1, 2), LATE), d)
    assert out.shape == (3, 4) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


@pytest.mark.parametrize("mask", ["causal", "full"])
def test_unified_stack_uses_events_and_candidate(mask):
    m, d = _ranker(cross="uni", uni_mask=mask, tf_pos=True)
    b = d.pairs(t(0, 0, 1), t(1, 0, 2), LATE)
    out = m(b, d)
    assert out.shape == (3, 3) and torch.isfinite(out).all() and not torch.allclose(out[0], out[1])
    with torch.no_grad():  # the events reach the logits
        keep = m.side["fb"].weight.clone()
        m.side["fb"].weight.zero_()
        assert not torch.allclose(m(b, d), out)
        m.side["fb"].weight.copy_(keep)
    longer = Ranker({**m.cfg, "hist_len": 7, "tf_pos": False}, d).eval()
    short = Ranker({**m.cfg, "tf_pos": False}, d).eval()
    longer.load_state_dict(copy.deepcopy(short.state_dict()))
    assert torch.allclose(longer(b, d), short(b, d), atol=1e-5)  # padding is not attended to
    assert torch.isfinite(m(d.pairs(t(0, 1), t(2, 0), T0), d)).all()  # no history
    m.train()
    m(b, d).sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_causal_event_states_do_not_depend_on_the_candidate():
    m, d = _ranker(cross="uni", uni_mask="causal")
    full, _ = _ranker(cross="uni", uni_mask="full")
    b = d.pairs(t(0, 0), t(1, 0), LATE)  # same user and time, two candidates
    s = m.uni_states(b, d)
    n = SEQ["hist_len"]
    assert s.shape[1] > n and torch.allclose(s[0, :n], s[1, :n], atol=1e-6) and not torch.allclose(s[0, n:], s[1, n:])
    s = full.uni_states(b, d)
    assert not torch.allclose(s[0, :n], s[1, :n], atol=1e-6)


def test_event_tokens_can_carry_the_play_ratio_and_the_event_tab():
    m, d = _ranker(seq="tf", tf_mode="target", seq_side=["tag", "gap", "fb", "play", "etab"])
    b = d.pairs(t(0), t(1), LATE)
    f = m.fields(b, d)[0, -1]
    for k in ("play", "etab"):
        with torch.no_grad():
            keep = m.side[k].weight.clone()
            m.side[k].weight.copy_(torch.randn_like(keep))
            assert not torch.allclose(m.fields(b, d)[0, -1], f)
            m.side[k].weight.copy_(keep)
    din, _ = _ranker(seq="din", sim="tag", sim_k=3, seq_side=["fb", "play", "etab"])
    out = din(d.pairs(t(0, 1), t(1, 2), LATE), d)
    assert out.shape == (2, 3) and torch.isfinite(out).all()
    with pytest.raises(ValueError):
        _ranker(seq_side=["nope"])


def test_unified_needs_the_history_group():
    with pytest.raises(ValueError):
        _ranker(cross="uni", feats=["user", "item", "iid"])
    with pytest.raises(ValueError):
        _ranker(seq="tf", tf_mode="nope")
    with pytest.raises(ValueError):  # the tag sequence depends on the candidate: not a sequence of the stack's event side
        _ranker(cross="uni", seq_src="tag")


def test_train_with_transformer_parts_warmup_and_small_eval_batches():
    d = _data()

    class Ev:
        def evaluate(self, model):
            return {"sel": float(predict(model, d, d.rows["valid_std"]).mean())}

    cfg = {**SMALL, **SEQ, "seq": "tf", "cross": "uni", "epochs": 2, "batch": 2, "evals_per_epoch": 1, "patience": 5,
           "expo_head": True, "neg_ratio": 1.0, "warmup": 3, "clip": 1.0, "eval_batch": 2}
    model, best, hist = train(cfg, d, Ev(), log=lambda *_: None)
    assert len(hist) == 2 and np.isfinite(best["train_loss"])
    p = predict(model, d, d.rows["train"])
    assert p.shape == (4, 3) and np.all((p > 0) & (p < 1))
    assert np.allclose(p, predict(model, d, d.rows["train"], batch=4), atol=1e-6)


def test_train_frac_trains_on_a_fixed_subset_of_the_rows():
    d = _data()
    seen = []

    class Spy(Ranker):
        def forward(self, b, data):
            if self.training:
                seen.append(sorted(zip(b["u"].tolist(), b["i"].tolist(), b["t"].tolist())))
            return super().forward(b, data)

    class Ev:
        def evaluate(self, model):
            return {"sel": 0.0}

    cfg = {**SMALL, "epochs": 3, "batch": 8, "evals_per_epoch": 1, "patience": 9, "train_frac": 0.5}
    train(cfg, d, Ev(), log=lambda *_: None, model_cls=Spy)
    assert len(seen) == 3 and len(seen[0]) == 2 and seen[0] == seen[1] == seen[2]  # 2 of the 4 rows, the same ones
    seen.clear()
    train({**cfg, "train_frac": 1.0}, d, Ev(), log=lambda *_: None, model_cls=Spy)
    assert len(seen[0]) == 4


def test_transformer_parts_are_off_by_default():
    m = Ranker({**DEFAULTS, "seq": "din", "seq_src": "expo", "seq_side": ["tag", "gap", "fb"], "seq_keep_mean": True,
                "expo_head": True}, _data())
    assert m.seq_parts == ["mean", "din"] and not hasattr(m, "xf")
    assert not any(isinstance(x, (Encoder, Tokenizer)) for x in m.modules())
