"""Public next-item benchmark: the causal sequence Transformer and its training loop (kurec/pure/nextitem/{model,train}.py)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.evaluate import evaluate, summarize
from kurec.pure.nextitem.model import DEFAULTS, NextItem, gap_bucket, time_buckets
from kurec.pure.nextitem.train import train

H = 3_600_000
T0 = 1_649_433_600_000  # 2022-04-09 00:00 Beijing time
SMALL = {"dim": 8, "layers": 2, "heads": 2, "max_len": 6, "dropout": 0.0}
ALL = {"rel_pos": True, "rel_time": True, "qtime": ["day", "hour", "dow", "slot", "gap"], "q_in": True, "q_out": "mlp",
       "tbias": ["day"], "events": ["is_click", "tab", "play"], "etime": ["day", "hour"]}


def _window(seed=0, b=3, w=6, n=(6, 4, 5)):
    g = torch.Generator().manual_seed(seed)
    n = torch.tensor(n)
    valid = torch.arange(w)[None, :] < n[:, None]
    item = torch.randint(1, 10, (b, w), generator=g) * valid
    time = (T0 + torch.cumsum(torch.randint(1, 30 * H, (b, w), generator=g), 1)) * valid
    out = {"n": n, "item": item, "time": time}
    for c, hi in [("is_click", 2), ("tab", 5), ("play_time_ms", 9000), ("duration_ms", 9000)]:
        out[c] = torch.randint(0, hi, (b, w), generator=g) * valid
    return out


def _model(**kw):
    torch.manual_seed(0)
    return NextItem({**DEFAULTS, **SMALL, **kw}, n_items=9, t_min=T0, t_max=T0 + 30 * 24 * H).eval()


def test_time_buckets_are_beijing_calendar_units():
    t = torch.tensor([T0, T0 + 23 * H, T0 + 24 * H + 5 * H + 1, T0 + 9 * 24 * H])
    b = time_buckets(t, T0, slot_hours=6)
    assert b["day"].tolist() == [0, 0, 1, 9]
    assert b["hour"].tolist() == [0, 23, 5, 0]
    assert b["slot"].tolist() == [0, 3, 4, 36]
    assert b["dow"].tolist() == [5, 5, 6, 0]  # 2022-04-09 was a Saturday (Monday = 0)


def test_gap_bucket_is_log2_of_seconds():
    g = gap_bucket(torch.tensor([-5, 0, 999, 1000, 3000, 7000, 10**12]))
    assert g.tolist() == [0, 0, 0, 1, 2, 3, 23]


@pytest.mark.parametrize("kw", [{}, ALL])
def test_states_are_causal(kw):
    m, w = _model(**kw), _window()
    a = m.states(w)
    w2 = {k: v.clone() for k, v in w.items()}
    w2["item"][0, 3] = w["item"][0, 3] % 9 + 1
    b = m.states(w2)
    assert torch.allclose(a[0, :3], b[0, :3], atol=1e-6) and not torch.allclose(a[0, 3], b[0, 3], atol=1e-6)
    assert torch.allclose(a[1:], b[1:], atol=1e-6)


def test_request_time_of_the_next_row_conditions_the_state():
    m, w = _model(**ALL), _window()
    a = m.states(w)
    w2 = {k: v.clone() for k, v in w.items()}
    w2["time"][0, 3] += 2 * 24 * H  # the request time of position 2, the event time of position 3
    b = m.states(w2)
    assert torch.allclose(a[0, :2], b[0, :2], atol=1e-6) and not torch.allclose(a[0, 2], b[0, 2], atol=1e-6)


def test_without_time_inputs_the_state_ignores_timestamps():
    m, w = _model(), _window()
    w2 = {k: v.clone() for k, v in w.items()}
    w2["time"][:, 1:] += 5 * 24 * H
    assert torch.allclose(m.states(w), m.states(w2), atol=1e-6)


@pytest.mark.parametrize("kw", [{}, ALL])
def test_padding_does_not_change_a_row(kw):
    m, w = _model(**kw), _window()
    alone = {k: (v[1:2] if k == "n" else v[1:2, :4]) for k, v in w.items()}
    assert torch.allclose(m.states(w)[1, :3], m.states(alone)[0], atol=1e-5)


@pytest.mark.parametrize("kw", [{}, ALL, {"out_norm": True}])
def test_score_is_the_logit_row_of_the_last_history_position(kw):
    m, w = _model(**kw), _window()
    s = m.score(w)
    assert s.shape == (3, 10)
    full = m.logits(m.states(w), w)  # [B, W - 1, N + 1]
    for b, n in enumerate(w["n"].tolist()):
        assert torch.allclose(s[b], full[b, n - 2], atol=1e-5)


def test_time_bias_table_shifts_the_scores_of_its_day():
    m, w = _model(tbias=["day"]), _window()
    a = m.score(w)
    day = time_buckets(w["time"][0, 5], T0, m.cfg["slot_hours"])["day"]
    with torch.no_grad():
        m.tbias["day"].weight[day, 4] += 3.0
    b = m.score(w)
    assert torch.allclose(b[0, 4] - a[0, 4], torch.tensor(3.0), atol=1e-5)
    assert torch.allclose(a[0, :4], b[0, :4], atol=1e-6)


@pytest.mark.parametrize("kw", [{"loss": "full"}, {"loss": "sampled", "n_neg": 4, "out_norm": True}, {"loss": "full", "hist_mask": True},
                                {"loss": "full", **ALL, "label_smoothing": 0.1}])
def test_loss_is_finite_and_reaches_the_item_embeddings(kw):
    m, w = _model(**kw), _window()
    m.train()
    loss = m.loss(w)
    loss.backward()
    assert torch.isfinite(loss) and m.item_emb.weight.grad.abs().sum() > 0


def test_full_loss_is_the_mean_cross_entropy_over_valid_positions():
    m, w = _model(), _window()
    logits = m.logits(m.states(w), w)
    logits[..., 0] = float("-inf")
    tot, cnt = 0.0, 0
    for b, n in enumerate(w["n"].tolist()):
        for i in range(n - 1):
            tot += float(torch.nn.functional.cross_entropy(logits[b, i][None], w["item"][b, i + 1][None]))
            cnt += 1
    assert abs(float(m.loss(w)) - tot / cnt) < 1e-4


def test_history_mask_skips_repeated_targets_and_removes_seen_items():
    m, w = _model(hist_mask=True), _window()
    w["item"][0] = torch.tensor([1, 2, 1, 3, 4, 5])  # the target at position 1 -> item 1 is already in the history
    logits = m.logits(m.states(w), w)
    logits[..., 0] = float("-inf")
    tot, cnt = 0.0, 0
    for b, n in enumerate(w["n"].tolist()):
        for i in range(n - 1):
            seen = w["item"][b, : i + 1]
            if w["item"][b, i + 1] in seen:
                continue
            row = logits[b, i].clone()
            row[seen] = float("-inf")
            tot += float(torch.nn.functional.cross_entropy(row[None], w["item"][b, i + 1][None]))
            cnt += 1
    assert abs(float(m.loss(w)) - tot / cnt) < 1e-4


def _cycle_data(users=40, n=12, items=9):
    """Every user walks the same cycle of items from a random start, so the next item is a function of the last one."""
    rng = np.random.default_rng(0)
    start = rng.integers(0, items, users)
    item = ((start[:, None] + np.arange(n)[None, :]) % items + 1).reshape(-1)
    time = (T0 + np.arange(users * n) * 1000).reshape(-1)
    return SeqData({"user": np.arange(users), "offset": np.arange(users + 1) * n, "video": np.arange(items),
                    "item": item.astype(np.int32), "time": time.astype(np.int64)})


def test_training_learns_a_deterministic_next_item():
    d = _cycle_data()
    cfg = {**DEFAULTS, **SMALL, "epochs": 60, "batch": 20, "lr": 0.01, "eval_every": 20, "patience": 0, "amp": False, "seed": 0}
    model, hist = train(cfg, d, drop=1, eval_drop=0, device="cpu")
    assert [h["epoch"] for h in hist] == [20, 40, 60]
    # the target of a 12-step walk over 9 items was visited 9 steps earlier and the window of 6 no longer holds it
    assert (evaluate(model, d, drop=0) == 1).all()
    assert hist[-1]["ndcg@10"] == 1.0 and summarize(evaluate(model, d, drop=0))["mrr"] == 1.0


def test_training_stops_after_patience_evaluations_without_gain():
    d = _cycle_data()
    cfg = {**DEFAULTS, **SMALL, "epochs": 400, "batch": 20, "lr": 0.01, "eval_every": 10, "patience": 2, "amp": False, "seed": 0}
    _, hist = train(cfg, d, drop=1, eval_drop=0, device="cpu")
    assert hist[-1]["epoch"] < 400
    best = max(range(len(hist)), key=lambda k: hist[k]["ndcg@10"])
    assert len(hist) - 1 - best == 2


ROPE = [{"rope": ["time"], "pos": "none"}, {"rope": ["pos"], "pos": "none"}, {"rope": ["pos", "time"], "pos": "none", "heads": 1},
        {"rope": ["pos", "time"], "rel_pos": True, "rel_time": True}]


@pytest.mark.parametrize("kw", ROPE)
def test_rotary_states_are_causal_and_ignore_padding(kw):
    m, w = _model(**kw), _window()
    a = m.states(w)
    w2 = {k: v.clone() for k, v in w.items()}
    w2["item"][0, 3] = w["item"][0, 3] % 9 + 1
    b = m.states(w2)
    assert torch.allclose(a[0, :3], b[0, :3], atol=1e-5) and not torch.allclose(a[0, 3], b[0, 3], atol=1e-5)
    alone = {k: (v[1:2] if k == "n" else v[1:2, :4]) for k, v in w.items()}
    assert torch.allclose(a[1, :3], m.states(alone)[0], atol=1e-4)


def test_time_rotary_reads_the_request_time_and_only_time_differences():
    m, w = _model(rope=["time"], pos="none"), _window()
    a = m.states(w)
    w2 = {k: v.clone() for k, v in w.items()}
    w2["time"][0, 3] += 2 * 24 * H  # the request time of position 2
    b = m.states(w2)
    assert torch.allclose(a[0, :2], b[0, :2], atol=1e-5) and not torch.allclose(a[0, 2], b[0, 2], atol=1e-5)
    w3 = {k: v.clone() for k, v in w.items()}
    w3["time"] = w["time"] + 3 * 24 * H * (w["time"] > 0)  # the whole history three days later
    c = m.states(w3)
    for row, n in enumerate(w["n"].tolist()):  # positions after the history are padding and may differ
        assert torch.allclose(a[row, : n - 1], c[row, : n - 1], atol=1e-4)


def test_position_rotary_does_not_read_timestamps():
    m, w = _model(rope=["pos"], pos="none"), _window()
    w2 = {k: v.clone() for k, v in w.items()}
    w2["time"][:, 1:] += 5 * 24 * H
    assert torch.allclose(m.states(w), m.states(w2), atol=1e-6)


def test_rotation_keeps_norms_and_depends_on_the_angle_difference():
    from kurec.pure.nextitem.model import rotate
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    ang = lambda a: (torch.full((1, 1, 1, 4), a).cos(), torch.full((1, 1, 1, 4), a).sin())  # noqa: E731
    assert torch.allclose(rotate(q, *ang(0.7)).norm(), q.norm(), atol=1e-6)
    d1 = (rotate(q, *ang(1.3)) * rotate(k, *ang(0.5))).sum()
    d2 = (rotate(q, *ang(2.3)) * rotate(k, *ang(1.5))).sum()
    assert torch.allclose(d1, d2, atol=1e-5) and not torch.allclose(d1, (q * k).sum(), atol=1e-3)


@pytest.mark.parametrize("kw", [{"w_last": 3.0}, {"w_day": 2.0}, {"w_last": 1.5, "w_day": 0.5}])
def test_loss_weights_the_last_target_and_later_days(kw):
    m, w = _model(**kw), _window()
    logits = m.logits(m.states(w), w)
    logits[..., 0] = float("-inf")
    day = time_buckets(w["time"], T0, m.cfg["slot_hours"])["day"]
    tot, den = 0.0, 0.0
    for b, n in enumerate(w["n"].tolist()):
        for i in range(n - 1):
            wt = (1 + kw.get("w_last", 0.0) * (i == n - 2)) * (1 + kw.get("w_day", 0.0) * float(day[b, i + 1]) / (m.sizes["day"] - 1))
            tot += wt * float(torch.nn.functional.cross_entropy(logits[b, i][None], w["item"][b, i + 1][None]))
            den += wt
    assert abs(float(m.loss(w)) - tot / den) < 1e-4


def test_user_id_embedding_conditions_every_position():
    torch.manual_seed(0)
    m = NextItem({**DEFAULTS, **SMALL, "uid": True}, n_items=9, t_min=T0, t_max=T0 + 30 * 24 * H, n_users=5).eval()
    w = {**_window(), "user": torch.tensor([0, 1, 2])}
    a = m.states(w)
    b = m.states({**w, "user": torch.tensor([4, 1, 2])})
    assert not torch.allclose(a[0], b[0], atol=1e-6) and torch.allclose(a[1:], b[1:], atol=1e-6)
    assert m.score(w).shape == (3, 10)


def test_score_never_reads_the_feedback_or_the_item_of_the_target_row():
    """The target row may only contribute its request context: its time and, when asked for, its tab."""
    kw = {**ALL, "qtime": ALL["qtime"] + ["tab"], "events": BINARY_AND_MORE, "rope": ["pos", "time"], "uid": False}
    m, w = _model(**kw), _window()
    for c in ("long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate"):
        w[c] = (w["is_click"] + 1) % 2 * (w["item"] > 0)
    a = m.score(w)
    rows, last = torch.arange(3), w["n"] - 1
    w2 = {k: v.clone() for k, v in w.items()}
    w2["item"][rows, last] = w["item"][rows, last] % 9 + 1
    for c in ("is_click", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate"):
        w2[c][rows, last] = 1 - w[c][rows, last]
    w2["play_time_ms"][rows, last] += 5000
    w2["duration_ms"][rows, last] += 7000
    assert torch.allclose(a, m.score(w2), atol=1e-5)
    w3 = {k: v.clone() for k, v in w.items()}
    w3["tab"][rows, last] = (w["tab"][rows, last] + 1) % 5
    assert not torch.allclose(a, m.score(w3), atol=1e-5)


BINARY_AND_MORE = ["is_click", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate", "tab", "play"]


def test_optimizer_takes_beta2_from_the_config():
    from kurec.pure.nextitem.train import make_optimizer

    assert DEFAULTS["beta2"] == 0.999  # torch's default, what every earlier run used
    opt = make_optimizer({**DEFAULTS, "beta2": 0.98, "lr": 0.002, "wd": 0.1}, _model())  # 0.98: the public trainer
    assert opt.defaults["betas"] == (0.9, 0.98)
    assert (opt.defaults["lr"], opt.defaults["weight_decay"]) == (0.002, 0.1)


def test_accumulating_two_batches_is_one_step_on_a_batch_of_twice_the_size():
    # what data-parallel training on k devices does: one optimizer step from the mean gradient of k local batches
    d = _cycle_data()
    assert d.n_users % 20 == 0  # equal-length sequences in full batches: the mean of two batch means is the big-batch mean
    cfg = {**DEFAULTS, **SMALL, "epochs": 1, "lr": 0.01, "eval_every": 99, "patience": 0, "amp": False, "seed": 0}
    two, _ = train({**cfg, "batch": 10, "accum": 2}, d, drop=1, device="cpu")
    big, _ = train({**cfg, "batch": 20, "accum": 1}, d, drop=1, device="cpu")
    small, _ = train({**cfg, "batch": 10, "accum": 1}, d, drop=1, device="cpu")

    def gap(a, b):
        return max(float((p - q).abs().max()) for p, q in zip(a.parameters(), b.parameters()))

    # not bit-identical: Adam divides by the gradient size, so rounding shows on weights whose gradient is almost zero
    assert gap(two, big) < 1e-3
    assert gap(two, small) > 20 * gap(two, big)


def test_out_mlp_scores_the_items_with_the_state_refined_by_a_residual_mlp():
    m, w = _model(out_mlp=True, hist_mask=True), _window()
    assert _model().out_head is None
    h = m.states(w)
    z = h + m.out_head(h)  # the query of the flat softmax: the head the levels of the generative model have
    assert not torch.allclose(z, h, atol=1e-3)
    rows, last = torch.arange(3), w["n"] - 2
    assert torch.allclose(m.score(w), z[rows, last] @ m.item_emb.weight.T, atol=1e-5)
    tot, cnt = 0.0, 0
    for b, n in enumerate(w["n"].tolist()):
        for i in range(n - 1):
            y, seen = int(w["item"][b, i + 1]), w["item"][b, :i + 1].tolist()
            if y in seen:
                continue
            logit = z[b, i] @ m.item_emb.weight.T
            logit[[0] + seen] = float("-inf")
            tot += float(torch.nn.functional.cross_entropy(logit[None], torch.tensor([y])))
            cnt += 1
    assert abs(float(m.loss(w)) - tot / cnt) < 1e-4


def test_out_aux_adds_the_loss_of_the_raw_state_as_a_second_query():
    w = _window()
    m = _model(out_mlp=True, out_aux=0.5, hist_mask=True)
    both = m.loss(w)
    m.cfg = {**m.cfg, "out_aux": 0.0}
    refined = m.loss(w)
    m.out_head = None
    raw = m.loss(w)
    assert not torch.allclose(refined, raw)
    assert torch.allclose(both, refined + 0.5 * raw, atol=1e-6)


def _snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _ema_run(keep_best):
    """Three epochs of one step each with cfg ema; the raw weights before training and after every epoch."""
    d = _cycle_data()
    cfg = {**DEFAULTS, **SMALL, "epochs": 3, "batch": 40, "lr": 0.01, "eval_every": 1, "patience": 0, "amp": False, "seed": 0,
           "ema": 0.5}
    raw = []

    def make(*a):
        m = NextItem(*a)
        raw.append(_snapshot(m))
        return m

    model, hist = train(cfg, d, drop=1, eval_drop=0, device="cpu", model_fn=make, keep_best=keep_best,
                        on_epoch=lambda m, e: raw.append(_snapshot(m)))
    avg, cur = [], raw[0]
    for step, new in enumerate(raw[1:]):
        k = min(0.5, (1 + step) / (10 + step))
        cur = {n: k * cur[n] + (1 - k) * new[n] for n in cur}
        avg.append(cur)
    return model, hist, raw, avg, d


def test_ema_returns_the_running_average_of_the_weights_and_evaluates_it():
    model, hist, raw, avg, d = _ema_run(keep_best=False)
    for n, p in model.named_parameters():
        assert torch.allclose(p, avg[-1][n], atol=1e-6), n
    assert not torch.allclose(model.item_emb.weight, raw[-1]["item_emb.weight"], atol=1e-6)
    assert hist[-1]["mrr"] == summarize(evaluate(model, d, drop=0))["mrr"]


def test_ema_with_keep_best_returns_the_average_of_the_best_evaluated_epoch():
    model, hist, _, avg, _ = _ema_run(keep_best=True)
    best = max(range(len(hist)), key=lambda k: hist[k]["ndcg@10"])
    for n, p in model.named_parameters():
        assert torch.allclose(p, avg[best][n], atol=1e-6), n


def test_score_can_read_the_raw_state_instead_of_the_refined_query():
    w = _window()
    m = _model(out_mlp=True, out_aux=1.0, tbias=["day"])
    raw = m.score(w, raw=True)
    assert not torch.allclose(raw, m.score(w))
    m.out_head = None
    assert torch.allclose(raw, m.score(w), atol=1e-6)


def _mix_logp(m, u, bias, seen):
    """log of the mixture of cfg out_mix softmaxes for one state u [D]: bias [N + 1] is added to every component, the
    items of `seen` and item 0 are not candidates."""
    comps = []
    for head in m.mix_head:
        s = (u + head(u)) @ m.item_table().T + bias
        s[0] = float("-inf")
        s[seen] = float("-inf")
        comps.append(F.log_softmax(s, -1))
    return (torch.stack(comps) + F.log_softmax(m.mix_gate(u), -1)[:, None]).logsumexp(0)


def test_out_mix_scores_by_the_log_of_a_mixture_of_softmaxes_over_the_unseen_items():
    w = _window()
    m = _model(out_mix=3, hist_mask=True, tbias=["day"])
    assert len(m.mix_head) == 3 and m.mix_gate.out_features == 3
    rows, last = torch.arange(3), w["n"] - 2
    u = m.states(w)[rows, last]
    day = m._request(w, ["day"])["day"][rows, last]
    s = m.score(w)
    for b in range(3):
        want = _mix_logp(m, u[b], m.tbias["day"].weight[day[b]], w["item"][b, :int(w["n"][b]) - 1])
        live = torch.isfinite(want)
        assert torch.equal(torch.isfinite(s[b]), live) and torch.allclose(s[b][live], want[live], atol=1e-5)
        assert float(s[b][live].exp().sum()) == pytest.approx(1.0, abs=1e-5)


def test_out_mix_loss_is_the_mean_negative_log_mixture_probability_of_the_unseen_targets():
    w = _window()
    m = _model(out_mix=2, hist_mask=True)
    h = m.states(w)
    nll = []
    for b in range(3):
        for i in range(int(w["n"][b]) - 1):
            y, seen = int(w["item"][b, i + 1]), w["item"][b, :i + 1]
            if y in seen.tolist():
                continue
            nll.append(-float(_mix_logp(m, h[b, i], torch.zeros(10), seen)[y]))
    assert float(m.loss(w)) == pytest.approx(sum(nll) / len(nll), rel=1e-5)
    m.train()
    m.loss(w).backward()
    assert all(float(p.grad.abs().sum()) > 0 for p in list(m.mix_head.parameters()) + list(m.mix_gate.parameters()))


def test_out_mix_needs_the_full_softmax_with_the_history_removed():
    with pytest.raises(ValueError, match="out_mix"):
        _model(out_mix=2, hist_mask=False)
    with pytest.raises(ValueError, match="out_mix"):
        _model(out_mix=2, hist_mask=True, loss="sampled")
