"""Language-model backbone over semantic-ID tokens (kurec/pure/genrec/lm.py): token layout, the next-item loss, beam
search that shares the history between the beams, LoRA and the text <-> ID alignment tasks."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from kurec.pure.genrec.lm import LoRALinear, SidLM, add_lora, chunks, train_lm
from kurec.pure.genrec.model import beam_ranks
from kurec.pure.genrec.sid import random_codes
from kurec.pure.nextitem.data import SeqData

N, K, L = 30, 4, 3
T0, H = 1_649_433_600_000, 3_600_000
PREFIX = [5, 9, 7]


def _backbone(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg).eval()


def _lm(seed=0, **kw):
    codes = random_codes(N, L, K, seed=0)
    m = SidLM(_backbone(seed), codes, K, torch.tensor(PREFIX), **kw).eval()
    with torch.no_grad():
        m.sid_emb.weight.mul_(30.0)  # make the scores of different items differ visibly
    return m, codes


def _window(seed=0, b=3, w=6, n=(6, 4, 5)):
    g = torch.Generator().manual_seed(seed)
    n = torch.tensor(n)
    item = torch.stack([torch.randperm(N, generator=g)[:w] + 1 for _ in range(b)])  # no repeats inside a window
    return {"n": n, "item": item * (torch.arange(w)[None, :] < n[:, None])}


def _brute_logp(m, codes, history: list[int], item: int) -> float:
    """log p(item | history) by an ordinary forward pass over prefix + history + the item's own tokens."""
    seq = history + [item]
    tok = torch.tensor([[lv * K + int(codes[i - 1, lv]) for i in seq for lv in range(L)]])
    emb = torch.cat([m.backbone.get_input_embeddings()(torch.tensor([PREFIX])), m.sid_emb(tok)], 1)
    h = m.backbone.model(inputs_embeds=emb).last_hidden_state[0]
    first = len(PREFIX) + len(history) * L  # index of the item's first token
    node, total = 0, 0.0
    for lv in range(L):
        logit = h[first + lv - 1] @ m.sid_emb.weight[lv * K:(lv + 1) * K].T
        logit = logit.masked_fill(~m.allowed[lv][node], float("-inf"))
        c = int(codes[item - 1, lv])
        total += float(F.log_softmax(logit, -1)[c])
        node = int(m.child[lv][node, c])
    return total


def test_tokens_are_level_offset_codes_in_item_order():
    m, codes = _lm()
    tok = m.tokens(torch.tensor([[3, 7, 0]]))
    assert tok.shape == (1, 3 * L)
    assert tok[0, :L].tolist() == [lv * K + int(codes[2, lv]) for lv in range(L)]
    assert tok[0, L:2 * L].tolist() == [lv * K + int(codes[6, lv]) for lv in range(L)]


def test_full_width_beam_matches_brute_force_scores_of_every_item():
    m, codes = _lm()
    w = _window()
    items, scores = m.beam(w, width=K ** L)
    assert items.shape == (3, N)
    for b in range(3):
        hist = w["item"][b, :int(w["n"][b]) - 1].tolist()
        want = torch.tensor([_brute_logp(m, codes, hist, i) for i in range(1, N + 1)])
        assert torch.allclose(scores[b], want[items[b] - 1], atol=1e-4)
        assert bool((scores[b, :-1] >= scores[b, 1:] - 1e-6).all())
        assert sorted(items[b].tolist()) == list(range(1, N + 1))
        assert float(scores[b].exp().sum()) == pytest.approx(1.0, abs=1e-4)


def test_narrow_beam_scores_are_exact_log_probabilities():
    m, codes = _lm()
    w = _window(seed=1)
    items, scores = m.beam(w, width=4)
    assert items.shape == (3, 4)
    for b in range(3):
        hist = w["item"][b, :int(w["n"][b]) - 1].tolist()
        for i, s in zip(items[b].tolist(), scores[b].tolist()):
            assert s == pytest.approx(_brute_logp(m, codes, hist, i), abs=1e-4)


def test_beam_of_a_row_does_not_depend_on_the_rest_of_the_batch():
    m, _ = _lm()
    w = _window()
    items, scores = m.beam(w, width=6)
    one = {"n": w["n"][1:2], "item": w["item"][1:2, :4]}
    i1, s1 = m.beam(one, width=6)
    assert torch.equal(items[1], i1[0]) and torch.allclose(scores[1], s1[0], atol=1e-5)


def test_loss_is_the_mean_negative_log_probability_of_every_next_item():
    m, codes = _lm()
    w = _window()
    want, count = 0.0, 0
    for b in range(3):
        row = w["item"][b, :int(w["n"][b])].tolist()
        for t in range(1, len(row)):
            want -= _brute_logp(m, codes, row[:t], row[t])
            count += 1
    assert float(m.loss(w)) == pytest.approx(want / count, rel=1e-4)


def test_loss_skips_targets_seen_earlier_in_the_window():
    m, codes = _lm()
    w = _window()
    w["item"][0, 4] = w["item"][0, 1]
    want, count = 0.0, 0
    for b in range(3):
        row = w["item"][b, :int(w["n"][b])].tolist()
        for t in range(1, len(row)):
            if row[t] in row[:t]:
                continue
            want -= _brute_logp(m, codes, row[:t], row[t])
            count += 1
    assert float(m.loss(w)) == pytest.approx(want / count, rel=1e-4)


def test_lora_starts_as_the_frozen_layer_and_trains_only_its_factors():
    torch.manual_seed(0)
    base = torch.nn.Linear(6, 4)
    lora = LoRALinear(base, r=2, alpha=4)
    x = torch.randn(5, 6)
    assert torch.allclose(lora(x), base(x))
    assert [n for n, p in lora.named_parameters() if p.requires_grad] == ["a", "b"]
    with torch.no_grad():
        lora.b.add_(1.0)
    assert not torch.allclose(lora(x), base(x))


def test_add_lora_wraps_the_named_projections_and_freezes_the_rest():
    bb = _backbone()
    n = add_lora(bb, r=2, alpha=4, targets=("q_proj", "v_proj"))
    assert n == 2 * 2  # two layers, two projections each
    trainable = [k for k, p in bb.named_parameters() if p.requires_grad]
    assert trainable and all(k.endswith(".a") or k.endswith(".b") for k in trainable)


def test_alignment_losses_are_finite_and_use_the_item_text():
    m, codes = _lm()
    text = {i: [10 + i % 7, 20 + i % 5, 30] for i in range(1, N + 1)}
    m.set_text(text, to_sid=[40, 41], to_text=[42], eos=1)
    items = torch.tensor([3, 8, 11])
    a, b = m.align_loss(items, "text2sid"), m.align_loss(items, "sid2text")
    assert torch.isfinite(a) and torch.isfinite(b) and float(a) > 0 and float(b) > 0
    # text -> ID: -log p(codes | text prompt), by an ordinary forward pass
    want = 0.0
    for i in items.tolist():
        ids = torch.tensor([text[i] + [40, 41]])
        tok = torch.tensor([[lv * K + int(codes[i - 1, lv]) for lv in range(L)]])
        emb = torch.cat([m.backbone.get_input_embeddings()(ids), m.sid_emb(tok)], 1)
        h = m.backbone.model(inputs_embeds=emb).last_hidden_state[0]
        node = 0
        for lv in range(L):
            logit = (h[ids.shape[1] + lv - 1] @ m.sid_emb.weight[lv * K:(lv + 1) * K].T).masked_fill(~m.allowed[lv][node], float("-inf"))
            c = int(codes[i - 1, lv])
            want -= float(F.log_softmax(logit, -1)[c]) / L
            node = int(m.child[lv][node, c])
    assert float(a) == pytest.approx(want / 3, rel=1e-4)


def test_chunks_cover_every_row_once_from_the_end_of_each_sequence():
    offset = torch.tensor([0, 7, 9, 20])
    start, end = chunks(offset, drop=1, max_items=4)
    spans = sorted(zip(start.tolist(), end.tolist()))
    # user 0 keeps rows 0..5 -> [2, 6) and [0, 2); the 2-row remainder still has one target
    assert (2, 6) in spans and (0, 2) in spans
    assert (7, 8) not in spans  # user 1 keeps one row: nothing to predict
    assert (15, 19) in spans and (11, 15) in spans and (9, 11) in spans
    assert all(e - s >= 2 for s, e in spans)


def test_training_a_small_language_model_learns_a_next_item_rule():
    rng = np.random.default_rng(0)
    users, length = 64, 8
    start = rng.integers(1, N + 1, users)
    item = ((start[:, None] - 1 + 3 * np.arange(length)[None, :]) % N + 1).reshape(-1)
    data = SeqData({"user": np.arange(users), "offset": np.arange(users + 1) * length, "video": np.arange(N),
                    "item": item.astype(np.int32), "time": (T0 + np.tile(np.arange(length) * H, users)).astype(np.int64)})
    codes = random_codes(N, L, K, seed=1)
    m = SidLM(_backbone(), codes, K, torch.tensor(PREFIX))
    cfg = {"epochs": 60, "tokens": 400, "lr": 3e-3, "max_items": 8, "width": 10, "eval_users": 64, "amp": False, "seed": 0,
           "eval_every": 60, "warmup": 10}
    hist = train_lm(cfg, m, data, drop=1, eval_drop=0, log=lambda s: None)
    assert hist[-1]["hr@10"] > 0.9
    assert hist[-1]["loss"] < 0.5 * hist[0]["loss"] if len(hist) > 1 else True


def test_code_embeddings_take_their_own_learning_rate_and_steps_are_logged():
    rng = np.random.default_rng(0)
    item = rng.integers(1, N + 1, 64 * 8)
    data = SeqData({"user": np.arange(64), "offset": np.arange(65) * 8, "video": np.arange(N), "item": item.astype(np.int32),
                    "time": (T0 + np.tile(np.arange(8) * H, 64)).astype(np.int64)})
    m = SidLM(_backbone(), random_codes(N, L, K, seed=1), K, torch.tensor(PREFIX))
    emb0 = m.sid_emb.weight.detach().clone()
    body0 = m.backbone.model.layers[0].mlp.up_proj.weight.detach().clone()
    lines = []
    cfg = {"epochs": 1, "tokens": 400, "lr": 1e-3, "lr_emb": 0.0, "max_items": 8, "width": 4, "eval_users": 8, "amp": False,
           "seed": 0, "eval_every": 1, "log_every": 2}
    train_lm(cfg, m, data, drop=1, eval_drop=0, log=lines.append)
    assert torch.equal(m.sid_emb.weight, emb0)
    assert not torch.equal(m.backbone.model.layers[0].mlp.up_proj.weight, body0)
    assert any(s.strip().startswith("step 2/") for s in lines)
