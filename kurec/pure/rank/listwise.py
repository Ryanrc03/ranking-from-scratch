"""Listwise ranker over a user's retrieval candidates (docs/RANK3_TRANSFORMER.zh-CN.md §5).

The pointwise ranker scores one (user, item) pair from exposure rows. Here one sample is a whole list: at a snapshot
time T, a user's candidates from the retrieval stage, labelled by what the user clicked in the days after T. That is
the funnel's own question, so training and scoring see the same thing: plausible candidates, features frozen at T.

  tokens   [the user's last events before T (most recent first), the candidates]; a candidate token is the pointwise
           ranker's field vectors of (user, item, T), through a small MLP
  mask     events see older events only; a candidate sees the events (lw_hist) and the other candidates (lw_cross)
  loss     softmax over the list, averaged over its positives

Training lists must not come from a tower that saw the labels: SnapshotLists takes the fold towers of cascade.py
(each fitted on the events before its cut) and labels their lists with the clicks after the cut. There is no
positional encoding of the candidates, so the scores do not depend on the order the lists are stored in.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from kurec.models.deep import mlp
from kurec.pure.rank.cascade import N_RANK
from kurec.pure.rank.data import STAT_GROUPS, RankData
from kurec.pure.rank.model import Ranker
from kurec.pure.rank.transformer import Encoder

LW_DEFAULTS = dict(
    lw_dim=64, lw_layers=2, lw_heads=4, lw_ff=2, lw_dropout=0.0, lw_bottom=[256],
    lw_cross=True, lw_hist=True,  # candidates attend to each other / to the event sequence
    lw_loss="softmax", lw_users=64, lw_span_days=7.0,  # lists per batch; days after the cut that count as positives
    # lw_dot: K > 0 adds a retrieval-style score, temperature * max over K interest vectors of the cosine with the
    # candidate's item vector (interests: K learned queries pooling the event tokens); lw_dot_only: that score alone
    lw_dot=0, lw_dot_only=False,
    lw_step_days=0.0,  # > 0: a snapshot every that many days between the first cut and the end of the train window
    # > 0: "tt" rank codes above it are read as it. The training lists hold the fold tower's first 241 items (codes up
    # to 18), while a fifth of the merged retrieval candidates rank deeper in the single tower: without the cap those
    # meet embedding rows that never had a gradient
    lw_tt_cap=0,
)


def snapshot_grid(cuts, lists: torch.Tensor, step_ms: int, end_ms: int):
    """Snapshot times and their candidate lists. step_ms = 0: the cuts themselves. Otherwise one snapshot every
    step_ms from the first cut up to (not including) end_ms, each with the lists of the latest cut at or before it:
    the fold tower's list a few days old, still fitted only on events before the snapshot."""
    cuts = np.asarray(cuts, dtype=np.int64)
    if step_ms <= 0:
        return cuts, lists
    times = np.arange(cuts[0], end_ms, step_ms, dtype=np.int64)
    return times, lists[np.searchsorted(cuts, times, side="right") - 1]


class SnapshotLists:
    """Training lists. times [K]: the cuts; lists [K, n_users, M]: each user's candidates at each cut. A candidate is
    valid when the user was not exposed to it before the cut (the funnel drops seen items too), and positive when the
    user clicked it under standard exposure in [cut, min(cut + span_ms, end_ms)). `index` holds the (cut, user)
    pairs with at least one valid positive: the lists there is something to learn from."""

    def __init__(self, data: RankData, ev: pl.DataFrame, times, lists, span_ms: int, end_ms: int):
        dev = data.device
        self.times = torch.as_tensor(np.asarray(times, dtype=np.int64), device=dev)
        self.items = torch.as_tensor(lists).to(dev)
        k, n, m = self.items.shape
        self.valid = torch.empty(k, n, m, dtype=torch.bool, device=dev)
        self.y = torch.empty(k, n, m, dtype=torch.bool, device=dev)
        u, i, tm = (torch.as_tensor(ev[c].to_numpy().astype(np.int64), device=dev) for c in ("u", "i", "time_ms"))
        click = torch.as_tensor(((ev["is_click"] == 1) & (ev["is_rand"] == 0)).to_numpy(), device=dev)
        for c in range(k):
            cut = int(self.times[c])
            idx = self.items[c].long()
            dense = torch.zeros(n, data.n_items, dtype=torch.bool, device=dev)
            before = tm < cut
            dense[u[before], i[before]] = True
            self.valid[c] = ~dense.gather(1, idx)
            dense.zero_()
            after = click & (tm >= cut) & (tm < min(cut + int(span_ms), int(end_ms)))
            dense[u[after], i[after]] = True
            self.y[c] = dense.gather(1, idx) & self.valid[c]
            del dense
        self.index = (self.y.any(2)).nonzero()  # [N, 2]: cut, user

    def __len__(self) -> int:
        return self.index.shape[0]

    def batch(self, rows: torch.Tensor):
        """rows: positions in `index`. -> cut [B], user [B], time [B], items [B, M], valid [B, M], labels [B, M] float."""
        k, u = self.index[rows, 0], self.index[rows, 1]
        return k, u, self.times[k], self.items[k, u].long(), self.valid[k, u], self.y[k, u].float()


def set_allow(ev_mask: torch.Tensor, cand_mask: torch.Tensor, cross: bool, hist: bool) -> torch.Tensor:
    """[B, n + M, n + M] may-attend mask of [n events (most recent first), M candidates]. An event sees itself and
    older valid events. A candidate sees itself, the valid events when `hist`, the other valid candidates when `cross`."""
    B, n = ev_mask.shape
    M = cand_mask.shape[1]
    dev = ev_mask.device
    key = torch.cat([ev_mask, cand_mask], 1)
    rule = torch.zeros(n + M, n + M, dtype=torch.bool, device=dev)
    rule[:n, :n] = torch.ones(n, n, dtype=torch.bool, device=dev).triu()
    rule[n:, :n] = hist
    rule[n:, n:] = True if cross else torch.eye(M, dtype=torch.bool, device=dev)
    return rule[None] & key[:, None, :]


def list_loss(scores: torch.Tensor, valid: torch.Tensor, y: torch.Tensor, kind: str = "softmax") -> torch.Tensor:
    """softmax: -mean over a list's positives of log softmax(scores over its valid candidates), averaged over lists.
    bce: binary cross-entropy of every valid candidate, averaged."""
    if kind == "bce":
        per = F.binary_cross_entropy_with_logits(scores, y, reduction="none") * valid
        return per.sum() / valid.sum().clamp(min=1)
    logp = torch.log_softmax(scores.masked_fill(~valid, float("-inf")), dim=1).masked_fill(~valid, 0.0)
    return (-(logp * y).sum(1) / y.sum(1).clamp(min=1)).mean()


class ListRanker(nn.Module):
    """scores = head(encoder([events, candidates])). The field vectors and the event tokens come from a pointwise
    Ranker (same feature groups, same embeddings); its towers are not used."""

    def __init__(self, cfg: dict, data: RankData):
        super().__init__()
        self.cfg, self.data = cfg, data
        self.base = Ranker({**cfg, "cross": "none", "tasks": ["is_click"], "expo_head": False}, data)
        del self.base.mtl, self.base.towers, self.base.heads
        if cfg["lw_hist"] and "hist" not in self.base.feats:
            raise ValueError("lw_hist reads the event sequence: it needs the 'hist' group")
        if cfg["seq_src"] == "tag":
            raise ValueError("the 'tag' sequence depends on the candidate; the list's event side is one sequence per user")
        d, dm = cfg["dim"], cfg["lw_dim"]
        bottom, width = mlp(self.base.n_fields * d, cfg["lw_bottom"], cfg["lw_dropout"])
        self.cand_in = nn.Sequential(bottom, nn.Linear(width, dm))
        self.seq_in = nn.Linear(d, dm) if cfg["lw_hist"] else None
        self.pos = nn.Embedding(cfg["hist_len"], dm) if cfg["lw_hist"] and cfg["tf_pos"] else None  # recency rank
        if self.pos is not None:
            nn.init.normal_(self.pos.weight, std=0.02)
        self.enc = Encoder(dm, cfg["lw_layers"], cfg["lw_heads"], cfg["lw_ff"], cfg["lw_dropout"])
        self.head = nn.Linear(dm, 1)
        if cfg["lw_dot_only"] and not cfg["lw_dot"]:
            raise ValueError("lw_dot_only needs lw_dot > 0")
        if cfg["lw_dot"]:
            if "hist" not in self.base.feats:
                raise ValueError("lw_dot pools the event sequence: it needs the 'hist' group")
            self.dot_query = nn.Parameter(torch.randn(cfg["lw_dot"], d) * 0.1)  # interest queries over the event tokens
            self.dot_user, self.dot_item = nn.Linear(d, dm, bias=False), nn.Linear(d, dm, bias=False)
            self.dot_temp = nn.Parameter(torch.tensor(math.log(10.0)))

    def dot_score(self, u, t, items) -> torch.Tensor:
        """[B, M]: temperature * max over the interests of cos(interest, item vector). An interest is a softmax-
        weighted sum of the user's event tokens (one learned query each); a user without events scores 0."""
        data, cfg = self.data, self.cfg
        h, mask = self.base.events(cfg["seq_src"], {"u": u, "t": t, "i": items[:, 0]}, data, cfg["hist_len"])
        w = torch.softmax((h @ self.dot_query.T).masked_fill(~mask[:, :, None], float("-inf")), dim=1)
        w = torch.nan_to_num(w, nan=0.0)  # rows without any event
        interest = F.normalize(self.dot_user(torch.einsum("bnk,bnd->bkd", w, h)), dim=-1)
        item = F.normalize(self.dot_item(self.base.token(items, data)), dim=-1)
        return self.dot_temp.exp() * torch.einsum("bkd,bmd->bmk", interest, item).max(-1).values

    def cap_tt(self, code: torch.Tensor) -> torch.Tensor:
        """Rank codes above cfg["lw_tt_cap"] become the cap; N_RANK ("no snapshot before the sample") stays."""
        return torch.where(code < N_RANK, code.clamp(max=self.cfg["lw_tt_cap"]), code)

    def forward(self, u: torch.Tensor, t: torch.Tensor, items: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """u [B], t [B] snapshot times, items [B, M], valid [B, M] -> scores [B, M]."""
        B, M = items.shape
        data, cfg = self.data, self.cfg
        if cfg["lw_dot_only"]:
            return self.dot_score(u, t, items)
        b = data.pairs(u[:, None].expand(B, M).reshape(-1), items.reshape(-1), t[:, None].expand(B, M).reshape(-1))
        if cfg["lw_tt_cap"]:
            col = STAT_GROUPS["tt"].start
            b["stats"][:, col] = self.cap_tt(b["stats"][:, col])
        x = self.cand_in(self.base.fields(b, data).flatten(1)).view(B, M, -1)
        n = 0
        ev_mask = torch.zeros(B, 0, dtype=torch.bool, device=x.device)
        if self.seq_in is not None:
            h, ev_mask = self.base.events(cfg["seq_src"], {"u": u, "t": t, "i": items[:, 0]}, data, cfg["hist_len"])
            n = h.shape[1]
            s = self.seq_in(h)
            x = torch.cat([s if self.pos is None else s + self.pos.weight[:n], x], 1)
        allow = set_allow(ev_mask, valid, cfg["lw_cross"], cfg["lw_hist"])
        s = self.head(self.enc(x, allow)[:, n:]).squeeze(-1)
        return s + self.dot_score(u, t, items) if cfg["lw_dot"] else s


@torch.no_grad()
def list_scores(model: ListRanker, t: int, items: torch.Tensor, valid: torch.Tensor | None = None, users: torch.Tensor | None = None,
                chunk: int = 256) -> torch.Tensor:
    """Scores [U, M] of every user's list at snapshot time t (users default to 0..U-1). Invalid slots get -inf."""
    model.eval()
    U, M = items.shape
    dev = items.device
    users = torch.arange(U, device=dev) if users is None else users
    valid = torch.ones(U, M, dtype=torch.bool, device=dev) if valid is None else valid
    out = torch.empty(U, M, device=dev)
    for lo in range(0, U, chunk):
        sl = slice(lo, lo + chunk)
        tt = torch.full((users[sl].numel(),), int(t), dtype=torch.long, device=dev)
        out[sl] = model(users[sl], tt, items[sl], valid[sl]).float()
    return out.masked_fill(~valid, float("-inf"))


def train_lists(cfg: dict, data: RankData, lists: SnapshotLists, evaluate, log=print):
    """Adam on list_loss over batches of cfg["lw_users"] lists. evaluate(model) -> metrics dict containing
    cfg["select_on"]. Returns (best model, best metrics, history)."""
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = ListRanker(cfg, data).to(data.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    n = len(lists)
    steps = math.ceil(n / cfg["lw_users"])
    eval_at = {round(k * steps / cfg["evals_per_epoch"]) for k in range(1, cfg["evals_per_epoch"] + 1)}
    key, best, best_state, bad, hist = cfg["select_on"], None, None, 0, []
    t0, t_eval, tot, cnt, step = time.time(), 0.0, 0.0, 0, 0
    for epoch in range(cfg["epochs"]):
        perm = torch.randperm(n, device=data.device)
        for s in range(1, steps + 1):
            model.train()
            _, u, tm, items, valid, y = lists.batch(perm[(s - 1) * cfg["lw_users"]:s * cfg["lw_users"]])
            loss = list_loss(model(u, tm, items, valid), valid, y, cfg["lw_loss"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            step += 1
            if cfg["warmup"] > 0:
                for g in opt.param_groups:
                    g["lr"] = cfg["lr"] * min(1.0, step / cfg["warmup"])
            if cfg["clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            tot, cnt = tot + loss.item(), cnt + 1
            if s not in eval_at:
                continue
            te = time.time()
            train_s = te - t0 - t_eval  # training time only
            m = evaluate(model)
            t_eval += time.time() - te
            m.update(epoch=round(epoch + s / steps, 3), train_loss=tot / cnt, seconds=round(train_s, 1))
            tot, cnt = 0.0, 0
            hist.append(m)
            log(f"ep {m['epoch']:.2f} loss {m['train_loss']:.4f} " + " ".join(f"{k} {v:.4f}" for k, v in m.items() if k.startswith("f/") or k == key))
            if best is None or m[key] > best[key]:
                best, best_state, bad = m, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            if bad >= cfg["patience"]:
                break
        if bad >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    return model, best, hist


@torch.no_grad()
def rand_list_scores(model: ListRanker, ev, chunk: int = 256) -> np.ndarray:
    """Scores of every randomly exposed (user, item) of the window (ev.rl_u / ev.rl_i, sorted by user), each user's
    random exposures scored together as one list at the snapshot."""
    dev = model.data.device
    start = ev._rl_start
    out = np.empty(ev.rl_u.size, dtype=np.float32)
    rl_i = torch.as_tensor(ev.rl_i, device=dev)
    for lo in range(0, ev.n_users, chunk):
        hi = min(lo + chunk, ev.n_users)
        lens = torch.as_tensor(start[lo + 1:hi + 1] - start[lo:hi], device=dev)
        width = int(lens.max())
        if width == 0:
            continue
        valid = torch.arange(width, device=dev)[None, :] < lens[:, None]
        items = torch.zeros(hi - lo, width, dtype=torch.long, device=dev)
        items[valid] = rl_i[start[lo]:start[hi]]
        s = list_scores(model, ev.t, items, valid, torch.arange(lo, hi, device=dev), chunk)
        out[start[lo]:start[hi]] = s[valid].cpu().numpy()
    return out


@torch.no_grad()
def list_funnel(model: ListRanker, ev, cands: np.ndarray, width: int, keep: int = 100, fuse: tuple = (), per_user: dict | None = None) -> dict:
    """Re-order every user's first `width` retrieval candidates by the list scores at ev.t and evaluate the first
    `keep` with the retrieval-stage Evaluator (same keys as evaluate.funnel). fuse: weights of the ranker order in a
    reciprocal-rank fusion with the retrieval order, reported under f/fuse<w>/. per_user: a dict that receives the
    per-user hr@10 / ndcg@10 of the std ground truth, for paired comparisons."""
    from kurec.pure.recall.analysis import merge
    dev = model.data.device
    c = torch.as_tensor(cands[:, :width].astype(np.int64), device=dev)
    if dev != "cpu":
        torch.cuda.synchronize()
    t0 = time.time()
    s = list_scores(model, ev.t, c)
    if dev != "cpu":
        torch.cuda.synchronize()
    sec = time.time() - t0
    order = c.gather(1, s.argsort(dim=1, descending=True)).cpu().numpy().astype(np.int16)
    m = ev.evaluate(order[:, :keep], rand_list_scores(model, ev))
    names = ("hr@10", "ndcg@10", "recall@10", "recall@50", "recall@100")
    out = {"f/pairs_per_s": c.numel() / sec, "f/seconds": sec, "f/width": width, "f/rand/gauc": m["rand/gauc"], "f/rand/gauc_lv": m["rand/gauc_lv"]}
    out.update({f"f/{gt}/{n}": m[f"{gt}/{n}"] for gt in ("std", "rand", "std_lv") for n in names if f"{gt}/{n}" in m})
    if per_user is not None:
        from kurec.pure.rank.evaluate import user_funnel
        per_user["top"] = order
        per_user.update(user_funnel(ev, order[:, :keep]))
        per_user.update(user_funnel(ev, cands[:, :min(keep, width)], "recall/"))
    for w in fuse:
        top = merge([cands[:, :width], order], model.data.n_items, min(keep, width), weights=[1.0, float(w)], device=dev)
        mf = ev.evaluate(top)
        out.update({f"f/fuse{w}/{gt}/{n}": mf[f"{gt}/{n}"] for gt in ("std", "rand") for n in names})
        if per_user is not None:
            per_user.update(user_funnel(ev, top, f"fuse{w}/"))
    return out
