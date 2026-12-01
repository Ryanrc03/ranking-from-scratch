"""Causal sequence Transformer for the public next-item benchmark on KuaiRand-Pure.

Position i of a window holds row i (item, event time, feedback) and predicts row i + 1. The time of row i + 1 is the time
of the request being answered, known when serving; HSTU and FuXi feed it to the attention bias as a time difference.
Here it can also enter as calendar features (cfg qtime: day / hour / dow / slot / gap), added to the token (q_in), mixed
into the output state (q_out) or as an item-by-time bias on the logits (tbias).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HOUR = 3_600_000
BJ = 8 * HOUR
GAP_BUCKETS = 24
TABS = 16
PLAY_BUCKETS = 9
BINARY = ["is_click", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate"]

DEFAULTS = {
    "dim": 64, "layers": 2, "heads": 2, "ff": 4, "dropout": 0.2, "max_len": 200,
    "pos": "abs",                # learnable position of the row in the window, or "none"
    "rel_pos": False, "rel_time": False,  # attention bias per head from the position / time distance (shared by the layers)
    "rope": [],                  # rotary encodings of q / k: "pos" (row index), "time" (request time vs event time)
    "rope_periods": [10.0, 1e7],  # shortest and longest period of the time rotation, seconds
    "qtime": [], "q_in": True, "q_out": "none", "slot_hours": 6,  # request-time features and where they enter
    "tbias": [],                 # item-by-time bias tables on the logits: "day" and / or "slot"
    "uid": False,                # user-id embedding added to the request context
    "events": [], "etime": [],   # per-row inputs: feedback columns ("is_click", ..., "tab", "play"), event-time features
    "out_norm": False, "temperature": 0.05,  # cosine logits / temperature instead of the dot product
    "loss": "full", "n_neg": 128, "label_smoothing": 0.0, "hist_mask": False,
    "w_last": 0.0, "w_day": 0.0,  # loss weight (1 + w_last on the last target of a window) * (1 + w_day * day / last day)
    "lr": 1e-3, "wd": 0.0, "beta2": 0.999, "batch": 128, "accum": 1, "epochs": 100, "eval_every": 5, "patience": 4, "sched": "const", "warmup": 0,
    "clip": 0.0, "amp": True, "seed": 0, "eval_batch": 1024,
}


def time_buckets(t_ms: torch.Tensor, t_min: int, slot_hours: int) -> dict[str, torch.Tensor]:
    """Beijing calendar units of epoch milliseconds: day and slot count from the day / slot of t_min, dow has Monday = 0."""
    local = t_ms + BJ
    day = torch.div(local, 24 * HOUR, rounding_mode="floor")
    slot = torch.div(local, slot_hours * HOUR, rounding_mode="floor")
    return {
        "day": day - (t_min + BJ) // (24 * HOUR),
        "hour": torch.div(local, HOUR, rounding_mode="floor") % 24,
        "dow": (day + 3) % 7,
        "slot": slot - (t_min + BJ) // (slot_hours * HOUR),
    }


def gap_bucket(dt_ms: torch.Tensor) -> torch.Tensor:
    """floor(log2(1 + seconds)), in [0, GAP_BUCKETS)."""
    s = torch.div(dt_ms.clamp(min=0), 1000, rounding_mode="floor")
    bounds = 2 ** torch.arange(1, GAP_BUCKETS, device=dt_ms.device)  # exact integer thresholds, no float log
    return torch.bucketize(s + 1, bounds, right=True)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first 2P dims of x [..., D] in P planes (dims p and P + p) by the angles behind cos / sin [..., P]."""
    p = cos.shape[-1]
    a, b = x[..., :p], x[..., p:2 * p]
    return torch.cat([a * cos - b * sin, a * sin + b * cos, x[..., 2 * p:]], -1)


class Block(nn.Module):
    """Pre-LN block: causal self-attention (optional rotary q / k and additive bias), then a GELU feed-forward."""

    def __init__(self, d: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff1, self.ff2 = nn.Linear(d, ff * d), nn.Linear(ff * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias=None, rot=None):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if rot is not None:
            q, k = rotate(q, rot[0].to(q.dtype), rot[1].to(q.dtype)), rotate(k, rot[2].to(q.dtype), rot[3].to(q.dtype))
        p = self.p if self.training else 0.0
        if bias is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), dropout_p=p)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.n2(x))))))


class NextItem(nn.Module):
    def __init__(self, cfg: dict, n_items: int, t_min: int, t_max: int, n_users: int = 0):
        super().__init__()
        self.cfg, self.n_items, self.t_min = cfg, n_items, t_min
        d, hours = cfg["dim"], cfg["slot_hours"]
        last = time_buckets(torch.tensor(t_max), t_min, hours)
        self.sizes = {"day": int(last["day"]) + 1, "hour": 24, "dow": 7, "slot": int(last["slot"]) + 1, "gap": GAP_BUCKETS,
                      "tab": TABS, "play": PLAY_BUCKETS, **{c: 2 for c in BINARY}}
        emb = lambda f: nn.Embedding(self.sizes[f], d)  # noqa: E731
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos_emb = nn.Embedding(cfg["max_len"] + 1, d) if cfg["pos"] == "abs" else None
        self.q_emb = nn.ModuleDict({f: emb(f) for f in cfg["qtime"]})
        self.user_emb = nn.Embedding(n_users, d) if cfg["uid"] else None
        self.e_emb = nn.ModuleDict({f: emb(f) for f in cfg["events"]})
        self.t_emb = nn.ModuleDict({f: emb(f) for f in cfg["etime"]})
        self.rel_pos = nn.Embedding(cfg["max_len"] + 1, cfg["heads"]) if cfg["rel_pos"] else None
        self.rel_time = nn.Embedding(GAP_BUCKETS, cfg["heads"]) if cfg["rel_time"] else None
        self.blocks = nn.ModuleList(Block(d, cfg["heads"], cfg["ff"], cfg["dropout"]) for _ in range(cfg["layers"]))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(cfg["dropout"])
        self.q_mlp = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) if cfg["q_out"] == "mlp" else None
        self.tbias = nn.ModuleDict({f: nn.Embedding(self.sizes[f], n_items + 1) for f in cfg["tbias"]})
        planes = d // cfg["heads"] // 2  # rotation planes per head, split between the position and the time rotation
        n_pos = (planes // 2 if "time" in cfg["rope"] else planes) if "pos" in cfg["rope"] else 0
        n_time = planes - n_pos if "time" in cfg["rope"] else 0
        lo, hi = cfg["rope_periods"]
        self.register_buffer("freq_pos", 10000.0 ** (-torch.arange(n_pos, dtype=torch.float64) / max(n_pos, 1)), persistent=False)
        self.register_buffer("freq_time", 2 * torch.pi / (lo * (hi / lo) ** (torch.arange(n_time, dtype=torch.float64) / max(n_time - 1, 1))),
                             persistent=False)
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        for m in list(self.tbias.values()) + [m for m in (self.rel_pos, self.rel_time) if m is not None]:
            nn.init.zeros_(m.weight)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    # ---- inputs -----------------------------------------------------------------------------------------------------
    def _bucket(self, f: str, t: torch.Tensor) -> torch.Tensor:
        return time_buckets(t, self.t_min, self.cfg["slot_hours"])[f].clamp(0, self.sizes[f] - 1)

    def _request(self, w: dict, feats) -> dict[str, torch.Tensor]:
        """Features of the request each position answers: the time (and tab) of the next row, the gap since this row."""
        t, tq = w["time"][:, :-1], w["time"][:, 1:]
        out = {}
        for f in feats:
            if f == "gap":
                out[f] = gap_bucket(tq - t)
            elif f == "tab":
                out[f] = w["tab"][:, 1:].clamp(0, TABS - 1)
            else:
                out[f] = self._bucket(f, tq)
        return out

    def _event(self, w: dict, f: str) -> torch.Tensor:
        if f == "play":
            ratio = w["play_time_ms"][:, :-1].float() / w["duration_ms"][:, :-1].clamp(min=1).float()
            return (ratio * 4).floor().long().clamp(0, PLAY_BUCKETS - 1)
        return w[f][:, :-1].clamp(0, self.sizes[f] - 1)

    # ---- forward ----------------------------------------------------------------------------------------------------
    def states(self, w: dict) -> torch.Tensor:
        """Output states [B, W - 1, D]: position i has read rows 0..i and the request features of row i + 1."""
        cfg = self.cfg
        ids, t, tq = w["item"][:, :-1], w["time"][:, :-1], w["time"][:, 1:]
        b, n = ids.shape
        ar = torch.arange(n, device=ids.device)
        x = self.item_emb(ids) * cfg["dim"] ** 0.5
        if self.pos_emb is not None:
            x = x + self.pos_emb(ar)
        for f, e in self.e_emb.items():
            x = x + e(self._event(w, f))
        for f, e in self.t_emb.items():
            x = x + e(self._bucket(f, t))
        ctx = None
        if cfg["qtime"] or self.user_emb is not None:
            req = self._request(w, cfg["qtime"])
            ctx = sum(e(req[f]) for f, e in self.q_emb.items())
            if self.user_emb is not None:
                ctx = ctx + self.user_emb(w["user"])[:, None, :]
            if cfg["q_in"]:
                x = x + ctx
        x = self.drop(x)
        bias = None
        if self.rel_pos is not None or self.rel_time is not None:
            bias = torch.zeros(n, n, device=ids.device).masked_fill(ar[None, :] > ar[:, None], float("-inf"))[None, None]
        if self.rel_pos is not None:
            bias = bias + self.rel_pos((ar[:, None] - ar[None, :]).clamp(min=0)).permute(2, 0, 1)[None]
        if self.rel_time is not None:  # one-hot matmul: the embedding backward over B * n * n indices is several times slower
            # (F.one_hot would allocate int64: 8 bytes per (row, row, bucket) cell)
            hot = (gap_bucket(tq[:, :, None] - t[:, None, :])[..., None] == torch.arange(GAP_BUCKETS, device=ids.device)).to(x.dtype)
            bias = bias + (hot @ self.rel_time.weight.to(x.dtype)).permute(0, 3, 1, 2)
        rot = self._rotation(ar, t, tq) if cfg["rope"] else None
        for blk in self.blocks:
            x = blk(x, bias, rot)
        x = self.norm(x)
        if self.q_mlp is not None and ctx is not None:
            x = x + self.q_mlp(torch.cat([x, ctx.to(x.dtype)], -1))
        elif cfg["q_out"] == "add" and ctx is not None:
            x = x + ctx
        return x

    def _rotation(self, ar, t, tq):
        """cos / sin of the query and key angles, [B or 1, 1, n, planes]. Position planes turn with the row index; time
        planes turn the key with its event time and the query with the time of the request it answers, so the attention
        score depends on how long before the request the event happened. Times count from the first row of the window."""
        ang_q, ang_k = [], []
        if self.freq_pos.numel():
            a = (ar.double()[:, None] * self.freq_pos)[None].expand(t.shape[0], -1, -1)
            ang_q.append(a)
            ang_k.append(a)
        if self.freq_time.numel():
            t0 = t[:, :1]
            ang_q.append(((tq - t0).double() / 1000)[..., None] * self.freq_time)
            ang_k.append(((t - t0).double() / 1000)[..., None] * self.freq_time)
        aq, ak = torch.cat(ang_q, -1)[:, None], torch.cat(ang_k, -1)[:, None]
        return aq.cos().float(), aq.sin().float(), ak.cos().float(), ak.sin().float()

    def _logits(self, q: torch.Tensor, req: dict) -> torch.Tensor:
        """Scores over items 0..N for states q [..., D]; float32 whatever the autocast mode."""
        q, e = q.float(), self.item_emb.weight.float()
        if self.cfg["out_norm"]:
            s = F.normalize(q, dim=-1) @ F.normalize(e, dim=-1).T / self.cfg["temperature"]
        else:
            s = q @ e.T
        for f, table in self.tbias.items():  # one-hot matmul instead of a lookup of M rows of N + 1 values
            s = s + F.one_hot(req[f], self.sizes[f]).float() @ table.weight.float()
        return s

    def logits(self, q: torch.Tensor, w: dict) -> torch.Tensor:
        return self._logits(q, self._request(w, self.cfg["tbias"]))

    def score(self, w: dict) -> torch.Tensor:
        """Scores [B, N + 1] for the row after the history of each window (its last row is the target)."""
        rows, last = torch.arange(w["n"].numel(), device=w["n"].device), w["n"] - 2
        req = {f: v[rows, last] for f, v in self._request(w, self.cfg["tbias"]).items()}
        return self._logits(self.states(w)[rows, last], req)

    # ---- loss -------------------------------------------------------------------------------------------------------
    def loss(self, w: dict) -> torch.Tensor:
        cfg = self.cfg
        h = self.states(w)
        ids, target = w["item"][:, :-1], w["item"][:, 1:]
        n = ids.shape[1]
        valid = torch.arange(n, device=ids.device)[None, :] < (w["n"] - 1)[:, None]
        q, y = h[valid], target[valid]
        req = {f: v[valid] for f, v in self._request(w, cfg["tbias"]).items()}
        wt = torch.ones(y.numel(), device=y.device)
        if cfg["w_last"] > 0:
            wt = wt + cfg["w_last"] * (torch.arange(n, device=ids.device)[None, :] == (w["n"] - 2)[:, None])[valid]
        if cfg["w_day"] > 0:
            wt = wt * (1 + cfg["w_day"] * self._bucket("day", w["time"][:, 1:])[valid] / (self.sizes["day"] - 1))
        if cfg["loss"] == "sampled":
            return self._sampled(q, y, wt)
        s = self._logits(q, req)
        s[:, 0] = float("-inf")
        if cfg["hist_mask"]:  # train as evaluated: seen items are not candidates, a repeated target cannot be predicted
            causal = torch.arange(n, device=ids.device)[None, :] <= torch.arange(n, device=ids.device)[:, None]
            seen = (ids[:, None, :] * causal[None])[valid]  # [M, n]: the items of rows 0..i, 0 elsewhere
            keep = ~(seen == y[:, None]).any(1)
            s = s.scatter(1, seen, float("-inf"))[keep]
            y, wt = y[keep], wt[keep]
        logp = F.log_softmax(s, -1)
        nll = -logp.gather(1, y[:, None]).squeeze(1)
        if cfg["label_smoothing"] > 0:
            ok = torch.isfinite(s)
            smooth = -logp.masked_fill(~ok, 0.0).sum(1) / ok.sum(1)
            nll = (1 - cfg["label_smoothing"]) * nll + cfg["label_smoothing"] * smooth
        return (nll * wt).sum() / wt.sum()

    def _sampled(self, q: torch.Tensor, y: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
        """Sampled softmax with uniform negatives per position (the recipe of the public HSTU / FuXi configs)."""
        if self.tbias:
            raise ValueError("tbias needs the full softmax")
        neg = torch.randint(1, self.n_items + 1, (y.numel(), self.cfg["n_neg"]), device=y.device)
        q, e = q.float(), self.item_emb.weight.float()
        if self.cfg["out_norm"]:
            q, e = F.normalize(q, dim=-1), F.normalize(e, dim=-1)
        s = torch.cat([(q * e[y]).sum(-1, keepdim=True), torch.einsum("md,mkd->mk", q, e[neg])], 1)
        if self.cfg["out_norm"]:
            s = s / self.cfg["temperature"]
        s[:, 1:] = s[:, 1:].masked_fill(neg == y[:, None], float("-inf"))
        return (F.cross_entropy(s, torch.zeros_like(y), reduction="none") * wt).sum() / wt.sum()
