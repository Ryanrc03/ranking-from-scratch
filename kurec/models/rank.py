"""Configurable ranking model (docs/ROADMAP_1K.zh-CN.md §5.1):

    input embeddings -> sequence modules (parallel, concatenated) -> gate -> interaction backbone -> multi-task layer -> towers

Every stage is picked by name from a registry, so a config swaps one module without touching the others:

    "seq":      [{"type": "din", "stream": "all", "len": 10}, {"type": "state", "ks": [10, 50]}]
    "gate":     null | {"type": "lhuc", ...}
    "backbone": {"type": "dcn", "layers": 3}
    "mtl":      {"type": "ple", "n_experts": 2, "n_specific": 1}   ("single" = one task)

Inputs are the same as kurec.models.din: cat = [base fields ..., target item fields ...], dense, ptr = [B, P] pointers
into the event store (columns per stream, kurec.train.RANK_PTR_COLS). The event store lives on the model as
non-persistent buffers; a batch gathers its last N events on the device (nothing samples x N is stored).

x0 = [base field embeddings, dense, target item, sequence outputs]; `segments` records which slice of x0 is which
input, so token backbones (RankMixer) and gates can group by meaning. Modules are constructed in the order
item/seq/backbone/mtl, which reproduces kurec.models.mtl / din parameter-for-parameter for the same seed.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from kurec.models.deep import CrossLayer, FieldEmbedding, mlp
from kurec.models.din import N_FEEDBACK, mean_pool
from kurec.seq import history_index

USER_FIELDS = {"user_active_degree", "is_live_streamer", *(f"onehot_feat{i}" for i in range(18))}
ITEM_SIDE_FIELDS = {"upload_type", "video_type", "tag_first", "music_type"}
CONTEXT_FIELDS = {"tab", "weekday", "hour"}


def field_group(name: str) -> str:
    if name in USER_FIELDS:
        return "user"
    if name in ITEM_SIDE_FIELDS:
        return "item"
    if name in CONTEXT_FIELDS:
        return "context"
    return "other"


# ---------------------------------------------------------------------------------------------------------- history


class History:
    """One batch's view of the event store: gathers (and caches) the last n events of a stream."""

    def __init__(self, model: "RankModel", ptr: torch.Tensor):
        self.model, self.ptr, self._cache = model, ptr, {}

    def get(self, stream: str, n: int) -> dict:
        key = (stream, n)
        if key not in self._cache:
            lo_col, hi_col = self.model.ptr_cols[stream]
            idx, mask = history_index(self.ptr[:, lo_col], self.ptr[:, hi_col], n)
            m = self.model
            h = {"idx": idx, "mask": mask, "fb": getattr(m, f"ev_fb_{stream}")[idx].long()}
            h["items"] = getattr(m, f"ev_items_{stream}")[idx].long()  # [B, n, n_item_fields]
            if hasattr(m, f"ev_time_{stream}"):
                h["time"] = getattr(m, f"ev_time_{stream}")[idx]
            self._cache[key] = h
        return self._cache[key]


# ------------------------------------------------------------------------------------------------- sequence modules


N_TIME_BUCKETS = 26  # 0 = padding, 1 + floor(log2(1 + seconds before the latest event)) capped


def time_buckets(t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[B, n] event times (right-aligned, newest last) -> bucket of the age relative to the newest event; 0 on padding."""
    age_s = (t[:, -1:] - t).clamp(min=0).float() / 1000.0
    b = 1 + torch.floor(torch.log2(1.0 + age_s)).long().clamp(max=N_TIME_BUCKETS - 2)
    return torch.where(mask, b, torch.zeros_like(b))


def din_weights(attention: nn.Module, q: torch.Tensor, k: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    """DIN activation unit: [B, n] weights from MLP([q, k, q - k, q * k, side])."""
    qe = q.unsqueeze(1).expand_as(k)
    return attention(torch.cat([qe, k, qe - k, qe * k, side], dim=-1)).squeeze(-1)


class MeanSeq(nn.Module):
    """Masked mean of history elements [item embeddings, feedback embedding (, age-bucket embedding if time)]."""

    def __init__(self, cfg: dict, dim: int, item_dim: int):
        super().__init__()
        self.stream, self.len = cfg.get("stream", "all"), int(cfg.get("len", 10))
        self.fb_emb = nn.Embedding(N_FEEDBACK, dim, padding_idx=0)
        nn.init.normal_(self.fb_emb.weight, std=0.01)
        self.time = bool(cfg.get("time", False))
        if self.time:
            self.time_emb = nn.Embedding(N_TIME_BUCKETS, dim, padding_idx=0)
            nn.init.normal_(self.time_emb.weight, std=0.01)
        self.item_dim, self.side_dim = item_dim, dim * (2 if self.time else 1)
        self.out_dim = item_dim + self.side_dim

    def elements(self, model, hist: History):
        """(history dict, item part [B, n, item_dim], full elements [B, n, out_dim])."""
        h = hist.get(self.stream, self.len)
        e_item = model.item_emb(h["items"]).flatten(2)
        parts = [e_item, self.fb_emb(h["fb"])]
        if self.time:
            parts.append(self.time_emb(time_buckets(h["time"], h["mask"])))
        return h, e_item, torch.cat(parts, dim=-1)

    def forward(self, model, q, hist):
        h, _, e = self.elements(model, hist)
        return mean_pool(e, h["mask"])


class DinSeq(MeanSeq):
    """DIN target attention (Zhou et al. 2018): w_i = MLP([q, h_i, q - h_i, q * h_i, side_i]), unnormalised sum."""

    def __init__(self, cfg: dict, dim: int, item_dim: int):
        super().__init__(cfg, dim, item_dim)
        att, out = mlp(4 * item_dim + self.side_dim, cfg.get("attn_hidden", (64, 32)), 0.0)
        self.attention = nn.Sequential(att, nn.Linear(out, 1))

    def forward(self, model, q, hist):
        h, e_item, e = self.elements(model, hist)
        w = din_weights(self.attention, q, e_item, e[..., self.item_dim:])
        return (w * h["mask"]).unsqueeze(-1).mul(e).sum(1)


class SplitSeq(DinSeq):
    """Feedback-split sequences (DFN, Xie et al. 2020): the last `len` exposures split into skipped (no click),
    clicked-not-long-viewed and long-viewed, each DIN-pooled with a shared activation unit; outputs concatenated."""

    GROUPS = 3

    def __init__(self, cfg: dict, dim: int, item_dim: int):
        super().__init__(cfg, dim, item_dim)
        self.out_dim = self.GROUPS * (item_dim + self.side_dim)

    def forward(self, model, q, hist):
        h, e_item, e = self.elements(model, hist)
        code = (h["fb"] - 1).clamp(min=0)
        click, lv = (code & 1).bool(), ((code >> 1) & 1).bool()
        w = din_weights(self.attention, q, e_item, e[..., self.item_dim:])
        outs = []
        for g in (~click, click & ~lv, lv):
            outs.append((w * (h["mask"] & g)).unsqueeze(-1).mul(e).sum(1))
        return torch.cat(outs, dim=1)


class TransformerSeq(MeanSeq):
    """Self-attention encoder over the history (BST, Chen et al. 2019; TransAct, Xia et al. 2023): no positional
    encoding (age buckets carry order when time=true); early_fusion concatenates the target to every element before
    the encoder (TransAct). pool: din (target attention over the encoded elements) or mean. Output [B, d_model]."""

    def __init__(self, cfg: dict, dim: int, item_dim: int):
        super().__init__(cfg, dim, item_dim)
        d, heads, layers = int(cfg.get("d_model", 64)), int(cfg.get("heads", 2)), int(cfg.get("layers", 2))
        self.early_fusion, self.pool = bool(cfg.get("early_fusion", False)), cfg.get("pool", "din")
        self.inp = nn.Linear(item_dim + self.side_dim + (item_dim if self.early_fusion else 0), d)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=float(cfg.get("dropout", 0.1)), batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        if self.pool == "din":
            self.q_proj = nn.Linear(item_dim, d)
            att, out = mlp(4 * d, cfg.get("attn_hidden", (64, 32)), 0.0)
            self.attention = nn.Sequential(att, nn.Linear(out, 1))
        self.out_dim = d

    def forward(self, model, q, hist):
        h, _, e = self.elements(model, hist)
        mask = h["mask"]
        x = torch.cat([e, q.unsqueeze(1).expand(-1, e.shape[1], -1)], dim=-1) if self.early_fusion else e
        empty = ~mask.any(1)
        key_mask = mask.clone()
        key_mask[empty, -1] = True  # an all-padding row would give NaN attention; its output is zeroed below
        o = self.encoder(self.inp(x), src_key_padding_mask=~key_mask)
        if self.pool == "mean":
            out = mean_pool(o, mask)
        else:
            qp = self.q_proj(q).unsqueeze(1).expand_as(o)
            w = self.attention(torch.cat([qp, o, qp - o, qp * o], dim=-1)).squeeze(-1)
            out = (w * mask).unsqueeze(-1).mul(o).sum(1)
        return out * (~empty).unsqueeze(-1)


class GruSeq(MeanSeq):
    """Interest evolution (DIEN-lite, Zhou et al. 2019, without the auxiliary loss and AUGRU): a GRU over the history
    in time order, then DIN target attention over its hidden states. Output [B, hidden]."""

    def __init__(self, cfg: dict, dim: int, item_dim: int):
        super().__init__(cfg, dim, item_dim)
        hdim = int(cfg.get("hidden", 64))
        self.gru = nn.GRU(item_dim + self.side_dim, hdim, batch_first=True)
        self.q_proj = nn.Linear(item_dim, hdim)
        att, out = mlp(4 * hdim, cfg.get("attn_hidden", (64, 32)), 0.0)
        self.attention = nn.Sequential(att, nn.Linear(out, 1))
        self.out_dim = hdim

    def forward(self, model, q, hist):
        h, _, e = self.elements(model, hist)
        states, _ = self.gru(e * h["mask"].unsqueeze(-1))  # left padding is zeros
        qp = self.q_proj(q).unsqueeze(1).expand_as(states)
        w = self.attention(torch.cat([qp, states, qp - states, qp * states], dim=-1)).squeeze(-1)
        return (w * h["mask"]).unsqueeze(-1).mul(states).sum(1)


class StateSeq(nn.Module):
    """Explicit user state from the recent exposures (ROADMAP stage 1a), computed on the device from the event store:
    for each k in ks the click / long_view / like rate over the last k exposures and k's fill ratio; the current run of
    consecutive non-clicks (log1p); the session depth = exposures within `session_s` of the latest one (log1p).
    feedback code fb = 1 + click + 2 long_view + 4 like (kurec.seq)."""

    def __init__(self, cfg: dict, dim: int, item_dim: int):
        super().__init__()
        self.stream, self.ks = cfg.get("stream", "all"), [int(k) for k in cfg.get("ks", (10, 50))]
        self.len, self.session_ms = max(self.ks), int(cfg.get("session_s", 1800)) * 1000
        self.out_dim = 4 * len(self.ks) + 2

    def forward(self, model, q, hist):
        h = hist.get(self.stream, self.len)
        mask, code = h["mask"], (h["fb"] - 1).clamp(min=0)  # right-aligned: the newest event is the last column
        bits = torch.stack([code & 1, (code >> 1) & 1, (code >> 2) & 1], dim=-1).float() * mask.unsqueeze(-1)
        out = []
        for k in self.ks:
            m = mask[:, -k:].float()
            n = m.sum(1, keepdim=True)
            out += [bits[:, -k:].sum(1) / n.clamp(min=1.0), n / k]
        clicked = bits[..., 0] > 0
        # newest-first: count the leading valid non-clicks
        stop = (clicked | ~mask).flip(1).float()
        streak = (stop.cumsum(1) == 0).sum(1, keepdim=True).float()
        t = h["time"]
        latest = t[:, -1:]
        session = (mask & (t >= latest - self.session_ms)).sum(1, keepdim=True).float()
        out += [torch.log1p(streak), torch.log1p(session)]
        return torch.cat(out, dim=1)


SEQ_MODULES = {"mean": MeanSeq, "din": DinSeq, "state": StateSeq, "split": SplitSeq, "transformer": TransformerSeq,
               "gru": GruSeq}

# ------------------------------------------------------------------------------------------------------- backbones


class Identity(nn.Module):
    """No explicit interaction: the multi-task experts / single tower are the MLP (the 'mlp' control)."""

    def __init__(self, in_dim: int, segments, cfg: dict):
        super().__init__()
        self.out_dim = in_dim

    def forward(self, x0):
        return x0


class LowRankCross(nn.Module):
    """x0 * (U (V^T x) + b) + x, U, V in R^{d x r} (DCN-v2 low-rank form)."""

    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.v = nn.Linear(dim, rank, bias=False)
        self.u = nn.Linear(rank, dim)

    def forward(self, x0, xl):
        return x0 * self.u(self.v(xl)) + xl


class GatedCross(nn.Module):
    """GDCN (Wang et al. 2023): x0 * (W x + b) * sigmoid(W_g x) + x; the gate lets deep stacks keep improving."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, dim, bias=False)

    def forward(self, x0, xl):
        return x0 * self.linear(xl) * torch.sigmoid(self.gate(xl)) + xl


class MixCross(nn.Module):
    """DCN-Mix (Wang et al. 2021): a softmax gate over n low-rank experts, each x0 * (U tanh(C tanh(V^T x)) + b)."""

    def __init__(self, dim: int, rank: int, n_experts: int):
        super().__init__()
        self.v = nn.Parameter(torch.randn(n_experts, dim, rank) * dim ** -0.5)
        self.c = nn.Parameter(torch.randn(n_experts, rank, rank) * rank ** -0.5)
        self.u = nn.Parameter(torch.randn(n_experts, rank, dim) * rank ** -0.5)
        self.b = nn.Parameter(torch.zeros(dim))
        self.gate = nn.Linear(dim, n_experts, bias=False)

    def forward(self, x0, xl):
        z = torch.tanh(torch.einsum("bd,edr->ber", xl, self.v))
        z = torch.tanh(torch.einsum("ber,ers->bes", z, self.c))
        experts = x0.unsqueeze(1) * (torch.einsum("ber,erd->bed", z, self.u) + self.b)  # [B, E, d]
        g = torch.softmax(self.gate(xl), dim=-1).unsqueeze(-1)
        return (g * experts).sum(1) + xl


class Cross(nn.Module):
    """DCN-v2 family, stacked on x0: kind full (default), low-rank (rank=r), gated (GDCN), mix (DCN-Mix)."""

    def __init__(self, in_dim: int, segments, cfg: dict):
        super().__init__()
        kind, layers = cfg.get("type", "dcn"), int(cfg.get("layers", 3))
        rank = cfg.get("rank")

        def make():
            if kind == "gdcn":
                return GatedCross(in_dim)
            if kind == "dcnmix":
                return MixCross(in_dim, int(rank or 64), int(cfg.get("n_experts", 4)))
            return LowRankCross(in_dim, int(rank)) if rank else CrossLayer(in_dim)

        self.cross = nn.ModuleList([make() for _ in range(layers)])
        self.out_dim = in_dim

    def forward(self, x0):
        x = x0
        for layer in self.cross:
            x = layer(x0, x)
        return x


class MaskNet(nn.Module):
    """Serial MaskNet (Wang et al. 2021): block l = ReLU(LN(W_l (mask_l(x0) * h_{l-1}))), mask_l = W2 ReLU(W1 x0)."""

    def __init__(self, in_dim: int, segments, cfg: dict):
        super().__init__()
        blocks, width, ratio = int(cfg.get("blocks", 3)), int(cfg.get("width", 512)), float(cfg.get("mask_ratio", 2.0))
        self.ln0 = nn.LayerNorm(in_dim)
        self.masks, self.hidden, self.norms = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        d = in_dim
        for _ in range(blocks):
            self.masks.append(nn.Sequential(nn.Linear(in_dim, int(ratio * in_dim)), nn.ReLU(), nn.Linear(int(ratio * in_dim), d)))
            self.hidden.append(nn.Linear(d, width, bias=False))
            self.norms.append(nn.LayerNorm(width))
            d = width
        self.out_dim = width

    def forward(self, x0):
        h = self.ln0(x0)
        for mask, lin, ln in zip(self.masks, self.hidden, self.norms):
            h = F.relu(ln(lin(mask(x0) * h)))
        return h


def _segment_index(segments, groups) -> list[int]:
    return [i for name, a, b, g in segments if g in groups for i in range(a, b)]


class FinalMLP(nn.Module):
    """FinalMLP (Mao et al. 2023) as a representation: two MLP streams, each input re-weighted by a feature-selection
    gate 2 sigmoid(MLP(context)) with user-side context for stream 1 and item-side context for stream 2, then a
    multi-head bilinear interaction between the streams. Output [o1, o2, bilinear heads] feeds the towers."""

    def __init__(self, in_dim: int, segments, cfg: dict):
        super().__init__()
        hidden, heads = cfg.get("hidden", (512, 256)), int(cfg.get("heads", 4))
        self.register_buffer("ctx1", torch.tensor(_segment_index(segments, {"user", "seq"})), persistent=False)
        self.register_buffer("ctx2", torch.tensor(_segment_index(segments, {"item", "target"})), persistent=False)
        self.gates = nn.ModuleList()
        for ctx in (self.ctx1, self.ctx2):
            g = nn.Sequential(nn.Linear(ctx.numel(), 256), nn.ReLU(), nn.Linear(256, in_dim))
            nn.init.zeros_(g[-1].weight)  # gate starts at 2 sigmoid(0) = 1
            nn.init.zeros_(g[-1].bias)
            self.gates.append(g)
        self.streams = nn.ModuleList()
        for _ in range(2):
            m, out = mlp(in_dim, hidden, float(cfg.get("dropout", 0.1)))
            self.streams.append(m)
        if out % heads:
            raise ValueError("FinalMLP stream width must be divisible by heads")
        self.heads, self.hd = heads, out // heads
        self.bilinear = nn.Parameter(torch.randn(heads, self.hd, self.hd) * 0.01)
        self.out_dim = 2 * out + heads

    def forward(self, x0):
        o = [s(x0 * 2 * torch.sigmoid(g(x0[:, ctx]))) for s, g, ctx in zip(self.streams, self.gates, (self.ctx1, self.ctx2))]
        a, b = (t.view(t.shape[0], self.heads, self.hd) for t in o)
        bil = torch.einsum("bhi,hij,bhj->bh", a, self.bilinear, b)
        return torch.cat([o[0], o[1], bil], dim=1)


class RankMixer(nn.Module):
    """Small RankMixer (Zhu et al. 2025): x0 reordered by semantic group (user, context, item, target, dense, seq,
    other), split into T equal chunks, each projected to D by its own weights; L blocks of
    x = LN(x + TokenMix(x)), x = LN(x + PerTokenFFN(x)); TokenMix splits every token into T heads and regroups head h of
    all tokens into token h (parameter-free). Output: the T x D tokens flattened."""

    ORDER = ("user", "context", "item", "target", "dense", "seq", "other")

    def __init__(self, in_dim: int, segments, cfg: dict):
        super().__init__()
        T, D, L, mult = int(cfg.get("tokens", 8)), int(cfg.get("d", 64)), int(cfg.get("layers", 2)), int(cfg.get("ffn_mult", 4))
        if D % T:
            raise ValueError("RankMixer needs d divisible by tokens")
        order = [i for g in self.ORDER for i in _segment_index(segments, {g})]
        order += [i for i in range(in_dim) if i not in set(order)]
        chunk = math.ceil(in_dim / T)
        self.register_buffer("order", torch.tensor(order), persistent=False)
        self.T, self.D, self.chunk, self.pad = T, D, chunk, chunk * T - in_dim
        self.proj = nn.Parameter(torch.randn(T, chunk, D) * chunk ** -0.5)
        self.proj_b = nn.Parameter(torch.zeros(T, D))
        self.w1 = nn.ParameterList([nn.Parameter(torch.randn(T, D, mult * D) * D ** -0.5) for _ in range(L)])
        self.w2 = nn.ParameterList([nn.Parameter(torch.randn(T, mult * D, D) * (mult * D) ** -0.5) for _ in range(L)])
        self.ln1 = nn.ModuleList([nn.LayerNorm(D) for _ in range(L)])
        self.ln2 = nn.ModuleList([nn.LayerNorm(D) for _ in range(L)])
        self.out_dim = T * D

    def mix(self, x):  # [B, T, D] -> [B, T, D]: head h of every token -> token h
        B = x.shape[0]
        return x.view(B, self.T, self.T, self.D // self.T).transpose(1, 2).reshape(B, self.T, self.D)

    def forward(self, x0):
        x = F.pad(x0[:, self.order], (0, self.pad)).view(x0.shape[0], self.T, self.chunk)
        x = torch.einsum("btc,tcd->btd", x, self.proj) + self.proj_b
        for w1, w2, ln1, ln2 in zip(self.w1, self.w2, self.ln1, self.ln2):
            x = ln1(x + self.mix(x))
            x = ln2(x + torch.einsum("btf,tfd->btd", F.gelu(torch.einsum("btd,tdf->btf", x, w1)), w2))
        return x.flatten(1)


BACKBONES = {"dcn": Cross, "gdcn": Cross, "dcnmix": Cross, "mlp": Identity, "masknet": MaskNet, "finalmlp": FinalMLP,
             "rankmixer": RankMixer}

# ----------------------------------------------------------------------------------------------------------- gates


class GateNU(nn.Module):
    """PEPNet Gate NU (Chang et al. 2023): delta = gamma * sigmoid(W2 ReLU(W1 x)); W2 starts at zero so delta = gamma / 2
    = 1 and the gated model starts as the ungated one. LHUC (Swietojanski et al. 2016) is the same form with gamma 2."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64, gamma: float = 2.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.gamma = gamma

    def forward(self, x):
        return self.gamma * torch.sigmoid(self.net(x))


def run_tower(tower: nn.Sequential, x: torch.Tensor, gates=None, ctx=None) -> torch.Tensor:
    """An mlp() tower; with gates (one GateNU per hidden layer), every hidden activation is scaled by its gate (PPNet)."""
    if gates is None:
        return tower(x)
    k = 0
    for layer in tower:
        x = layer(x)
        if isinstance(layer, nn.ReLU):
            x = x * gates[k](ctx)
            k += 1
    return x


def tower_widths(tower: nn.Sequential) -> list[int]:
    return [layer.out_features for layer in tower if isinstance(layer, nn.Linear)]


# ---------------------------------------------------------------------------------------------- multi-task layers


class SingleTask(nn.Module):
    """One MLP tower and a logit: [B]."""

    def __init__(self, in_dim: int, n_tasks: int, cfg: dict, dropout: float, gate_ctx: int = 0, gate_cfg=None):
        super().__init__()
        self.tower, out = mlp(in_dim, cfg.get("hidden", (512, 256, 128)), dropout)
        self.head = nn.Linear(out, 1)
        self.tower_gates = None
        if gate_ctx:
            self.tower_gates = nn.ModuleList([GateNU(gate_ctx, w, int(gate_cfg.get("hidden", 64))) for w in tower_widths(self.tower)])

    def forward(self, x, ctx=None):
        return self.head(run_tower(self.tower, x, self.tower_gates, ctx)).squeeze(-1)


class MultiTask(nn.Module):
    """shared-bottom / MMoE / PLE (single CGC level) with a tower per task: [B, T] (kurec.models.mtl semantics)."""

    def __init__(self, in_dim: int, n_tasks: int, cfg: dict, dropout: float, gate_ctx: int = 0, gate_cfg=None):
        super().__init__()
        arch = cfg["type"]
        self.arch, self.n_tasks = arch, n_tasks
        n_experts, n_specific = int(cfg.get("n_experts", 4)), int(cfg.get("n_specific", 1))
        n_shared = 1 if arch == "shared" else n_experts
        experts = [mlp(in_dim, cfg.get("expert_hidden", (512, 256)), dropout) for _ in range(n_shared + (n_specific * n_tasks if arch == "ple" else 0))]
        self.experts = nn.ModuleList([e for e, _ in experts])
        out = experts[0][1]
        self.n_shared, self.n_specific = n_shared, n_specific
        if arch != "shared":
            n_gate = n_shared + (n_specific if arch == "ple" else 0)
            self.gates = nn.ModuleList([nn.Linear(in_dim, n_gate) for _ in range(n_tasks)])
        towers = [mlp(out, cfg.get("tower_hidden", (128,)), dropout) for _ in range(n_tasks)]
        self.towers = nn.ModuleList([t for t, _ in towers])
        self.heads = nn.ModuleList([nn.Linear(towers[0][1], 1) for _ in range(n_tasks)])
        self.esmm = {int(k): int(v) for k, v in (cfg.get("esmm") or {}).items()}
        self.tower_gates = None
        if gate_ctx:  # PPNet: per task, one gate per tower hidden layer
            hid = int(gate_cfg.get("hidden", 64))
            self.tower_gates = nn.ModuleList([nn.ModuleList([GateNU(gate_ctx, w, hid) for w in tower_widths(t)]) for t in self.towers])

    def _expert_ids(self, task: int) -> list[int]:
        shared = list(range(self.n_shared))
        if self.arch != "ple":
            return shared
        start = self.n_shared + task * self.n_specific
        return list(range(start, start + self.n_specific)) + shared

    def mix(self, x):
        outs = [e(x) for e in self.experts]
        if self.arch == "shared":
            return [(None, outs[0])] * self.n_tasks
        mixed = []
        for t in range(self.n_tasks):
            g = torch.softmax(self.gates[t](x), dim=-1)
            stack = torch.stack([outs[i] for i in self._expert_ids(t)], dim=1)
            mixed.append((g, (g.unsqueeze(-1) * stack).sum(1)))
        return mixed

    def forward(self, x, ctx=None):
        gates = self.tower_gates if self.tower_gates is not None else [None] * self.n_tasks
        logits = [self.heads[t](run_tower(self.towers[t], h, gates[t], ctx)).squeeze(-1) for t, (_, h) in enumerate(self.mix(x))]
        for child, parent in self.esmm.items():  # logit of p_parent * p_child|parent, in log space
            log_p = (F.logsigmoid(logits[parent]) + F.logsigmoid(logits[child])).clamp(max=-1e-7)
            logits[child] = log_p - torch.log1p(-torch.exp(log_p))
        return torch.stack(logits, dim=1)


def expert(in_dim: int, hidden, dropout: float, act: str = "relu") -> tuple[nn.Sequential, int]:
    """An expert MLP; act swish_bn = Linear -> BatchNorm -> Swish per layer (HoME's fix for dead ReLU experts)."""
    if act == "relu":
        return mlp(in_dim, hidden, dropout)
    layers = []
    for h in hidden:
        layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)]
        in_dim = h
    return nn.Sequential(*layers), in_dim


class Extraction(nn.Module):
    """Generalised PLE (Tang et al. 2020) for the multi-task ablations:

    levels    stacked CGC levels; below the last, a shared gate over all experts feeds the next level's shared path
    groups    HoME-lite (Wang et al. 2024): task groups (e.g. [[click, lv], [like, follow]]) with n_group experts per
              group; a task gates over its specific, its group's and the global shared experts
    expert_act  "swish_bn" for BN + Swish experts (HoME)
    task_emb  STEM-lite (Su et al. 2023): tasks with their own embedding tables; the extra vector is appended to the
              task's input at level 1; other tasks see those experts only through a stop-gradient (all-forward,
              task-specific-backward), so the tables receive that task's gradient only
    """

    def __init__(self, in_dim: int, n_tasks: int, cfg: dict, dropout: float, gate_ctx: int = 0, gate_cfg=None,
                 task_in_dims=None):
        super().__init__()
        self.n_tasks, self.levels = n_tasks, int(cfg.get("levels", 1))
        n_shared, n_specific = int(cfg.get("n_experts", 2)), int(cfg.get("n_specific", 1))
        self.groups = [list(g) for g in (cfg.get("groups") or [])]
        n_group = int(cfg.get("n_group", 1)) if self.groups else 0
        hidden, act = cfg.get("expert_hidden", (512, 256)), cfg.get("expert_act", "relu")
        task_in = [in_dim + d for d in (task_in_dims or [0] * n_tasks)]
        self.stop_tasks = {t for t, d in enumerate(task_in_dims or []) if d}  # AFTB: their experts reach others detached
        self.experts, self.gates, self.shared_gates, self._ids = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), []
        out = None
        for lv in range(self.levels):
            t_in = task_in if lv == 0 else [out] * n_tasks
            s_in = in_dim if lv == 0 else out
            ids = {"task": [], "group": [], "shared": []}
            level = nn.ModuleList()

            def add(d):
                nonlocal out
                e, out = expert(d, hidden, dropout, act)
                level.append(e)
                return len(level) - 1

            for t in range(n_tasks):
                ids["task"].append([add(t_in[t]) for _ in range(n_specific)])
            for _ in self.groups:
                ids["group"].append([add(s_in) for _ in range(n_group)])
            ids["shared"] = [add(s_in) for _ in range(n_shared)]
            self.experts.append(level)
            self._ids.append(ids)
            self.gates.append(nn.ModuleList([nn.Linear(t_in[t], len(self.task_expert_ids(lv, t))) for t in range(n_tasks)]))
            if lv < self.levels - 1:
                self.shared_gates.append(nn.Linear(s_in, len(level)))
        towers = [mlp(out, cfg.get("tower_hidden", (128,)), dropout) for _ in range(n_tasks)]
        self.towers = nn.ModuleList([t for t, _ in towers])
        self.heads = nn.ModuleList([nn.Linear(towers[0][1], 1) for _ in range(n_tasks)])
        self.tower_gates = None
        if gate_ctx:
            hid = int(gate_cfg.get("hidden", 64))
            self.tower_gates = nn.ModuleList([nn.ModuleList([GateNU(gate_ctx, w, hid) for w in tower_widths(t)]) for t in self.towers])

    def shared_ids(self, lv: int) -> list[int]:
        return self._ids[lv]["shared"]

    def task_expert_ids(self, lv: int, t: int) -> list[int]:
        ids = self._ids[lv]
        group = [i for k, g in enumerate(self.groups) if t in g for i in ids["group"][k]]
        return ids["task"][t] + group + ids["shared"]

    def mix(self, x, task_extra=None):
        task_x = [x if task_extra is None or task_extra[t] is None else torch.cat([x, task_extra[t]], dim=1) for t in range(self.n_tasks)]
        shared_x = x
        gates_out = []
        for lv in range(self.levels):
            level, ids = self.experts[lv], self._ids[lv]
            outs = {}
            for t in range(self.n_tasks):
                for i in ids["task"][t]:
                    outs[i] = level[i](task_x[t])
            for i in [i for g in ids["group"] for i in g] + ids["shared"]:
                outs[i] = level[i](shared_x)
            new_task_x = []
            gates_out = []
            for t in range(self.n_tasks):
                g = torch.softmax(self.gates[lv][t](task_x[t]), dim=-1)
                stack = torch.stack([outs[i] for i in self.task_expert_ids(lv, t)], dim=1)
                new_task_x.append((g.unsqueeze(-1) * stack).sum(1))
                gates_out.append(g)
            if lv < self.levels - 1:
                g = torch.softmax(self.shared_gates[lv](shared_x), dim=-1)
                own = {i: t for t in self.stop_tasks for i in ids["task"][t]}
                stack = torch.stack([outs[i].detach() if i in own else outs[i] for i in range(len(level))], dim=1)
                shared_x = (g.unsqueeze(-1) * stack).sum(1)
            task_x = new_task_x
        return list(zip(gates_out, task_x))

    def forward(self, x, ctx=None, task_extra=None):
        gates = self.tower_gates if self.tower_gates is not None else [None] * self.n_tasks
        mixed = self.mix(x, task_extra)
        return torch.stack([self.heads[t](run_tower(self.towers[t], h, gates[t], ctx)).squeeze(-1) for t, (_, h) in enumerate(mixed)], dim=1)


EXTENDED_KEYS = ("levels", "groups", "expert_act", "task_emb")


def mtl_layer(cfg: dict):
    """The ple type uses the generalised Extraction only when an extension is configured; plain ple stays MultiTask,
    which reproduces kurec.models.mtl."""
    if cfg["type"] == "ple" and any(cfg.get(k) not in (None, 1, "relu", [], False) for k in EXTENDED_KEYS):
        return Extraction
    return MTL_LAYERS[cfg["type"]]


MTL_LAYERS = {"single": SingleTask, "shared": MultiTask, "mmoe": MultiTask, "ple": MultiTask}

# ---------------------------------------------------------------------------------------------------------- model


class RankModel(nn.Module):
    def __init__(self, base_fields: list[str], cardinalities, n_dense: int, item_cardinalities, events: dict, spec: dict,
                 n_tasks: int = 1, ptr_cols: dict | None = None, dense_names=None, gate_id_cardinalities=None):
        """events: {stream: {"items": [E, n_item_fields], "fb": [E], "time": [E] (optional)}};
        ptr_cols: {stream: (lo column, hi column)} of the ptr input; gate_id_cardinalities: {field: n} of the id fields
        appended to cat after the item fields, embedded only for the gate (e.g. user_id for LHUC / PPNet).

        gate = {"type": lhuc | ppnet | pepnet, "inputs": [...], "hidden": 64}: lhuc scales x0 element-wise
        (EPNet / LHUC), ppnet scales every task-tower hidden layer (PPNet), pepnet does both. The gate input is the
        concatenation (gradient stopped) of: segment groups (user, context, item, target, dense, seq), field or
        segment names, "dense:<column>", "id:<field>" (own embedding) and "x0"."""
        super().__init__()
        dim, dropout = int(spec.get("dim", 16)), float(spec.get("dropout", 0.1))
        self.n_base, self.n_item = len(cardinalities), len(item_cardinalities)
        self.ptr_cols = dict(ptr_cols or {"all": (0, 1), "clicked": (2, 3)})
        self.emb = FieldEmbedding(list(cardinalities), dim)
        self.item_emb = FieldEmbedding(list(item_cardinalities), dim)
        item_dim = len(item_cardinalities) * dim
        segments, at = [], 0
        for name in base_fields:
            segments.append((name, at, at + dim, field_group(name)))
            at += dim
        segments.append(("dense", at, at + n_dense, "dense"))
        at += n_dense
        segments.append(("target", at, at + item_dim, "target"))
        at += item_dim
        self.seq = nn.ModuleList()
        for k, cfg in enumerate(spec.get("seq", [])):
            mod = SEQ_MODULES[cfg["type"]](cfg, dim, item_dim)
            self.seq.append(mod)
            segments.append((f"seq{k}:{cfg['type']}", at, at + mod.out_dim, "seq"))
            at += mod.out_dim
        for stream, ev in events.items():
            self.register_buffer(f"ev_items_{stream}", torch.as_tensor(ev["items"], dtype=torch.int32), persistent=False)
            self.register_buffer(f"ev_fb_{stream}", torch.as_tensor(ev["fb"], dtype=torch.int32), persistent=False)
            if ev.get("time") is not None:
                self.register_buffer(f"ev_time_{stream}", torch.as_tensor(ev["time"], dtype=torch.int64), persistent=False)
        self.segments, self.in_dim = segments, at
        bb = dict(spec.get("backbone") or {"type": "dcn", "layers": 3})
        self.backbone = BACKBONES[bb["type"]](at, segments, bb)
        gate = dict(spec.get("gate") or {})
        self.gate_type, ctx_dim = gate.get("type"), 0
        if self.gate_type:
            dense_names = list(dense_names or [])
            self.gate_ids = list(gate_id_cardinalities or {})
            self.gate_id_emb = FieldEmbedding(list((gate_id_cardinalities or {}).values()), dim) if self.gate_ids else None
            cols = []
            for name in gate.get("inputs", ["user", "context"]):
                if name == "x0":
                    cols += range(at)
                elif name.startswith("dense:"):
                    dseg = next(sg for sg in segments if sg[0] == "dense")
                    cols.append(dseg[1] + dense_names.index(name[6:]))
                elif not name.startswith("id:"):
                    hit = [i for sg in segments if name in (sg[0], sg[3]) for i in range(sg[1], sg[2])]
                    if not hit:
                        raise ValueError(f"unknown gate input {name!r}")
                    cols += hit
            self.register_buffer("gate_cols", torch.tensor(cols, dtype=torch.long), persistent=False)
            ctx_dim = len(cols) + len(self.gate_ids) * dim
            if self.gate_type in ("lhuc", "pepnet"):
                self.x0_gate = GateNU(ctx_dim, at, int(gate.get("hidden", 64)))
        m = dict(spec.get("mtl") or {"type": "single"})
        tower_ctx = ctx_dim if self.gate_type in ("ppnet", "pepnet") else 0
        layer = mtl_layer(m)
        if layer is Extraction:
            # STEM-lite: own embedding tables (base + target item fields) for the listed tasks
            te = m.get("task_emb") or []
            te = list(range(n_tasks)) if te is True else [int(t) for t in te]
            self.task_emb_tasks = te
            self.task_emb = nn.ModuleList([FieldEmbedding(list(cardinalities) + list(item_cardinalities), dim) for _ in te])
            extra = [(self.n_base + self.n_item) * dim if t in te else 0 for t in range(n_tasks)]
            self.mtl = layer(self.backbone.out_dim, n_tasks, m, dropout, gate_ctx=tower_ctx, gate_cfg=gate, task_in_dims=extra)
        else:
            self.mtl = layer(self.backbone.out_dim, n_tasks, m, dropout, gate_ctx=tower_ctx, gate_cfg=gate)
        longest = max([getattr(s, "len", 0) for s in self.seq] + [1])
        self.predict_batch_size = int(min(1 << 16, max(1024, (1 << 20) // longest)))

    def encode(self, cat, dense, ptr) -> torch.Tensor:
        """x0: [B, in_dim]."""
        q = self.item_emb(cat[:, self.n_base:self.n_base + self.n_item]).flatten(1)
        parts = [self.emb(cat[:, :self.n_base]).flatten(1), dense, q]
        if len(self.seq):
            hist = History(self, ptr)
            parts += [mod(self, q, hist) for mod in self.seq]
        return torch.cat(parts, dim=1)

    def gate_context(self, x0, cat):
        parts = [x0.detach()[:, self.gate_cols]]
        if self.gate_id_emb is not None:
            parts.append(self.gate_id_emb(cat[:, self.n_base + self.n_item:]).flatten(1))
        return torch.cat(parts, dim=1)

    def task_inputs(self, cat):
        if not getattr(self, "task_emb_tasks", None):
            return None
        out = [None] * self.mtl.n_tasks
        for t, emb in zip(self.task_emb_tasks, self.task_emb):
            out[t] = emb(cat[:, :self.n_base + self.n_item]).flatten(1)
        return out

    def forward(self, cat, dense, ptr):
        x0 = self.encode(cat, dense, ptr)
        ctx = None
        if self.gate_type:
            ctx = self.gate_context(x0, cat)
            if self.gate_type in ("lhuc", "pepnet"):
                x0 = x0 * self.x0_gate(ctx)
        z = self.backbone(x0)
        if isinstance(self.mtl, Extraction):
            return self.mtl(z, ctx, self.task_inputs(cat))
        return self.mtl(z) if ctx is None else self.mtl(z, ctx)

    @torch.no_grad()
    def gate_weights(self, cat, dense, ptr) -> torch.Tensor:
        return torch.stack([g for g, _ in self.mtl.mix(self.backbone(self.encode(cat, dense, ptr)))])


def build_model(base_fields, cardinalities, n_dense: int, item_cardinalities, events: dict, spec: dict, n_tasks: int = 1,
                seed: int = 0, ptr_cols=None, dense_names=None, gate_id_cardinalities=None) -> RankModel:
    torch.manual_seed(seed)
    return RankModel(list(base_fields), list(cardinalities), n_dense, list(item_cardinalities), events, spec, n_tasks, ptr_cols,
                     dense_names, gate_id_cardinalities)


def gate_id_fields(spec: dict) -> list[str]:
    """Id fields a config's gate embeds itself ("id:<field>" inputs), in order; they follow the item fields in cat."""
    return [n[3:] for n in ((spec.get("gate") or {}).get("inputs") or []) if n.startswith("id:")]
