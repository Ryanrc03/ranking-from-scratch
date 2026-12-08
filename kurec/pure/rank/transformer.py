"""Transformer parts of the Pure ranker (docs/RANK3_TRANSFORMER.zh-CN.md). Three places to put self-attention:

  SeqTransformer    the "hist" group: the user's event sequence and the candidate -> one field vector
                    (BST, Chen et al. 2019; early fusion as in TransAct, Xia et al. 2023)
  FieldTransformer  the cross part: self-attention over the field tokens (AutoInt, Song et al. 2019)
  Unified           one stack over the event tokens and the field tokens (a small OneTrans, Zhang et al. 2025)

All of them use the same pre-LN encoder. own_ffn gives every feature token its own feed-forward net (the event tokens of
the unified stack keep sharing one), as OneTrans and RankMixer do for heterogeneous features. Sequences arrive most recent first with a validity mask; attention masks are
boolean "may attend" tensors [B, queries, keys] (or [B, 1, keys] when every query sees the same keys).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from kurec.pure.rank.mixer import TokenLinear


class Block(nn.Module):
    """x + Attention(LN(x)), then x + FFN(LN(x)). own: the last `own` tokens each have a feed-forward net of their own;
    rest: there are tokens before them, which share one."""

    def __init__(self, d: int, heads: int, ff: int, dropout: float, own: int = 0, rest: bool = True):
        super().__init__()
        if d % heads:
            raise ValueError(f"width {d} is not a multiple of {heads} heads")
        self.heads, self.p = heads, dropout
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.own = own
        if rest or not own:
            self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))
        if own:
            self.own1, self.own2 = TokenLinear(own, d, ff * d), TokenLinear(own, ff * d, d)
        self.drop = nn.Dropout(dropout)

    def feed_forward(self, y):
        if not self.own:
            return self.ff(y)
        o = self.own2(F.gelu(self.own1(y[:, -self.own:])))
        return torch.cat([self.ff(y[:, :-self.own]), o], 1) if y.shape[1] > self.own else o

    def qkv_heads(self, x):
        """Queries, keys and values, each [B, heads, L, d / heads]."""
        B, L, d = x.shape
        return self.qkv(self.n1(x)).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)

    def forward(self, x, allow):
        B, L, d = x.shape
        q, k, v = self.qkv_heads(x)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow[:, None], dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.feed_forward(self.n2(x)))

    def weights(self, x, allow):
        """[B, heads, L, L] attention weights of the forward pass (for analysis; forward never builds them)."""
        q, k, _ = self.qkv_heads(x)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        return torch.softmax(s.masked_fill(~allow[:, None], float("-inf")), dim=-1)


class Encoder(nn.Module):
    def __init__(self, d: int, layers: int, heads: int, ff: int, dropout: float, own: int = 0, rest: bool = True):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d, heads, ff, dropout, own, rest) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, x, allow):
        """x [B, L, d]; allow [B, L or 1, L] bool. Every token may attend to itself: a query without any key would
        be NaN, and the states of padded tokens are never read."""
        allow = allow | torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        for block in self.blocks:
            x = block(x, allow)
        return self.norm(x)

    @torch.no_grad()
    def attention(self, x, allow) -> list[torch.Tensor]:
        """Attention weights [B, heads, L, L] of every layer, for the same inputs as forward."""
        allow = allow | torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        out = []
        for block in self.blocks:
            out.append(block.weights(x, allow))
            x = block(x, allow)
        return out


class SeqTransformer(nn.Module):
    """h [B, n, dim] events (most recent first), q [B, dim] candidate, mask [B, n] -> [B, dim].

    mode target  the candidate is one more token in front of the events; the output is its final state
         din     self-attention among the events, then `pool` (DIN target attention) over the encoded events
         early   the candidate is concatenated to every event before the encoder; masked mean of the outputs
         pool    the candidate is not used at all: masked mean of the encoded events (with 0 layers: the mean of the
                 projected event tokens). The control for "does the sequence part need to see the candidate"
    pos: a learned embedding of the event's recency rank (row 0 belongs to the candidate token).
    isolate: every token attends to itself only, so the block is a per-token MLP: with mode early the output is the
    mean over events of one function of (event, candidate), the control for what attention among events adds."""

    def __init__(self, dim: int, n: int, mode: str, d_model: int, layers: int, heads: int, ff: int, dropout: float,
                 pos: bool, pool: nn.Module | None = None, isolate: bool = False):
        super().__init__()
        self.isolate = isolate
        if mode not in ("target", "din", "early", "pool"):
            raise ValueError(f"unknown tf_mode {mode!r}")
        self.mode = mode
        self.inp = nn.Linear(2 * dim if mode == "early" else dim, d_model)
        self.pos = nn.Embedding(n + 1, d_model) if pos else None
        if pos:
            nn.init.normal_(self.pos.weight, std=0.02)
        self.enc = Encoder(d_model, layers, heads, ff, dropout)
        self.out = nn.Linear(d_model, dim)
        if mode == "target":
            self.cand = nn.Parameter(torch.zeros(d_model))  # marks the candidate token (it has no feedback, no gap)
        if mode == "din":
            self.pool = pool

    def tokens(self, h, q, mask):
        """Encoder input [B, L, d_model] and key mask [B, L]; in target mode the candidate is token 0."""
        n = h.shape[1]
        x = self.inp(torch.cat([h, q[:, None, :].expand_as(h)], -1) if self.mode == "early" else h)
        if self.pos is not None:
            x = x + self.pos.weight[1:n + 1]
        if self.mode == "target":
            c = self.inp(q) + self.cand + (self.pos.weight[0] if self.pos is not None else 0.0)
            x = torch.cat([c[:, None, :], x], 1)
            mask = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        return x, mask

    @torch.no_grad()
    def candidate_attention(self, h, q, mask) -> torch.Tensor:
        """Target mode: [B, layers, heads, 1 + n] weights of the candidate token over itself and the events."""
        x, m = self.tokens(h, q, mask)
        return torch.stack([w[:, :, 0] for w in self.enc.attention(x, m[:, None, :])], 1)

    def forward(self, h, q, mask):
        x, m = self.tokens(h, q, mask)
        allow = torch.zeros_like(m[:, None, :]) if self.isolate else m[:, None, :]  # the encoder adds the diagonal
        if self.mode == "target":
            return self.out(self.enc(x, allow)[:, 0])
        y = self.out(self.enc(x, allow))
        if self.mode == "din":
            return self.pool(y, q, mask)
        m = mask.unsqueeze(-1).to(y.dtype)
        return (y * m).sum(1) / m.sum(1).clamp(min=1.0)


def split_sizes(groups: list[int], cap: int) -> list[int]:
    """Field counts per token: every group is one token, groups above `cap` fields are cut into near-equal parts."""
    out = []
    for g in groups:
        k = math.ceil(g / cap)
        out += [g // k + (j < g % k) for j in range(k)]
    return out


class Tokenizer(nn.Module):
    """[B, F, dim] field vectors -> [B, n_tokens, d_model].

    field: one token per field, a shared projection plus one bias per field (the feature tokenizer of FT-Transformer)
    group: one token per feature group, each with its own projection of its concatenated fields (RankMixer, OneTrans)"""

    def __init__(self, groups: list[int], dim: int, d_model: int, kind: str, cap: int):
        super().__init__()
        if kind not in ("field", "group"):
            raise ValueError(f"unknown xf_tokens {kind!r}")
        self.kind = kind
        if kind == "field":
            self.n_tokens = sum(groups)
            self.proj = nn.Linear(dim, d_model)
            self.bias = nn.Parameter(torch.zeros(self.n_tokens, d_model))
        else:
            self.sizes = split_sizes(groups, cap)
            self.n_tokens = len(self.sizes)
            self.proj = nn.ModuleList(nn.Linear(s * dim, d_model) for s in self.sizes)

    def forward(self, e):
        if self.kind == "field":
            return self.proj(e) + self.bias
        return torch.stack([p(x.flatten(1)) for p, x in zip(self.proj, e.split(self.sizes, dim=1))], 1)


class FieldTransformer(nn.Module):
    """Self-attention over the field tokens; the output is all token states, flattened."""

    def __init__(self, groups: list[int], dim: int, d_model: int, layers: int, heads: int, ff: int, dropout: float,
                 tokens: str, cap: int, own_ffn: bool = False):
        super().__init__()
        self.tok = Tokenizer(groups, dim, d_model, tokens, cap)
        self.enc = Encoder(d_model, layers, heads, ff, dropout, self.tok.n_tokens if own_ffn else 0, rest=False)
        self.out_dim = self.tok.n_tokens * d_model

    def forward(self, e):
        x = self.tok(e)
        return self.enc(x, torch.ones(x.shape[0], 1, x.shape[1], dtype=torch.bool, device=x.device)).flatten(1)


def unified_allow(mask: torch.Tensor, n_ns: int, causal: bool) -> torch.Tensor:
    """May-attend mask of a stack of n event tokens (most recent first, validity `mask` [B, n]) followed by n_ns
    feature tokens. Padded events are never keys.
    full:   [B, 1, n + n_ns], every token sees every valid token
    causal: [B, n + n_ns, n + n_ns], an event sees itself and older events only (never a feature token, so its state
            does not depend on the candidate); a feature token sees every valid event and every feature token."""
    B, n = mask.shape
    key = torch.cat([mask, torch.ones(B, n_ns, dtype=torch.bool, device=mask.device)], 1)
    if not causal:
        return key[:, None, :]
    L = n + n_ns
    rule = torch.ones(L, L, dtype=torch.bool, device=mask.device)
    rule[:n, :n] = torch.ones(n, n, dtype=torch.bool, device=mask.device).triu()  # older events have larger indices
    rule[:n, n:] = False
    return rule[None] & key[:, None, :]


class Unified(nn.Module):
    """One encoder over [event tokens, feature tokens]; the output is the feature-token states, flattened."""

    def __init__(self, groups: list[int], dim: int, n: int, d_model: int, layers: int, heads: int, ff: int,
                 dropout: float, tokens: str, cap: int, pos: bool, causal: bool, own_ffn: bool = False):
        super().__init__()
        self.tok = Tokenizer(groups, dim, d_model, tokens, cap)
        self.seq_in = nn.Linear(dim, d_model)
        self.pos = nn.Embedding(n, d_model) if pos else None
        if pos:
            nn.init.normal_(self.pos.weight, std=0.02)
        self.enc = Encoder(d_model, layers, heads, ff, dropout, self.tok.n_tokens if own_ffn else 0)
        self.causal = causal
        self.out_dim = self.tok.n_tokens * d_model

    def states(self, e, h, mask):
        """[B, n + n_tokens, d_model]: event states first."""
        s = self.seq_in(h)
        if self.pos is not None:
            s = s + self.pos.weight[:h.shape[1]]
        return self.enc(torch.cat([s, self.tok(e)], 1), unified_allow(mask, self.tok.n_tokens, self.causal))

    def forward(self, e, h, mask):
        return self.states(e, h, mask)[:, h.shape[1]:].flatten(1)
