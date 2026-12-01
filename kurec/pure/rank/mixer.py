"""A RankMixer-style token backbone for the Pure ranker (docs/RANK4_LHUC_MIXER.zh-CN.md; Zhu et al. 2025).

The field embeddings, concatenated in the order of their feature groups, are cut into T equal chunks and every chunk is
projected to a token of width D by its own weights (or, with `sizes`, into the listed slices: one token per feature
group, so that e.g. the sequence vector is a token of its own). A block is

    S  = LN(X + Mix(X))        mix:  token  parameter-free token mixing (RankMixer)
    X' = LN(S + FFN(S))              attn   multi-head self-attention with shared Q / K / V
                                     none   no exchange between the tokens (this sub-layer is skipped)
                               ffn:  token  one feed-forward net per token (RankMixer's per-token FFN)
                                     shared one feed-forward net for all tokens (a plain transformer)

so (token, token) is RankMixer, (attn, shared) a post-LN transformer over the same tokens, and the other two
combinations separate "how the tokens exchange information" from "whether they share parameters".
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class TokenLinear(nn.Module):
    """x [B, T, d_in] -> [B, T, d_out] with one weight matrix and bias per token, each initialised like nn.Linear."""

    def __init__(self, tokens: int, d_in: int, d_out: int):
        super().__init__()
        bound = d_in ** -0.5
        self.w = nn.Parameter(torch.empty(tokens, d_in, d_out).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(tokens, d_out).uniform_(-bound, bound))

    def forward(self, x):
        return torch.einsum("bti,tio->bto", x, self.w) + self.b


def token_mix(x: torch.Tensor) -> torch.Tensor:
    """[B, T, D] -> [B, T, D]: every token is split into T heads and head h of all tokens becomes token h."""
    B, T, D = x.shape
    if D % T:
        raise ValueError(f"token mixing needs a width divisible by the number of tokens, got {D} and {T}")
    return x.view(B, T, T, D // T).transpose(1, 2).reshape(B, T, D)


class MixBlock(nn.Module):
    def __init__(self, tokens: int, d: int, mix: str, ffn: str, ff: int, heads: int):
        super().__init__()
        if mix not in ("token", "attn", "none") or ffn not in ("token", "shared"):
            raise ValueError(f"unknown mx_mix {mix!r} / mx_ffn {ffn!r}")
        if mix == "token" and d % tokens or mix == "attn" and d % heads:
            raise ValueError(f"width {d} must be divisible by the {tokens} tokens (token mixing) / the {heads} heads (attn)")
        self.mix, self.heads = mix, heads
        if mix != "none":
            self.n1 = nn.LayerNorm(d)
        if mix == "attn":
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        make = (lambda a, b: TokenLinear(tokens, a, b)) if ffn == "token" else nn.Linear
        self.ff1, self.ff2, self.n2 = make(d, ff * d), make(ff * d, d), nn.LayerNorm(d)

    def attend(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, d))

    def forward(self, x):
        if self.mix != "none":
            x = self.n1(x + (token_mix(x) if self.mix == "token" else self.attend(x)))
        return self.n2(x + self.ff2(F.gelu(self.ff1(x))))


class Mixer(nn.Module):
    """x0 [B, n_in] (the concatenated fields) -> [B, out_dim]: the mean of the T token states, or all of them (flat).
    sizes: widths of consecutive slices of x0, one token each, instead of `tokens` equal chunks."""

    def __init__(self, n_in: int, tokens: int, d: int, layers: int, mix: str, ffn: str, ff: int, heads: int, pool: str,
                 sizes: list[int] | None = None):
        super().__init__()
        if pool not in ("mean", "flat"):
            raise ValueError(f"unknown mx_pool {pool!r}")
        if sizes is None:
            sizes = [math.ceil(n_in / tokens)] * tokens  # the last chunk reads past the end: zeros
        elif sum(sizes) != n_in:
            raise ValueError(f"the token sizes {sizes} do not cover the {n_in} inputs")
        tokens = len(sizes)
        self.T, self.chunk, self.pool = tokens, max(sizes), pool
        index = torch.full((tokens, self.chunk), n_in)  # n_in is the zero column tokens() appends
        for k, (a, n) in enumerate(zip(torch.tensor([0] + sizes[:-1]).cumsum(0).tolist(), sizes)):
            index[k, :min(n, n_in - a)] = torch.arange(a, min(a + n, n_in))
        self.register_buffer("index", index, persistent=False)
        self.tok = TokenLinear(tokens, self.chunk, d)
        self.blocks = nn.ModuleList(MixBlock(tokens, d, mix, ffn, ff, heads) for _ in range(layers))
        self.out_dim = d if pool == "mean" else tokens * d

    def tokens(self, x0):
        return self.tok(F.pad(x0, (0, 1))[:, self.index])

    def states(self, x0):
        """[B, T, D] token states after the last block."""
        x = self.tokens(x0)
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, x0):
        x = self.states(x0)
        return x.mean(1) if self.pool == "mean" else x.flatten(1)
