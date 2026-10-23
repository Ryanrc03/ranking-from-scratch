"""DCN-v2 plus the user's behaviour sequence (docs/DIN_SEQ.zh-CN.md §3).

Inputs: cat = [base F1 fields ..., target item fields ...], dense, ptr = [lo, hi) into the event store (kurec.seq).
The event store (item indices per event + feedback code) lives on the model as non-persistent buffers, so a batch only
carries two pointers and the last seq_len events are gathered on the device; nothing (samples x seq_len) is ever stored.
Item fields (e.g. video_id, author_id, tag_first) have one embedding table shared by the target and the history.

pooling:
  none  target item embedding only (control: what the shared item embeddings add without any history)
  mean  masked mean of history elements [item, feedback]
  din   DIN target attention (Zhou et al. 2018): w_i = MLP([q, h_i, q - h_i, q * h_i, fb_i]), sum_i w_i [h_i, fb_i];
        weights are not softmax-normalised (as in the paper), so the pooled vector also carries how much matched.
"""
from __future__ import annotations

import torch
from torch import nn

from kurec.models.deep import CrossLayer, FieldEmbedding, mlp
from kurec.seq import history_index

N_FEEDBACK = 9  # kurec.seq fb codes 1..8, 0 = padding


def mean_pool(v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[B, N, D], [B, N] -> [B, D]; zero for an empty history."""
    m = mask.unsqueeze(-1).to(v.dtype)
    return (v * m).sum(1) / m.sum(1).clamp(min=1.0)


class SeqDCN(nn.Module):
    def __init__(self, cardinalities, n_dense, item_cardinalities, hist_items, hist_fb, pooling="din", seq_len=50, dim=16,
                 hidden=(512, 256, 128), dropout=0.1, n_cross=3, attn_hidden=(64, 32), single_head=True):
        """single_head=False leaves out the tower and head; kurec.models.mtl puts its own heads on encode()."""
        super().__init__()
        if pooling not in ("none", "mean", "din"):
            raise ValueError(f"unknown pooling {pooling!r}")
        self.n_base, self.pooling, self.seq_len = len(cardinalities), pooling, seq_len
        # deep.predict caps its batch at this: the attention input is [B, seq_len, 4 * item_dim + dim] floats
        self.predict_batch_size = int(min(1 << 16, max(1024, (1 << 20) // max(seq_len, 1))))
        self.emb = FieldEmbedding(cardinalities, dim)
        self.item_emb = FieldEmbedding(item_cardinalities, dim)
        item_dim = len(item_cardinalities) * dim
        in_dim = len(cardinalities) * dim + n_dense + item_dim
        if pooling != "none":
            self.fb_emb = nn.Embedding(N_FEEDBACK, dim, padding_idx=0)
            nn.init.normal_(self.fb_emb.weight, std=0.01)
            in_dim += item_dim + dim
        if pooling == "din":
            att, out = mlp(4 * item_dim + dim, attn_hidden, 0.0)
            self.attention = nn.Sequential(att, nn.Linear(out, 1))
        self.register_buffer("hist_items", torch.as_tensor(hist_items, dtype=torch.int32), persistent=False)
        self.register_buffer("hist_fb", torch.as_tensor(hist_fb, dtype=torch.int32), persistent=False)
        self.cross = nn.ModuleList([CrossLayer(in_dim) for _ in range(n_cross)])
        self.in_dim = in_dim
        if single_head:
            self.tower, out = mlp(in_dim, hidden, dropout)
            self.head = nn.Linear(out, 1)

    def pooled_history(self, q: torch.Tensor, ptr: torch.Tensor) -> torch.Tensor:
        idx, mask = history_index(ptr[:, 0], ptr[:, 1], self.seq_len)
        h = self.item_emb(self.hist_items[idx].long()).flatten(2)  # [B, N, item_dim]
        e = torch.cat([h, self.fb_emb(self.hist_fb[idx].long())], dim=-1)
        if self.pooling == "mean":
            return mean_pool(e, mask)
        qe = q.unsqueeze(1).expand_as(h)
        w = self.attention(torch.cat([qe, h, qe - h, qe * h, e[..., h.shape[-1]:]], dim=-1)).squeeze(-1)
        return (w * mask).unsqueeze(-1).mul(e).sum(1)

    def encode(self, cat, dense, ptr) -> torch.Tensor:
        """[B, in_dim]: embeddings, target item, pooled history, then the cross layers."""
        q = self.item_emb(cat[:, self.n_base:]).flatten(1)
        parts = [self.emb(cat[:, :self.n_base]).flatten(1), dense, q]
        if self.pooling != "none":
            parts.append(self.pooled_history(q, ptr))
        x0 = torch.cat(parts, dim=1)
        x = x0
        for layer in self.cross:
            x = layer(x0, x)
        return x

    def forward(self, cat, dense, ptr):
        return self.head(self.tower(self.encode(cat, dense, ptr))).squeeze(-1)


def build_model(cardinalities, n_dense: int, item_cardinalities, hist_items, hist_fb, seed: int = 0, **kw) -> SeqDCN:
    torch.manual_seed(seed)
    return SeqDCN(list(cardinalities), n_dense, list(item_cardinalities), hist_items, hist_fb, **kw)
