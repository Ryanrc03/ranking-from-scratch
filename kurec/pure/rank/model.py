"""Multi-task ranker for KuaiRand-Pure. Every input is a field vector of the same width (attribute codes, counter
codes, ids, the mean-pooled click history), so the same fields feed each interaction part:

  cross = none     x0 = concat(fields)
          fm       no deep part: logit_t = b_t + first-order_t + h_t . BI, BI = 0.5 * ((sum v)^2 - sum v^2) in R^dim.
                   h_t starts as all ones, which is exactly FM (Rendle 2010); it is the only task-specific second-order part
          deepfm   FM terms added to the deep logits (Guo et al. 2017)
          dcn      cross layers x_{l+1} = x0 * (x_l . w) + b + x_l (Wang et al. 2017)
          dcnm     x_{l+1} = x0 * (W x_l + b) + x_l (DCN-M / DCN-v2, Wang et al. 2021); cross_rank > 0 factorises W
  cross_mode = stacked (cross output feeds the multi-task part) or parallel (cross output is concatenated to every tower input)
  mtl = shared (one bottom MLP), mmoe (experts + a softmax gate per task), ple (one CGC layer: task-specific + shared experts)

expo_head adds one more logit, trained to tell exposure rows from sampled unexposed pairs. The feedback heads are then
trained on exposure rows only, and p(feedback and exposed) = p(feedback | exposed) * p(exposed)^expo_alpha is the score
for pairs the old system did not choose (random exposures, retrieval candidates), as in ESMM (Ma et al. 2018).
"""
from __future__ import annotations

import torch
from torch import nn

from kurec.models.deep import CrossLayer, FieldEmbedding, mlp
from kurec.pure.rank.data import LABELS, N_GAP, N_STALE, N_TAB, STAT_GROUPS, RankData

GROUPS = ("user", "uid", "item", "iid", "tab", "ustat", "istat", "utag", "rt", "tab1", "ctx", "cf", "tt", "stale", "hist")
DEFAULTS = dict(
    seed=0, dim=16, feats=["user", "item", "iid", "tab", "ustat", "istat", "utag", "hist"], hist_len=50,
    tasks=["is_click", "long_view", "is_like"], task_weights=None,
    mtl="shared", bottom=[256, 128], tower=[64], n_experts=4, n_specific=1,
    cross="none", n_cross=2, cross_mode="stacked", cross_rank=0, dropout=0.0,
    neg_ratio=0.0, neg_weight=1.0, expo_head=False, expo_alpha=1.0, expo_form="prob",
    stale_prob=0.0, stale_days=7.0, snap_stale=0, other_tab_weight=1.0, neg_inbatch=0.0,
    # sequence part of the "hist" group. seq: mean (mean-pooled click ids) or din (target attention over seq_src);
    # sim: none, tag (attention over the user's last sim_k exposures with the candidate's tag) or soft (attention over the
    # sim_k events of the last sim_pool of sim_src that are closest to the candidate by embedding inner product)
    seq="mean", seq_src="click", seq_keep_mean=False, seq_side=[], seq_softmax=False, din_hidden=[64, 32],
    sim="none", sim_k=20, sim_src="expo", sim_pool=200,
    lr=1e-3, wd=0.0, batch=4096, epochs=8, evals_per_epoch=2, patience=4, select_on="sel",
)


class CrossV1(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Linear(dim, 1, bias=False)
        self.b = nn.Parameter(torch.zeros(dim))

    def forward(self, x0, xl):
        return x0 * self.w(xl) + self.b + xl


class CrossLowRank(nn.Module):
    """x0 * (U (V x_l) + b) + x_l with rank-r U V^T in place of the full matrix."""

    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.v = nn.Linear(dim, rank, bias=False)
        self.u = nn.Linear(rank, dim)

    def forward(self, x0, xl):
        return x0 * self.u(self.v(xl)) + xl


class TargetAttention(nn.Module):
    """DIN (Zhou et al. 2018): weight_j = MLP([h_j, q, h_j - q, h_j * q]); output = sum_j weight_j * h_j over the valid
    events. Without softmax the weights are unnormalised, so the number of related events is kept."""

    def __init__(self, dim: int, hidden, softmax: bool):
        super().__init__()
        net, _ = mlp(4 * dim, hidden, 0.0)
        self.net, self.out, self.softmax = net, nn.Linear(hidden[-1], 1), softmax

    def weights(self, h, q, mask):
        qq = q[:, None, :].expand_as(h)
        w = self.out(self.net(torch.cat([h, qq, h - qq, h * qq], dim=-1))).squeeze(-1)
        if self.softmax:
            return torch.softmax(w.masked_fill(~mask, -1e9), dim=1) * mask.any(1, keepdim=True)
        return w * mask

    def forward(self, h, q, mask):
        return (self.weights(h, q, mask).unsqueeze(-1) * h).sum(1)


class MTL(nn.Module):
    """x -> one vector per task."""

    def __init__(self, in_dim: int, n_tasks: int, kind: str, hidden, n_experts: int, n_specific: int, dropout: float):
        super().__init__()
        if kind not in ("shared", "mmoe", "ple"):
            raise ValueError(f"unknown mtl {kind!r}")
        self.kind, self.n_tasks = kind, n_tasks
        self.n_shared = 1 if kind == "shared" else n_experts
        self.n_specific = n_specific if kind == "ple" else 0
        built = [mlp(in_dim, hidden, dropout) for _ in range(self.n_shared + self.n_specific * n_tasks)]
        self.experts = nn.ModuleList(e for e, _ in built)
        self.out_dim = built[0][1]
        if kind != "shared":
            self.gates = nn.ModuleList(nn.Linear(in_dim, self.n_shared + self.n_specific) for _ in range(n_tasks))

    def _ids(self, task: int) -> list[int]:
        a = self.n_shared + task * self.n_specific
        return list(range(a, a + self.n_specific)) + list(range(self.n_shared))

    def forward(self, x):
        outs = [e(x) for e in self.experts]
        if self.kind == "shared":
            return [outs[0]] * self.n_tasks
        mixed = []
        for t in range(self.n_tasks):
            g = torch.softmax(self.gates[t](x), dim=-1)
            mixed.append((g.unsqueeze(-1) * torch.stack([outs[k] for k in self._ids(t)], dim=1)).sum(1))
        return mixed


class Ranker(nn.Module):
    def __init__(self, cfg: dict, data: RankData):
        super().__init__()
        self.cfg, d = cfg, cfg["dim"]
        feats = list(cfg["feats"])
        if set(feats) - set(GROUPS):
            raise ValueError(f"unknown feature groups {sorted(set(feats) - set(GROUPS))}")
        self.feats = [g for g in GROUPS if g in feats]
        self.tasks = [LABELS.index(t) for t in cfg["tasks"]]
        self.expo = bool(cfg.get("expo_head"))
        T = self.n_out = len(self.tasks) + self.expo
        self.cards = {"user": data.user_card, "item": data.item_card, "tab": [N_TAB], "uid": [data.n_users], "stale": [N_STALE],
                      **{g: data.stat_card[sl] for g, sl in STAT_GROUPS.items()}}
        self.cat_groups = [g for g in self.feats if g in self.cards]
        self.emb = nn.ModuleDict({g: FieldEmbedding(self.cards[g], d) for g in self.cat_groups})
        if "iid" in self.feats or "hist" in self.feats:
            self.iid = nn.Embedding(data.n_items, d)
            nn.init.normal_(self.iid.weight, std=0.01)
        self.seq_parts, self.side, self.att = [], nn.ModuleDict(), nn.ModuleDict()
        if "hist" in self.feats:
            if cfg["seq"] not in ("mean", "din") or cfg["sim"] not in ("none", "tag", "soft"):
                raise ValueError(f"unknown seq {cfg['seq']!r} / sim {cfg['sim']!r}")
            self.seq_parts = (["mean"] if cfg["seq"] == "mean" or cfg["seq_keep_mean"] else []) + \
                (["din"] if cfg["seq"] == "din" else []) + (["sim"] if cfg["sim"] != "none" else [])
            side = {"tag": data.n_tag, "gap": N_GAP + 1, "fb": 3}
            if set(cfg["seq_side"]) - set(side):
                raise ValueError(f"unknown seq_side {cfg['seq_side']}")
            self.side = nn.ModuleDict({k: nn.Embedding(side[k], d) for k in cfg["seq_side"]})
            for e in self.side.values():
                nn.init.normal_(e.weight, std=0.01)
            self.att = nn.ModuleDict({p: TargetAttention(d, cfg["din_hidden"], cfg["seq_softmax"]) for p in self.seq_parts if p != "mean"})
        self.n_fields = sum(len(self.cards[g]) for g in self.cat_groups) + ("iid" in self.feats) + len(self.seq_parts)
        D = self.n_fields * d
        kind = cfg["cross"]
        if kind not in ("none", "fm", "deepfm", "dcn", "dcnm"):
            raise ValueError(f"unknown cross {kind!r}")
        if kind in ("fm", "deepfm"):
            self.lin = nn.ModuleDict({g: FieldEmbedding(self.cards[g], T) for g in self.cat_groups})
            if "iid" in self.feats:
                self.lin_iid = nn.Embedding(data.n_items, T)
                nn.init.normal_(self.lin_iid.weight, std=0.01)
            self.fm_head = nn.Linear(d, T, bias=False)
            nn.init.ones_(self.fm_head.weight)
        self.bias = nn.Parameter(torch.zeros(T))
        if kind == "fm":
            return
        if kind in ("dcn", "dcnm"):
            make = (lambda: CrossV1(D)) if kind == "dcn" else \
                (lambda: CrossLowRank(D, cfg["cross_rank"])) if cfg["cross_rank"] else (lambda: CrossLayer(D))
            self.cross = nn.ModuleList(make() for _ in range(cfg["n_cross"]))
        self.parallel = kind in ("dcn", "dcnm") and cfg["cross_mode"] == "parallel"
        self.mtl = MTL(D, T, cfg["mtl"], cfg["bottom"], cfg["n_experts"], cfg["n_specific"], cfg["dropout"])
        towers = [mlp(self.mtl.out_dim + (D if self.parallel else 0), cfg["tower"], cfg["dropout"]) for _ in range(T)]
        self.towers = nn.ModuleList(t for t, _ in towers)
        self.heads = nn.ModuleList(nn.Linear(towers[0][1], 1) for _ in range(T))

    def _codes(self, g: str, b: dict, data: RankData):
        if g == "user":
            return data.user_cat[b["u"]]
        if g == "item":
            return data.item_cat[b["i"]]
        if g == "tab":
            return b["tab"][:, None]
        if g == "uid":
            return b["u"][:, None]
        if g == "stale":
            return b["stale"][:, None]
        return b["stats"][:, STAT_GROUPS[g]]

    def fields(self, b: dict, data: RankData) -> torch.Tensor:
        """[B, n_fields, dim]."""
        parts = [self.emb[g](self._codes(g, b, data)) for g in self.cat_groups]
        if "iid" in self.feats:
            parts.append(self.iid(b["i"])[:, None])
        if "mean" in self.seq_parts:
            items, mask = data.history(b["lo"], b["hi"], self.cfg["hist_len"])
            m = mask.unsqueeze(-1).float()
            parts.append(((self.iid(items) * m).sum(1) / m.sum(1).clamp(min=1.0))[:, None])
        if self.att:
            q = self.token(b["i"], data)
            for p in self.att:
                h, mask = self.sequence(p, b, data, q)
                parts.append(self.att[p](h, q, mask)[:, None])
        return torch.cat(parts, dim=1)

    def token(self, items, data: RankData, fb=None, gap=None) -> torch.Tensor:
        """Embedding of events (or of the candidate, which has no feedback and no gap): id plus the side embeddings."""
        h = self.iid(items)
        if "tag" in self.side:
            h = h + self.side["tag"](data.item_tag[items])
        if "fb" in self.side and fb is not None:
            h = h + self.side["fb"](fb)
        if "gap" in self.side and gap is not None:
            h = h + self.side["gap"](gap)
        return h

    def sequence(self, part: str, b: dict, data: RankData, q: torch.Tensor):
        """([B, n, dim] event embeddings, [B, n] mask) of the "din" or the "sim" part."""
        cfg = self.cfg
        if part == "din":
            items, fb, gap, mask = data.seq(cfg["seq_src"], b, cfg["hist_len"])
            return self.token(items, data, fb, gap), mask
        if cfg["sim"] == "tag":
            items, fb, gap, mask = data.seq("tag", b, cfg["sim_k"])
            return self.token(items, data, fb, gap), mask
        items, fb, gap, mask = data.seq(cfg["sim_src"], b, cfg["sim_pool"])  # soft search: top-k by inner product
        h = self.token(items, data, fb, gap)
        score = (h.detach() * q.detach()[:, None, :]).sum(-1).masked_fill(~mask, float("-inf"))
        top = score.topk(min(cfg["sim_k"], score.shape[1]), dim=1).indices
        return h.gather(1, top[:, :, None].expand(-1, -1, h.shape[-1])), mask.gather(1, top)

    def first_order(self, b: dict, data: RankData) -> torch.Tensor:
        """[B, T]: sum of one scalar per (field value, task)."""
        out = sum(self.lin[g](self._codes(g, b, data)).sum(1) for g in self.cat_groups)
        return out + self.lin_iid(b["i"]) if "iid" in self.feats else out

    def forward(self, b: dict, data: RankData) -> torch.Tensor:
        e = self.fields(b, data)
        kind = self.cfg["cross"]
        extra = 0.0
        if kind in ("fm", "deepfm"):
            bi = 0.5 * (e.sum(1).pow(2) - e.pow(2).sum(1))
            extra = self.first_order(b, data) + self.fm_head(bi)
            if kind == "fm":
                return extra + self.bias
        x0 = e.flatten(1)
        z, c = x0, None
        if kind in ("dcn", "dcnm"):
            xl = x0
            for layer in self.cross:
                xl = layer(x0, xl)
            z, c = (x0, xl) if self.parallel else (xl, None)
        logits = []
        for t, h in enumerate(self.mtl(z)):
            h = torch.cat([h, c], dim=1) if c is not None else h
            logits.append(self.heads[t](self.towers[t](h)).squeeze(-1))
        return torch.stack(logits, dim=1) + extra + self.bias
