"""Multi-task ranker for KuaiRand-Pure. Every input is a field vector of the same width (attribute codes, counter
codes, ids, the mean-pooled click history), so the same fields feed each interaction part:

  cross = none     x0 = concat(fields)
          fm       no deep part: logit_t = b_t + first-order_t + h_t . BI, BI = 0.5 * ((sum v)^2 - sum v^2) in R^dim.
                   h_t starts as all ones, which is exactly FM (Rendle 2010); it is the only task-specific second-order part
          deepfm   FM terms added to the deep logits (Guo et al. 2017)
          dcn      cross layers x_{l+1} = x0 * (x_l . w) + b + x_l (Wang et al. 2017)
          dcnm     x_{l+1} = x0 * (W x_l + b) + x_l (DCN-M / DCN-v2, Wang et al. 2021); cross_rank > 0 factorises W
  cross_mode = stacked (cross output feeds the multi-task part) or parallel (cross output is concatenated to every tower input)
          tf       self-attention over the field tokens, n_cross layers (AutoInt); stacked or parallel like dcn
          uni      one transformer over the event sequence and the field tokens (a small OneTrans); its output, the
                   states of the field tokens, feeds the multi-task part
          mix      a RankMixer-style token backbone (kurec.pure.rank.mixer.Mixer): x0 cut into mx_tokens chunks with
                   their own projections, n_cross blocks of token mixing / attention and per-token / shared FFNs;
                   stacked or parallel like dcn. With bottom = [] its output goes straight to the task towers
  mtl = shared (one bottom MLP), mmoe (experts + a softmax gate per task), ple (one CGC layer: task-specific + shared experts)

expo_head adds one more logit, trained to tell exposure rows from sampled unexposed pairs. The feedback heads are then
trained on exposure rows only, and p(feedback and exposed) = p(feedback | exposed) * p(exposed)^expo_alpha is the score
for pairs the old system did not choose (random exposures, retrieval candidates), as in ESMM (Ma et al. 2018).

lhuc puts LHUC-style gates g = 2 * sigmoid(MLP(context)) (kurec.models.rank.GateNU; g = 1 at the start) on the fields
("input", EPNet), on every hidden layer of the bottom MLP / experts ("bottom", LHUC) and of the task towers ("tower",
PPNet). The context is the embeddings of the lhuc_in groups: groups the model reads (or "all"), and "uid" / "iid", id
embeddings that only the gates use.
"""
from __future__ import annotations

import torch
from torch import nn

from kurec.models.deep import CrossLayer, FieldEmbedding, mlp
from kurec.models.rank import GateNU, run_tower, tower_widths
from kurec.pure.rank.data import LABELS, N_GAP, N_PLAY, N_STALE, N_TAB, STAT_GROUPS, RankData
from kurec.pure.rank.mixer import Mixer
from kurec.pure.rank.transformer import FieldTransformer, SeqTransformer, Unified, split_sizes

GROUPS = ("user", "uid", "item", "iid", "tab", "ustat", "istat", "utag", "rt", "tab1", "ctx", "cf", "tt", "stale", "hist")
DEFAULTS = dict(
    seed=0, dim=16, feats=["user", "item", "iid", "tab", "ustat", "istat", "utag", "hist"], hist_len=50,
    tasks=["is_click", "long_view", "is_like"], task_weights=None,
    mtl="shared", bottom=[256, 128], tower=[64], n_experts=4, n_specific=1,
    cross="none", n_cross=2, cross_mode="stacked", cross_rank=0, dropout=0.0,
    neg_ratio=0.0, neg_weight=1.0, expo_head=False, expo_alpha=1.0, expo_form="prob",
    # neg_cand: share of the sampled negatives drawn from the user's out-of-fold retrieval candidates; neg_cand_logq:
    # subtract the log sampling-density ratio from the exposure logit in training (RankData.cand_offset)
    neg_cand=0.0, neg_cand_logq=False,
    stale_prob=0.0, stale_days=7.0, snap_stale=0, other_tab_weight=1.0, neg_inbatch=0.0,
    # sequence part of the "hist" group. seq: mean (mean-pooled click ids), din (target attention over seq_src) or
    # tf (a transformer over seq_src and the candidate, tf_mode target | din | early | pool: transformer.SeqTransformer);
    # sim: none, tag (attention over the user's last sim_k exposures with the candidate's tag) or soft (attention over the
    # sim_k events of the last sim_pool of sim_src that are closest to the candidate by embedding inner product)
    seq="mean", seq_src="click", seq_keep_mean=False, seq_side=[], seq_softmax=False, din_hidden=[64, 32],
    sim="none", sim_k=20, sim_src="expo", sim_pool=200,
    tf_mode="target", tf_dim=32, tf_layers=1, tf_heads=2, tf_ff=2, tf_dropout=0.0, tf_pos=True,
    tf_isolate=False,  # tokens attend to themselves only (no attention among events): a per-event MLP, then the pooling
    # cross = "tf" / "uni": width, heads, FFN multiple and dropout of the stack (n_cross layers); xf_tokens: one token
    # per field or per feature group (groups above xf_group_max fields are cut); uni_mask: causal or full
    xf_dim=32, xf_heads=2, xf_ff=2, xf_dropout=0.0, xf_tokens="field", xf_group_max=8, uni_mask="causal",
    xf_ffn="shared",  # "token": every feature token of the tf / uni stack has its own feed-forward net
    lr=1e-3, wd=0.0, batch=4096, epochs=8, evals_per_epoch=2, patience=4, select_on="sel",
    warmup=0, clip=0.0, eval_batch=0,  # linear lr warm-up steps; gradient-norm clip; rows per scoring batch (0: default)
    train_frac=1.0,  # share of the train rows used for gradients (a fixed random subset per seed)
    # LHUC-style gates: lhuc = where (any of input / bottom / tower), lhuc_in = what they read (feature groups of the
    # model, "all", and the gate-only ids "uid" / "iid"), lhuc_sg = stop the gradient from the gates into shared embeddings
    lhuc=[], lhuc_in=["uid"], lhuc_hidden=64, lhuc_sg=True,
    # cross = "mix": tokens, width, mixing step (token | attn | none), feed-forward nets (token = one per token | shared),
    # their width multiple, heads of the attn mixing, output (mean of the tokens | flat)
    mx_tokens=8, mx_dim=64, mx_mix="token", mx_ffn="token", mx_ff=2, mx_heads=4, mx_pool="mean",
    mx_tokenizer="chunk",  # "group": one token per feature group (groups above xf_group_max fields are cut) instead of mx_tokens chunks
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

    def __init__(self, in_dim: int, n_tasks: int, kind: str, hidden, n_experts: int, n_specific: int, dropout: float,
                 gate_dim: int = 0, gate_hidden: int = 64):
        """gate_dim > 0: one LHUC gate per hidden layer of every expert, reading a context of that width."""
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
        self.lhuc_gates = None
        if gate_dim:
            self.lhuc_gates = nn.ModuleList(nn.ModuleList(GateNU(gate_dim, w, gate_hidden) for w in tower_widths(e))
                                            for e in self.experts)

    def _ids(self, task: int) -> list[int]:
        a = self.n_shared + task * self.n_specific
        return list(range(a, a + self.n_specific)) + list(range(self.n_shared))

    def forward(self, x, ctx=None):
        if self.lhuc_gates is None:
            outs = [e(x) for e in self.experts]
        else:
            outs = [run_tower(e, x, g, ctx) for e, g in zip(self.experts, self.lhuc_gates)]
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
            if cfg["seq"] not in ("mean", "din", "tf") or cfg["sim"] not in ("none", "tag", "soft"):
                raise ValueError(f"unknown seq {cfg['seq']!r} / sim {cfg['sim']!r}")
            self.seq_parts = (["mean"] if cfg["seq"] == "mean" or cfg["seq_keep_mean"] else []) + \
                ([cfg["seq"]] if cfg["seq"] != "mean" else []) + (["sim"] if cfg["sim"] != "none" else [])
            # per-event side embeddings: tag, gap to the sample, feedback, play-ratio code, the tab of the event
            side = {"tag": data.n_tag, "gap": N_GAP + 1, "fb": 3, "play": N_PLAY, "etab": N_TAB}
            if set(cfg["seq_side"]) - set(side):
                raise ValueError(f"unknown seq_side {cfg['seq_side']}")
            self.side = nn.ModuleDict({k: nn.Embedding(side[k], d) for k in cfg["seq_side"]})
            for e in self.side.values():
                nn.init.normal_(e.weight, std=0.01)
            din = lambda: TargetAttention(d, cfg["din_hidden"], cfg["seq_softmax"])  # noqa: E731
            self.att = nn.ModuleDict({p: SeqTransformer(
                d, cfg["hist_len"], cfg["tf_mode"], cfg["tf_dim"], cfg["tf_layers"], cfg["tf_heads"], cfg["tf_ff"],
                cfg["tf_dropout"], cfg["tf_pos"], din() if cfg["tf_mode"] == "din" else None, cfg["tf_isolate"]) if p == "tf" else din()
                for p in self.seq_parts if p != "mean"})
        # fields per group, in the order fields() concatenates them
        self.group_sizes = [len(self.cards[g]) for g in self.cat_groups] + [1] * (("iid" in self.feats) + len(self.seq_parts))
        self.n_fields = sum(self.group_sizes)
        D = self.n_fields * d
        self.lhuc, self.gate_fields, self.gate_ids, G = list(cfg["lhuc"]), [], nn.ModuleDict(), 0
        if self.lhuc:
            if set(self.lhuc) - {"input", "bottom", "tower"}:
                raise ValueError(f"lhuc positions are input / bottom / tower, not {self.lhuc}")
            names = self.cat_groups + ["iid"] * ("iid" in self.feats) + ["hist"] * len(self.seq_parts)
            where, a = {"all": [slice(0, self.n_fields)]}, 0
            for g, n in zip(names, self.group_sizes):  # the fields of every group the model reads
                where.setdefault(g, []).append(slice(a, a + n))
                a += n
            for g in cfg["lhuc_in"]:
                if g in ("uid", "iid") and g not in self.feats:  # an id embedding of the gates' own
                    self.gate_ids[g] = nn.Embedding(data.n_users if g == "uid" else data.n_items, d)
                    nn.init.normal_(self.gate_ids[g].weight, std=0.01)
                elif g in where:
                    self.gate_fields += where[g]
                else:
                    raise ValueError(f"lhuc_in {g!r} is neither a feature group of the model, 'all', 'uid' nor 'iid'")
            G = d * (sum(sl.stop - sl.start for sl in self.gate_fields) + len(self.gate_ids))
            if not G:
                raise ValueError("lhuc_in is empty: the gates need a context")
            if "input" in self.lhuc:
                self.in_gate = GateNU(G, D, cfg["lhuc_hidden"])
        kind = cfg["cross"]
        if kind not in ("none", "fm", "deepfm", "dcn", "dcnm", "tf", "uni", "mix"):
            raise ValueError(f"unknown cross {kind!r}")
        if kind == "uni" and ("hist" not in self.feats or cfg["uni_mask"] not in ("causal", "full") or cfg["seq_src"] == "tag"):
            raise ValueError("cross 'uni' reads the event sequence (the 'hist' group; not the candidate-dependent 'tag' "
                             "sequence); uni_mask is causal or full")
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
        C = D  # width of the cross part's output
        if kind in ("tf", "uni"):
            xf = (cfg["xf_dim"], cfg["n_cross"], cfg["xf_heads"], cfg["xf_ff"], cfg["xf_dropout"], cfg["xf_tokens"], cfg["xf_group_max"])
            own = cfg["xf_ffn"] == "token"
            self.xf = FieldTransformer(self.group_sizes, d, *xf, own) if kind == "tf" else \
                Unified(self.group_sizes, d, cfg["hist_len"], *xf, cfg["tf_pos"], cfg["uni_mask"] == "causal", own)
            C = self.xf.out_dim
        if kind == "mix":
            if cfg["mx_tokenizer"] not in ("chunk", "group"):
                raise ValueError(f"unknown mx_tokenizer {cfg['mx_tokenizer']!r}")
            sizes = [n * d for n in split_sizes(self.group_sizes, cfg["xf_group_max"])] if cfg["mx_tokenizer"] == "group" else None
            self.xf = Mixer(D, cfg["mx_tokens"], cfg["mx_dim"], cfg["n_cross"], cfg["mx_mix"], cfg["mx_ffn"], cfg["mx_ff"],
                            cfg["mx_heads"], cfg["mx_pool"], sizes)
            C = self.xf.out_dim
        self.parallel = kind in ("dcn", "dcnm", "tf", "mix") and cfg["cross_mode"] == "parallel"
        self.mtl = MTL(D if self.parallel else C, T, cfg["mtl"], cfg["bottom"], cfg["n_experts"], cfg["n_specific"], cfg["dropout"],
                       G if "bottom" in self.lhuc else 0, cfg["lhuc_hidden"])
        towers = [mlp(self.mtl.out_dim + (C if self.parallel else 0), cfg["tower"], cfg["dropout"]) for _ in range(T)]
        self.towers = nn.ModuleList(t for t, _ in towers)
        self.tower_gates = [None] * T
        if "tower" in self.lhuc:  # PPNet: every task has its own gates
            self.tower_gates = nn.ModuleList(nn.ModuleList(GateNU(G, w, cfg["lhuc_hidden"]) for w in tower_widths(t))
                                             for t in self.towers)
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

    def token(self, items, data: RankData, fb=None, gap=None, more=None) -> torch.Tensor:
        """Embedding of events (or of the candidate, which has no feedback and no gap): id plus the side embeddings.
        more: the seq_events dict of the events, for the "play" and "etab" sides."""
        h = self.iid(items)
        if "tag" in self.side:
            h = h + self.side["tag"](data.item_tag[items])
        if "fb" in self.side and fb is not None:
            h = h + self.side["fb"](fb)
        if "gap" in self.side and gap is not None:
            h = h + self.side["gap"](gap)
        if "play" in self.side and more is not None:
            h = h + self.side["play"](more["play"])
        if "etab" in self.side and more is not None:
            h = h + self.side["etab"](more["tab"])
        return h

    def events(self, name: str, b: dict, data: RankData, n: int):
        """([B, n, dim] tokens, [B, n] mask) of the n most recent events of sequence `name`."""
        e = data.seq_events(name, b, n)
        return self.token(e["items"], data, e["fb"], e["gap"], e), e["mask"]

    def sequence(self, part: str, b: dict, data: RankData, q: torch.Tensor):
        """([B, n, dim] event embeddings, [B, n] mask) of the "din" / "tf" part or of the "sim" part."""
        cfg = self.cfg
        if part in ("din", "tf"):
            return self.events(cfg["seq_src"], b, data, cfg["hist_len"])
        if cfg["sim"] == "tag":
            return self.events("tag", b, data, cfg["sim_k"])
        h, mask = self.events(cfg["sim_src"], b, data, cfg["sim_pool"])  # soft search: top-k by inner product
        score = (h.detach() * q.detach()[:, None, :]).sum(-1).masked_fill(~mask, float("-inf"))
        top = score.topk(min(cfg["sim_k"], score.shape[1]), dim=1).indices
        return h.gather(1, top[:, :, None].expand(-1, -1, h.shape[-1])), mask.gather(1, top)

    def first_order(self, b: dict, data: RankData) -> torch.Tensor:
        """[B, T]: sum of one scalar per (field value, task)."""
        out = sum(self.lin[g](self._codes(g, b, data)).sum(1) for g in self.cat_groups)
        return out + self.lin_iid(b["i"]) if "iid" in self.feats else out

    def uni_states(self, b: dict, data: RankData, e: torch.Tensor | None = None) -> torch.Tensor:
        """[B, hist_len + n_tokens, xf_dim] states of the unified stack: the events (most recent first), then the fields."""
        h, mask = self.sequence("din", b, data, None)
        return self.xf.states(self.fields(b, data) if e is None else e, h, mask)

    def gate_ctx(self, e: torch.Tensor, b: dict) -> torch.Tensor:
        """[B, G] context of the LHUC gates: the lhuc_in fields of e (detached under lhuc_sg) and the gate-only ids."""
        e = e.detach() if self.cfg["lhuc_sg"] else e
        parts = [e[:, sl].flatten(1) for sl in self.gate_fields]
        parts += [emb(b["u"] if g == "uid" else b["i"]) for g, emb in self.gate_ids.items()]
        return torch.cat(parts, dim=1)

    @torch.no_grad()
    def gate_values(self, b: dict, data: RankData) -> dict[str, torch.Tensor]:
        """The LHUC gates of a batch, for analysis: "input" [B, n_fields * dim], "bottom/<expert>/<layer>" and
        "tower/<task>/<layer>" [B, width of that hidden layer]. They only depend on the gate context."""
        ctx = self.gate_ctx(self.fields(b, data), b)
        out = {"input": self.in_gate(ctx)} if "input" in self.lhuc else {}
        for name, stacks in (("bottom", self.mtl.lhuc_gates), ("tower", self.tower_gates if "tower" in self.lhuc else None)):
            for k, gates in enumerate(stacks or []):
                out.update({f"{name}/{k}/{j}": g(ctx) for j, g in enumerate(gates)})
        return out

    def forward(self, b: dict, data: RankData) -> torch.Tensor:
        e = self.fields(b, data)
        ctx = None
        if self.lhuc:
            ctx = self.gate_ctx(e, b)
            if "input" in self.lhuc:
                e = e * self.in_gate(ctx).view_as(e)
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
        elif kind in ("tf", "mix"):
            xl = self.xf(e if kind == "tf" else x0)
            z, c = (x0, xl) if self.parallel else (xl, None)
        elif kind == "uni":
            z = self.uni_states(b, data, e)[:, self.cfg["hist_len"]:].flatten(1)
        logits = []
        for t, h in enumerate(self.mtl(z, ctx)):
            h = torch.cat([h, c], dim=1) if c is not None else h
            logits.append(self.heads[t](run_tower(self.towers[t], h, self.tower_gates[t], ctx)).squeeze(-1))
        return torch.stack(logits, dim=1) + extra + self.bias
