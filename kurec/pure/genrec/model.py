"""Generative next-item model over semantic IDs, on the backbone of the public next-item benchmark.

An item is a tuple of L codes (kurec/pure/genrec/sid.py). Two things change against the ID model (NextItem):

* input (cfg item_in): the item vector is the sum of its code vectors ("sid"), an ID embedding ("id"), or both;
* output (cfg out): "id" scores all items at once with those vectors (flat softmax); "sid" generates the codes level
  by level, p(item) = prod_l p(c_l | state, c_1..c_{l-1}), each level a softmax over the codes that continue the prefix
  to a real item. That is a proper distribution over the items, so every item can be scored exactly (score) and the
  constrained beam search (beam) can be checked against it.
  With cfg leaf = "item" the last level is a softmax over the items under the prefix, each scored with its own vector
  (a hierarchical softmax whose inner nodes are codes): per-item parameters at the leaves, the same tree and beam search.

Second round (docs/GENREC2_ARCH.zh-CN.md), all off by default:

* protos: P output vectors per code; the logit of a code is the logsumexp over them (a node that stands for many items
  is not summarised by one vector);
* protos_tie: m (two-level item-leaf trees): a cluster is scored through its own vector and the leaf vectors of its
  first m items (the tree numbers the items of a cluster, e.g. most shown first): the logsumexp over those m + 1 dot
  products, a truncation of what the flat softmax gives the cluster (the logsumexp over all its items);
* cls: next to the dot product with the code vectors, a linear classifier over the k codes on the hidden layer of the
  level's MLP (starts at zero). With 256 codes and a 64-dim state the dot product alone has rank 64;
* leaf_tie: the leaf vectors are the input ID embeddings, as the ID model ties its two tables;
* leaf_mask: at the last level the items of the history are not candidates, in training, exact scoring and beam search
  (the evaluation removes them anyway; the ID model trains that way with hist_mask);
* aux_id: weight of an auxiliary flat softmax over all items on the same states (query = state, vectors = leaves);
  kd: weight of the distillation of that flat distribution (a constant) into every level along the true path. The flat
  head also gives the hybrid ranking: beam search proposes, the flat scores order (kurec/pure/genrec/evaluate.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from kurec.pure.genrec.rl import grpo_loss
from kurec.pure.genrec.sid import prefix_tables
from kurec.pure.nextitem.model import DEFAULTS, NextItem

GEN_DEFAULTS = {**DEFAULTS, "loss": "full", "item_in": ["sid"], "out": "sid", "sid_tie": True, "eval_batch": 256,
                "sft_w": 1.0, "rl_w": 0.0, "rl_group": 16, "rl_force": False,  # weights of the supervised and the GRPO term
                "leaf": "code",  # "item": the last level scores each item with its own vector instead of a shared code vector
                "protos": 1, "protos_tie": 0, "protos_mask": True, "cls": False, "leaf_tie": False, "leaf_mask": False, "aux_id": 0.0, "kd": 0.0,
                "cond": True,  # False: an ablation, the query of a level does not see the codes chosen before it
                "node_vec": True,  # False: an ablation of protos_tie, a cluster is scored by its members alone, without its own vector
                "repeat_bias": False,  # out = id: a learned scalar on an item's score by how many history rows sit in its cluster
                "node_bonus": False,  # out = id: softplus(query . v_c - log |c|) on the scores of the items of each cluster c, v_c its
                #                       first-level code vector: the cluster vector of the two-level model with one query, the mass
                #                       of the cluster's unseen items replaced by the size of the cluster; "mass": by the mass of
                #                       all the items of the cluster under the query, watched or not
                "seen_mass": 0.0,  # out = id: a > 0 keeps the mass of the watched items in their cluster: score + a * seen_mass_bonus
                "head": "mlp"}  # the query of a level: state + MLP(state) with an MLP per level; "shared": one MLP for all; "none": the state;
#                                   "mean": an MLP per level, every level reads the average of their outputs (an inference-time reading)
NEG = float("-inf")


class SidNextItem(NextItem):
    def __init__(self, cfg: dict, n_items: int, t_min: int, t_max: int, n_users: int = 0, *, codes: torch.Tensor, k: int):
        super().__init__(cfg, n_items, t_min, t_max, n_users)
        if codes.shape[0] != n_items:
            raise ValueError("one code tuple per item")
        d, self.k, self.levels = cfg["dim"], k, codes.shape[1]
        self.has_leaf = cfg.get("leaf") == "item" and cfg["out"] == "sid"
        tie = bool(cfg.get("leaf_tie")) and self.has_leaf
        if tie and "id" not in cfg["item_in"]:
            raise ValueError("leaf_tie needs the ID embedding in item_in")
        if cfg.get("leaf_mask") and not cfg["hist_mask"]:
            raise ValueError("leaf_mask needs hist_mask: a target of the history would have probability 0")
        if cfg["tbias"] and cfg["out"] == "sid" and not self.has_leaf:
            raise ValueError("tbias is a bias per item: the tree needs an item leaf")
        if "id" not in cfg["item_in"]:
            self.item_emb = None
        t = prefix_tables(codes.cpu(), k)
        self.register_buffer("codes", codes.long().cpu(), persistent=False)  # [N, L]
        self.n_prefix = t["n_prefix"]
        for lv in range(self.levels):
            # an item-leaf level is cut to the codes in use (the size of the largest cluster): its cost is per child
            kw = int(codes[:, lv].max()) + 1 if self.has_leaf and lv == self.levels - 1 else k
            self.register_buffer(f"allowed{lv}", t["allowed"][lv][:, :kw].clone(), persistent=False)
            self.register_buffer(f"child{lv}", t["child"][lv][:, :kw].clone(), persistent=False)
            self.register_buffer(f"node{lv}", t["item_prefix"][lv], persistent=False)  # [N] node of depth lv per item
            # the edges out of depth lv: one per node of depth lv + 1 (per item after the last level)
            node, code = t["allowed"][lv].nonzero(as_tuple=True)
            order = t["child"][lv][node, code].argsort()  # edge e leads to node e of the next depth (item e + 1 at the end)
            self.register_buffer(f"edge_parent{lv}", node[order], persistent=False)
            self.register_buffer(f"edge_code{lv}", code[order], persistent=False)
            self.register_buffer(f"hot{lv}", F.one_hot(codes[:, lv].long(), kw).float(), persistent=False)  # [N, kw]
        self.code_emb = nn.ModuleList(nn.Embedding(k, d) for _ in range(self.levels))
        self.code_out = None if cfg["sid_tie"] else nn.ModuleList(nn.Embedding(k, d) for _ in range(self.levels))
        kind = cfg.get("head", "mlp")
        if kind not in ("mlp", "shared", "none", "mean"):
            raise ValueError(f"head is mlp, shared, none or mean, not {kind}")
        if kind in ("none", "mean") and cfg.get("cls"):
            raise ValueError("cls reads the hidden layer of the query head of its own level")
        self.head_mean = kind == "mean"
        mlps = [nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg["ff"] * d), nn.GELU(), nn.Dropout(cfg["dropout"]),
                              nn.Linear(cfg["ff"] * d, d)) for _ in range(1 if kind == "shared" else self.levels)]
        self.head = nn.ModuleList(mlps * self.levels if kind == "shared" else mlps) if cfg["out"] == "sid" and kind != "none" else None
        self.leaf = nn.Embedding(n_items + 1, d) if self.has_leaf and not tie else None
        self.protos = int(cfg.get("protos", 1))  # output vectors per code of the code levels (not of an item leaf)
        self.proto = nn.ModuleList(nn.Embedding(k * self.protos, d) for _ in range(self.levels - self.has_leaf)) \
            if self.protos > 1 and cfg["out"] == "sid" else None
        for m in list(self.code_emb) + list(self.code_out or []) + list(self.proto or []) + ([self.leaf] if self.leaf is not None else []):
            nn.init.normal_(m.weight, std=0.02)
        self.cond = float(bool(cfg.get("cond", True)))  # 0.0: the chosen codes are not added to the state of the next level
        self.tied = int(cfg.get("protos_tie", 0)) if cfg["out"] == "sid" else 0
        if self.tied:
            if not (self.has_leaf and self.levels == 2):
                raise ValueError("protos_tie needs a two-level tree with an item leaf")
            node = t["child"][0][0]  # [k]: the cluster (node of depth 1) behind each first-level code, -1 = unused
            first = t["child"][1][node.clamp(min=0), :self.tied].clamp(min=0)  # [k, m] item ids, 0 = no such item
            first[node < 0] = 0
            self.register_buffer("proto_items", first, persistent=False)
        self.repeat = None
        self.register_buffer("repeat_edges", torch.tensor([1.0, 2.0, 3.0, 5.0, 9.0]), persistent=False)  # counts 0, 1, 2, 3-4, 5-8, 9+
        self.register_buffer("group", torch.cat([torch.tensor([k]), codes[:, 0].long().cpu()]), persistent=False)  # item id -> cluster, k for item 0
        self.seen_mass = float(cfg.get("seen_mass", 0.0))
        if self.seen_mass and (cfg["out"] != "id" or not cfg["hist_mask"] or cfg["loss"] != "full" or cfg.get("out_mlp")
                               or cfg.get("out_mix", 0) > 1):
            raise ValueError("seen_mass is for the flat softmax (out = id, loss = full) with hist_mask, without out_mlp / out_mix")
        if cfg.get("repeat_bias"):
            if cfg["out"] != "id" or not cfg["hist_mask"] or cfg["loss"] != "full" or cfg.get("out_mlp") or cfg.get("out_mix", 0) > 1:
                raise ValueError("repeat_bias is for the flat softmax (out = id, loss = full) with hist_mask, without out_mlp / out_mix")
            self.repeat = nn.Parameter(torch.zeros(6))
        self.node_bonus = cfg.get("node_bonus") or False
        if self.node_bonus:
            if self.node_bonus is not True and self.node_bonus != "mass":
                raise ValueError("node_bonus is true (the size of the cluster) or 'mass' (the mass of all its items)")
            if cfg["out"] != "id" or cfg["loss"] != "full" or cfg.get("out_mix", 0) > 1:
                raise ValueError("node_bonus is for the flat softmax (out = id, loss = full), without out_mix")
            size = torch.bincount(codes[:, 0].long().cpu(), minlength=k).clamp(min=1).float()
            self.register_buffer("node_size", size.log(), persistent=False)  # [k]: log of the number of items of each cluster
        self.node_vec = bool(cfg.get("node_vec", True))
        if not self.node_vec and not self.tied:
            raise ValueError("node_vec = False leaves a cluster to its members: needs protos_tie")
        self.cls = nn.ModuleList(nn.Linear(cfg["ff"] * d, k) for _ in range(self.levels - self.has_leaf)) \
            if cfg.get("cls") and cfg["out"] == "sid" else None
        for m in self.cls or []:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    # ---- item vectors -----------------------------------------------------------------------------------------------
    def item_table(self) -> torch.Tensor:
        parts = []
        if "id" in self.cfg["item_in"]:
            parts.append(self.item_emb.weight[1:])
        if "sid" in self.cfg["item_in"]:
            parts.append(sum(self.code_emb[lv](self.codes[:, lv]) for lv in range(self.levels)))
        body = sum(parts)
        return torch.cat([torch.zeros_like(body[:1]), body])

    def _out(self, lv: int) -> torch.Tensor:
        if self.proto is not None:
            return self.proto[lv].weight  # [k * P, D]: the P vectors of code c are rows c * P .. c * P + P - 1
        return (self.code_emb if self.code_out is None else self.code_out)[lv].weight

    def _leaf_table(self) -> torch.Tensor:
        """Vectors [N + 1, D] of the items as outputs: the leaves, or the ID table when there is no leaf of its own."""
        if self.leaf is not None:
            return self.leaf.weight
        if self.item_emb is None:
            raise ValueError("no per-item output vectors: needs leaf = item or the ID embedding in item_in")
        return self.item_emb.weight

    def _item_bias(self, req: dict) -> torch.Tensor | None:
        """The item-by-time bias [M, N + 1] of M requests (cfg tbias, as in the ID model; None without it). It is added
        wherever a query meets an item's own vector: the item leaf, the first items of a cluster, the flat head."""
        if not self.tbias:
            return None
        return sum(F.one_hot(req[f], self.sizes[f]).float() @ t.weight.float() for f, t in self.tbias.items())

    def _last_bias(self, w: dict) -> torch.Tensor | None:
        """_item_bias of the request each window ends with (the row after its history)."""
        rows, last = torch.arange(w["n"].numel(), device=w["n"].device), w["n"] - 2
        return self._item_bias({f: v[rows, last] for f, v in self._request(w, self.cfg["tbias"]).items()})

    def _dense(self, seen: torch.Tensor) -> torch.Tensor:
        """Item ids [M, n] (0 = padding) -> [M, N + 1] bool, True for the listed items."""
        return torch.zeros(seen.shape[0], self.n_items + 1, dtype=torch.bool, device=seen.device).scatter_(1, seen, True)

    def _repeat(self, seen: torch.Tensor) -> torch.Tensor | None:
        """cfg repeat_bias: count_bonus with the learned scalars. The softmax then knows how often the history has been
        in a cluster apart from what the state says; zero at the start, so the model begins as the plain one."""
        return None if self.repeat is None else self.count_bonus(seen, self.repeat)

    def count_bonus(self, seen: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Per item the scalar (of values [6]) of the bucket of "how many rows of seen [M, n] (0 = padding) hold an item
        of this item's cluster" (first level of the codes; buckets 0, 1, 2, 3-4, 5-8, 9+), [M, N + 1]."""
        g = self.group[seen]  # [M, n]: the cluster of each history row, k for padding
        count = torch.zeros(seen.shape[0], self.k + 1, device=seen.device).scatter_add_(1, g, torch.ones_like(g, dtype=torch.float))
        b = F.embedding(torch.bucketize(count, self.repeat_edges, right=True), values.float().to(seen.device)[:, None]).squeeze(-1)  # [M, k + 1]
        return b.index_select(1, self.group)

    def _state_bonus(self, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor | None:
        """cfg node_bonus: per item softplus(z v_c - r_c) for its cluster c, z the main query of the states q [M, D] and
        s [M, N + 1] its scores; [M, N + 1] (0 for item 0). r_c is the log of the size of the cluster, or with "mass"
        the log-sum-exp of the scores of all its items. With the mass of the cluster's unseen items in the place of r_c
        this is exactly what the cluster vectors add in the two-level model with one query (evaluate.vector_gain); here
        the bonus depends on the state alone, not on what the user has left in the cluster."""
        if not self.node_bonus:
            return None
        ref = self.node_size
        if self.node_bonus == "mass":
            top = s[:, 1:].max(1, keepdim=True).values.detach()
            mass = torch.zeros(s.shape[0], self.k + 1, device=s.device).scatter_add_(1, self.group.expand(s.shape[0], -1), (s.float() - top).exp())
            ref = mass[:, :self.k].clamp(min=1e-30).log() + top  # [M, k]
        b = F.softplus(self._query(q).float() @ self._out(0).float().T - ref)  # [M, k]
        return torch.cat([b, torch.zeros_like(b[:, :1])], 1).index_select(1, self.group)

    def seen_mass_bonus(self, s: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        """[M, N + 1]: per item, the log-sum-exp of the scores s [M, N + 1] of all items of its cluster (first level of
        the codes) minus that of its items outside seen [M, n] (0 = padding). Added to the scores of a softmax over the
        unseen items it keeps every cluster at the probability all its items had, the watched ones included, and leaves
        the order inside a cluster alone: p(i) = p_all(cluster) * p(i | cluster, unseen). 0 for a cluster the history
        has not touched (and for one it has emptied); no parameters."""
        s = s.float()
        g = self.group.expand(s.shape[0], -1)
        p = (s[:, 1:] - s[:, 1:].max(1, keepdim=True).values).exp()
        p = torch.cat([torch.zeros_like(p[:, :1]), p], 1)  # item 0 is no item
        every = torch.zeros(s.shape[0], self.k + 1, device=s.device).scatter_add_(1, g, p)
        left = torch.zeros(s.shape[0], self.k + 1, device=s.device).scatter_add_(1, g, p.scatter(1, seen, 0.0))
        bonus = torch.where(left > 0, every.clamp_min(1e-30).log() - left.clamp_min(1e-30).log(), torch.zeros_like(left))
        return bonus.gather(1, g)

    def _restore(self, s: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        """cfg seen_mass = a: the flat scores plus a times seen_mass_bonus."""
        return s if not self.seen_mass else s + self.seen_mass * self.seen_mass_bonus(s, seen)

    def _z(self, lv: int, u: torch.Tensor) -> torch.Tensor:
        """Query of level lv from the state plus the vectors of the codes chosen so far."""
        if self.head is None:
            return u
        return u + (torch.stack([h(u) for h in self.head]).mean(0) if self.head_mean else self.head[lv](u))

    def _zx(self, lv: int, u: torch.Tensor):
        """The query of level lv and, with cfg cls, the classifier's logits [..., k] of its codes (else None)."""
        if self.cls is None or lv >= len(self.cls):
            return self._z(lv, u), None
        hid = self.head[lv][:4](u)  # LayerNorm, Linear, GELU, Dropout
        return u + self.head[lv][4](hid), self.cls[lv](hid).float()

    def _code_logits(self, lv: int, z: torch.Tensor, node: torch.Tensor, extra: torch.Tensor | None = None,
                     dead: torch.Tensor | None = None, bias: torch.Tensor | None = None, first: int | None = None,
                     members: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [..., k] of the level-lv codes for queries z [..., D] at tree nodes `node` [...] (not yet masked);
        extra [..., k] is added (the classifier term of _zx). dead [M, N + 1] (M the first axis of z): items that are
        not candidates, so with protos_tie they do not speak for their cluster either. bias [M, N + 1]: _item_bias.
        first: with protos_tie, read only that many of each cluster's first items (a cheaper pass; None = all of them).
        members [M, k, m] (z [M, D]): the item ids that speak for each cluster in each request instead (0 = none)."""
        if self.has_leaf and lv == self.levels - 1:  # each code of the node is an item: use the item's own vector
            # F.embedding, not table[index]: the backward of advanced indexing sorts its M * k indices (minutes per epoch)
            kids = getattr(self, f"child{lv}")[node].clamp(min=0)
            s = (z[..., None, :] * F.embedding(kids, self._leaf_table()).float()).sum(-1)  # [..., k]
            return s if bias is None else s + bias.gather(1, kids.flatten(1)).view_as(s)
        s = z @ self._out(lv).float().T
        s = s if self.proto is None else s.view(*s.shape[:-1], self.k, self.protos).logsumexp(-1)
        m = self.tied if first is None else min(first, self.tied)
        if members is not None and lv == 0:  # the cluster's own vector and the leaf vectors of the items picked for the request
            ids = members.flatten(1)  # [M, k * m]
            t = torch.einsum("bd,bjd->bj", z, F.embedding(ids, self._leaf_table()).float()).masked_fill(ids == 0, NEG)
            if bias is not None:
                t = t + bias.gather(1, ids)
            if dead is not None and self.cfg.get("protos_mask", True):
                t = t.masked_fill(dead.gather(1, ids), NEG)
            s = self._pool(s, t.view(members.shape))
        elif m and lv == 0:  # the cluster's own vector and the leaf vectors of its first items
            ids = self.proto_items[:, :m].flatten()
            t = (z @ F.embedding(ids, self._leaf_table()).float().T).masked_fill(ids == 0, NEG)
            if bias is not None:  # index_select: the backward of bias[:, ids] sorts its M * k * m indices
                t = t + bias.index_select(1, ids).view(-1, *[1] * (t.dim() - 2), ids.numel())
            if dead is not None and self.cfg.get("protos_mask", True):  # False: an ablation, seen items keep speaking
                t = t.masked_fill(dead.index_select(1, ids).view(-1, *[1] * (t.dim() - 2), ids.numel()), NEG)
            s = self._pool(s, t.view(*t.shape[:-1], self.k, m))
        return s if extra is None else s + extra

    def _pool(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """The logit [..., k] of each cluster from the logit s [..., k] of its own vector and the logits t [..., k, m] of
        the members that speak for it (-inf: none): their log-sum-exp; with cfg node_vec off the members alone (-inf for
        a cluster none of whose members speaks)."""
        if self.node_vec:
            return torch.cat([s[..., None], t], -1).logsumexp(-1)
        none = torch.isneginf(t).all(-1)  # the gradient of a log-sum-exp over -inf alone is not a number
        return t.masked_fill(none[..., None], 0.0).logsumexp(-1).masked_fill(none, NEG)

    # ---- exact scoring ----------------------------------------------------------------------------------------------
    def item_logp(self, h: torch.Tensor, seen: torch.Tensor | None = None, bias: torch.Tensor | None = None) -> torch.Tensor:
        """log p(item | state) for states h [M, D] -> [M, N + 1] (column 0 is -inf). Walks the tree by edges: the logit
        of an edge is <query of its parent node, vector of its code>, normalised over the edges of the same parent.
        seen [M, n] (item ids, 0 = padding): those items are not candidates of the last level; each node shares its
        probability among its unseen items (a node whose items are all seen loses its mass). bias [M, N + 1]: _item_bias."""
        h = h.float()
        m = h.shape[0]
        dense = self._dense(seen) if seen is not None else None
        dead = dense[:, 1:] if seen is not None else None  # [M, N]: edge e of the last level is item e + 1
        total = torch.zeros(m, 1, device=h.device)        # log-probability of each node of the current depth
        prefix = torch.zeros(1, h.shape[1], device=h.device)  # summed code vectors of each node of the current depth
        for lv in range(self.levels):
            parent, code = getattr(self, f"edge_parent{lv}"), getattr(self, f"edge_code{lv}")
            z, extra = self._zx(lv, h[:, None, :] + prefix[None])                # [M, P, D], [M, P, k]
            z = z.float()
            final = lv == self.levels - 1
            if self.has_leaf and final:
                logit = (z[:, parent] * self._leaf_table()[1:].float()[None]).sum(-1)  # [M, E]
                if bias is not None:
                    logit = logit + bias[:, 1:]
            elif lv == 0:  # one parent: the logits of all codes at once (prototypes, tied prototypes, classifier)
                with torch.autocast(h.device.type, enabled=False):  # a matmul under autocast would come back in half precision
                    x0 = None if extra is None else extra[:, 0].float()
                    logit = self._code_logits(0, z[:, 0], parent[:1].expand(m), x0, dense, bias)[:, code].float()
                extra = None
            elif self.proto is None:
                logit = (z[:, parent] * self._out(lv).float()[code][None]).sum(-1)
            else:
                vec = self._out(lv).float().view(self.k, self.protos, -1)[code]  # [E, P, D]
                with torch.autocast(h.device.type, enabled=False):
                    logit = torch.einsum("med,epd->mep", z[:, parent], vec).logsumexp(-1)
            if extra is not None:
                logit = logit + extra[:, parent, code].float()
            if dead is not None and final:
                logit = logit.masked_fill(dead, NEG)
            idx = parent[None].expand(m, -1)
            top = torch.full((m, self.n_prefix[lv]), NEG, device=h.device).scatter_reduce(1, idx, logit, "amax")
            top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))  # a node without a live edge
            lse = top + torch.zeros_like(top).scatter_add_(1, idx, (logit - top[:, parent]).exp()).log()
            total = total[:, parent] + logit - lse[:, parent]
            if dead is not None and final:
                total = total.masked_fill(dead, NEG)
            prefix = prefix[parent] + self.cond * self.code_emb[lv].weight.float()[code]
        return torch.cat([torch.full((m, 1), NEG, device=h.device), total], 1)

    def score(self, w: dict, raw: bool = False) -> torch.Tensor:
        if self.cfg["out"] != "sid":
            return super().score(w, raw)
        rows, last = torch.arange(w["n"].numel(), device=w["n"].device), w["n"] - 2
        return self.item_logp(self.states(w)[rows, last], self._history(w) if self.cfg.get("leaf_mask") else None, self._last_bias(w))

    def _history(self, w: dict) -> torch.Tensor:
        """The items of each window but its last row (the target), [B, W], 0 elsewhere."""
        seen = w["item"].clone()
        seen[torch.arange(w["n"].numel(), device=seen.device), w["n"] - 1] = 0
        return seen

    def flat_score(self, w: dict) -> torch.Tensor:
        """Scores [B, N + 1] of the flat head for the row after the history: state (with cfg out_mlp refined by the
        flat head's own residual MLP) times the items' output vectors."""
        rows, last = torch.arange(w["n"].numel(), device=w["n"].device), w["n"] - 2
        s = self._query(self.states(w)[rows, last]).float() @ self._leaf_table().float().T
        bias = self._last_bias(w)
        s = s if bias is None else s + bias
        s[:, 0] = NEG
        return s

    # ---- loss -------------------------------------------------------------------------------------------------------
    def loss(self, w: dict) -> torch.Tensor:
        cfg = self.cfg
        out = cfg.get("sft_w", 1.0) * self._supervised(w) if cfg.get("sft_w", 1.0) > 0 else 0.0
        if cfg.get("rl_w", 0.0) > 0:  # the last row of the window as the request, the group from exact scoring
            out = out + cfg["rl_w"] * grpo_loss(self, w, cfg["rl_group"], cfg["rl_force"])
        return out

    def _supervised(self, w: dict) -> torch.Tensor:
        if self.cfg["out"] != "sid":
            return super().loss(w)
        h = self.states(w)
        ids, target = w["item"][:, :-1], w["item"][:, 1:]
        n = ids.shape[1]
        ar = torch.arange(n, device=ids.device)
        valid = ar[None, :] < (w["n"] - 1)[:, None]
        if self.cfg["hist_mask"]:  # as evaluated: an item of the history is not a candidate, so it is not a target
            seen = ((ids[:, None, :] == target[:, :, None]) & (ar[None, :] <= ar[:, None])[None]).any(-1)
            valid = valid & ~seen
        q, y = h[valid].float(), target[valid] - 1
        cfg = self.cfg
        aux, kd = cfg.get("aux_id", 0.0), cfg.get("kd", 0.0)
        dead = None
        if cfg["hist_mask"] and (cfg.get("leaf_mask") or aux > 0 or kd > 0):  # the items of rows 0..i per position
            dead = self._dense((ids[:, None, :] * (ar[None, :] <= ar[:, None])[None])[valid])
        tree_dead = dead if cfg.get("leaf_mask") else None
        bias = self._item_bias({f: v[valid] for f, v in self._request(w, cfg["tbias"]).items()})
        logp = None
        if aux > 0 or kd > 0:  # the flat head: every item against every other one, seen items removed as evaluated
            s = self._query(q).float() @ self._leaf_table().float().T
            s = s if bias is None else s + bias
            s[:, 0] = NEG
            logp = F.log_softmax(s if dead is None else s.masked_fill(dead, NEG), -1)
        nll, soft = self._levels(q, y, tree_dead, logp if kd > 0 else None, bias)
        out = nll.mean()
        if aux > 0:
            out = out + aux * -logp.gather(1, (y + 1)[:, None]).mean()
        if kd > 0:
            out = out + kd * soft.mean()
        return out

    def _levels(self, q: torch.Tensor, y: torch.Tensor, dead: torch.Tensor | None = None, teacher: torch.Tensor | None = None,
                bias: torch.Tensor | None = None):
        """Per position (states q [M, D], 0-based targets y [M]): the negative log-probability of the target's codes, and
        with `teacher` (log-probabilities [M, N + 1] of a flat distribution, used as a constant) the cross-entropy of
        each level against the teacher's mass on the children of the true node. dead [M, N + 1]: items that are not
        candidates of the last level. bias [M, N + 1]: _item_bias."""
        u, nll, soft = q, 0.0, None
        p = teacher.detach().exp()[:, 1:] if teacher is not None else None
        for lv in range(self.levels):
            c, node = self.codes[y, lv], getattr(self, f"node{lv}")[y]
            ok = getattr(self, f"allowed{lv}")[node]
            if dead is not None and lv == self.levels - 1:
                ok = ok & ~dead.gather(1, getattr(self, f"child{lv}")[node].clamp(min=0))
            z, extra = self._zx(lv, u)
            logp = F.log_softmax(self._code_logits(lv, z.float(), node, extra, dead, bias).masked_fill(~ok, NEG), -1)
            nll = nll - logp.gather(1, c[:, None]).squeeze(1)
            if p is not None:
                under = p if lv == 0 else p * (getattr(self, f"node{lv}")[None, :] == node[:, None])
                mass = under @ getattr(self, f"hot{lv}")  # [M, k]: the teacher's mass below each child of the node
                mass = mass / mass.sum(1, keepdim=True).clamp(min=1e-12)
                soft = (0.0 if soft is None else soft) - (mass * logp.masked_fill(~ok, 0.0)).sum(1)
            u = u + self.cond * self.code_emb[lv](c).float()
        return nll, soft

    def _distill(self, q: torch.Tensor, y: torch.Tensor, teacher: torch.Tensor, dead: torch.Tensor | None = None) -> torch.Tensor:
        return self._levels(q, y, dead, teacher)[1].mean()

    # ---- constrained beam search --------------------------------------------------------------------------------------
    @torch.no_grad()
    def beam(self, w: dict, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The `width` best items of each window by level-wise beam search over the code tree, best first, with their
        log-probabilities. Only codes that continue a prefix to a real item are expanded."""
        rows, last = torch.arange(w["n"].numel(), device=w["n"].device), w["n"] - 2
        h = self.states(w)[rows, last].float()
        b = h.shape[0]
        node = torch.zeros(b, 1, dtype=torch.long, device=h.device)
        score = torch.zeros(b, 1, device=h.device)
        prefix = torch.zeros(b, 1, h.shape[1], device=h.device)
        dead = self._dense(self._history(w)) if self.cfg.get("leaf_mask") else None
        bias = self._last_bias(w)
        for lv in range(self.levels):
            z, extra = self._zx(lv, h[:, None, :] + prefix)
            logit = self._code_logits(lv, z.float(), node.clamp(min=0), extra, dead, bias)  # [B, W, k]
            ok = getattr(self, f"allowed{lv}")[node.clamp(min=0)] & (node >= 0)[..., None]
            if dead is not None and lv == self.levels - 1:
                kids = getattr(self, f"child{lv}")[node.clamp(min=0)].clamp(min=0)  # [B, W, k] item ids
                ok = ok & ~dead.gather(1, kids.flatten(1)).view_as(kids)
            logp = F.log_softmax(logit.masked_fill(~ok, NEG), -1).masked_fill(~ok, NEG)
            total = (score[:, :, None] + logp).flatten(1)
            score, idx = total.topk(min(width, total.shape[1]), dim=1)
            parent, code = idx // logp.shape[-1], idx % logp.shape[-1]
            node = getattr(self, f"child{lv}")[node.gather(1, parent).clamp(min=0), code]
            node = torch.where(torch.isfinite(score), node, torch.full_like(node, -1))
            prefix = prefix.gather(1, parent[..., None].expand(-1, -1, h.shape[1])) + self.cond * self.code_emb[lv](code).float()
        keep = min(width, self.n_items)
        return node[:, :keep].clamp(min=0), score[:, :keep]


def beam_ranks(items: torch.Tensor, target: torch.Tensor, history: torch.Tensor, n_items: int) -> torch.Tensor:
    """Rank of `target` [B] in the lists `items` [B, W] (best first) once the history items [B, H] are removed;
    n_items + 1 when the target is not in the list or is part of its own history."""
    in_hist = (items[:, :, None] == history[:, None, :]).any(-1) | (items == 0)
    hit = (items == target[:, None]) & ~in_hist
    rank = (~in_hist).cumsum(1)
    found = hit.any(1)
    pos = hit.float().argmax(1)
    return torch.where(found, rank.gather(1, pos[:, None]).squeeze(1), torch.full_like(pos, n_items + 1))


def one_head_state(state: dict, lv: int) -> dict:
    """The state dict of a tree model with one query MLP per level, rewritten so that every level carries the MLP of
    level lv: loaded into the same model built with head = "shared", all levels read that one MLP. An inference-time
    ablation (the model was not trained that way); `state` is not changed."""
    src = {k[len(f"head.{lv}."):]: v for k, v in state.items() if k.startswith(f"head.{lv}.")}
    if not src:
        raise ValueError(f"no query head of level {lv} in the state")
    levels = {k.split(".")[1] for k in state if k.startswith("head.")}
    out = {k: v for k, v in state.items() if not k.startswith("head.")}
    out.update({f"head.{i}.{k}": v for i in levels for k, v in src.items()})
    return out
