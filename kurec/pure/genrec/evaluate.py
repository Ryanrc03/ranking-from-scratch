"""Leave-one-out evaluation of the generative model through its beam search (the exact evaluation is the one of the
next-item benchmark, kurec/pure/nextitem/evaluate.py, fed with the item log-probabilities), through its flat head, and
through both: the beam proposes, the flat head orders."""
from __future__ import annotations

import numpy as np
import torch

from kurec.pure.genrec.model import beam_ranks
from kurec.pure.nextitem.evaluate import ranks_from_scores


@torch.no_grad()
def evaluate_beam(model, data, drop: int, width: int, batch: int = 1024) -> np.ndarray:
    """Rank of each user's target in the beam-search list of `width` items, history items removed; n_items + 1 when the
    beam does not hold the target (0 = test, 1 = validation, as evaluate)."""
    model.eval()
    out = []
    for users in torch.arange(data.n_users).split(batch):
        w = data.window(users, drop, model.cfg["max_len"])
        rows = torch.arange(users.numel(), device=w["item"].device)
        target = w["item"][rows, w["n"] - 1]
        history = w["item"].clone()
        history[rows, w["n"] - 1] = 0
        items, _ = model.beam(w, width)
        out.append(beam_ranks(items, target, history, data.n_items).cpu())
    return torch.cat(out).numpy()


def _targets(model, data, users, drop):
    w = data.window(users, drop, model.cfg["max_len"])
    rows = torch.arange(users.numel(), device=w["item"].device)
    history = w["item"].clone()
    history[rows, w["n"] - 1] = 0
    return w, w["item"][rows, w["n"] - 1], history


@torch.no_grad()
def evaluate_flat(model, data, drop: int, batch: int = 1024, seen_mass: float = 0.0, repeat=None) -> np.ndarray:
    """Rank of each user's target by the flat head of the generative model (every item scored at once). Two
    inference-time readings: seen_mass = a, the scores plus a times model.seen_mass_bonus (the mass of the watched items
    stays in their cluster); repeat = six scalars, the scores plus model.count_bonus (a scalar by how many history rows
    sit in the item's cluster: 0, 1, 2, 3-4, 5-8, 9+)."""
    values = None if repeat is None else torch.as_tensor(repeat, dtype=torch.float)
    model.eval()
    out = []
    for users in torch.arange(data.n_users).split(batch):
        w, target, history = _targets(model, data, users, drop)
        s = model.flat_score(w)
        if seen_mass:
            s = s + seen_mass * model.seen_mass_bonus(s, history)
        if values is not None:
            s = s + model.count_bonus(history, values)
        out.append(ranks_from_scores(s, target, history).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def evaluate_raw(model, data, drop: int, batch: int = 1024) -> np.ndarray:
    """Rank of each user's target by the raw-state query of a flat model that has two queries (cfg out_mlp, out_aux)."""
    model.eval()
    out = []
    for users in torch.arange(data.n_users).split(batch):
        w, target, history = _targets(model, data, users, drop)
        out.append(ranks_from_scores(model.score(w, raw=True), target, history).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def query_geometry(model, w: dict) -> dict[str, torch.Tensor]:
    """Per window of a two-level model with a query MLP per step: the cosine between the query of the cluster step (z1)
    and the query of the item step (z2, in the cluster of the window's target as in training), the cosine of each with
    the state u, and the three norms. Keys cos12, cos1u, cos2u, norm1, norm2, normu, each [B]."""
    model.eval()
    rows, last = torch.arange(w["n"].numel(), device=w["n"].device), w["n"] - 2
    u = model.states(w)[rows, last].float()
    c = model.codes[w["item"][rows, w["n"] - 1] - 1, 0]
    z1 = model._z(0, u).float()
    z2 = model._z(1, u + model.cond * model.code_emb[0](c).float()).float()
    cos = torch.nn.functional.cosine_similarity
    return {"cos12": cos(z1, z2, dim=1), "cos1u": cos(z1, u, dim=1), "cos2u": cos(z2, u, dim=1),
            "norm1": z1.norm(dim=1), "norm2": z2.norm(dim=1), "normu": u.norm(dim=1)}


@torch.no_grad()
def evaluate_shortlist(model, data, drop: int, items: torch.Tensor, batch: int = 1024) -> np.ndarray:
    """Rank of each user's target by the flat head when only `items` (ids 1..N, the same list for every request, e.g.
    the most shown ones) are scored: the plain way to spend fewer dot products, one per listed item. A target outside
    the list gets n_items + 1."""
    model.eval()
    out = []
    for users in torch.arange(data.n_users).split(batch):
        w, target, history = _targets(model, data, users, drop)
        scores = model.flat_score(w).float()
        listed = torch.zeros(scores.shape[1], dtype=torch.bool, device=scores.device)
        listed[items.to(scores.device)] = True
        rank = ranks_from_scores(scores.masked_fill(~listed, float("-inf")), target, history)
        out.append(torch.where(listed[target], rank, torch.full_like(rank, data.n_items + 1)).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def evaluate_hybrid(model, data, drop: int, width: int, batch: int = 1024) -> np.ndarray:
    """Generate, then rank: the beam search proposes `width` items and the flat head orders them. Rank of the target
    in that list, history items removed; n_items + 1 when the beam does not hold it."""
    model.eval()
    out = []
    for users in torch.arange(data.n_users).split(batch):
        w, target, history = _targets(model, data, users, drop)
        items, _ = model.beam(w, width)
        s = model.flat_score(w).gather(1, items)  # item 0 (an empty beam slot) scores -inf
        order = s.argsort(dim=1, descending=True, stable=True)
        out.append(beam_ranks(items.gather(1, order), target, history, data.n_items).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def level_report(model, w: dict) -> dict[str, torch.Tensor]:
    """Where a tree model with a flat head places the target of each window (its last row), head by head.

    Both heads give a distribution over the items, so both split exactly into "the node of the target" (its parent in
    the tree: the mass of the node's unseen items) and "the target inside that node": *_node and *_item are those two
    log-probabilities (they add up to the target's log-probability), *_node_rank the rank of the node among all nodes
    of its depth by mass and *_item_rank the rank of the target among the unseen items of its node. History items are
    removed from both heads; ok marks the windows whose target is not in its own history, touched counts the distinct
    history items that sit in the node of the target."""
    model.eval()
    rows = torch.arange(w["n"].numel(), device=w["item"].device)
    target = w["item"][rows, w["n"] - 1]
    hist = model._history(w)
    ok = ~(hist == target[:, None]).any(1)
    tree = model.score(w).float().scatter(1, hist, float("-inf"))
    flat = torch.log_softmax(model.flat_score(w).float().scatter(1, hist, float("-inf")), -1)
    node = getattr(model, f"node{model.levels - 1}")  # [N]: the parent node of each item
    own = node[(target - 1).clamp(min=0)]
    seen = torch.zeros_like(tree, dtype=torch.bool).scatter_(1, hist, True)[:, 1:]
    out = {"ok": ok, "touched": (seen & (node[None, :] == own[:, None])).sum(1)}
    for name, lp in (("tree", tree), ("flat", flat)):
        mass = torch.zeros(lp.shape[0], int(node.max()) + 1, device=lp.device).index_add_(1, node, lp[:, 1:].exp())
        m_own = mass.gather(1, own[:, None]).squeeze(1)
        l_own = lp.gather(1, target[:, None]).squeeze(1)
        inside = node[None, :] == own[:, None]
        out[f"{name}_node"] = m_own.log()
        out[f"{name}_item"] = l_own - m_own.log()
        out[f"{name}_node_rank"] = (mass >= m_own[:, None]).sum(1)
        out[f"{name}_item_rank"] = ((lp[:, 1:] >= l_own[:, None]) & inside).sum(1)
    return out


def touched_counts(data, codes: torch.Tensor, drop: int, max_len: int, batch: int = 4096) -> np.ndarray:
    """Per user, for the target left after dropping `drop` rows: how many distinct history items of its window (max_len
    rows) sit in the cluster of the target (first level of codes [N, levels]). The `touched` of level_report, without
    a model: it depends on the tree and the history alone."""
    k = int(codes[:, 0].max()) + 1
    group = torch.cat([torch.tensor([k]), codes[:, 0].long().cpu()])  # item id -> cluster, k for item 0
    out = []
    for users in torch.arange(data.n_users).split(batch):
        w = data.window(users, drop, max_len)
        item = w["item"].cpu()
        rows = torch.arange(item.shape[0])
        target = item[rows, w["n"].cpu() - 1]
        hist = item.clone()
        hist[rows, w["n"].cpu() - 1] = 0
        h = torch.where(group[hist] == group[target][:, None], hist, torch.zeros_like(hist)).sort(1).values
        out.append(((h[:, 1:] != h[:, :-1]) & (h[:, 1:] > 0)).sum(1) + (h[:, 0] > 0))
    return torch.cat(out).numpy()


@torch.no_grad()
def touched_calibration(model, w: dict, edges: tuple[int, ...] = (1, 2, 5)) -> dict[str, torch.Tensor]:
    """How much probability each head of a tree model with a flat head gives to the nodes (clusters) the history has
    touched how often, next to where the target of each window actually falls.

    A node's count is the number of distinct history items that sit in it; edges cut the counts into buckets ((1, 2, 5): none,
    one, 2-4, 5 or more). tree_mass / flat_mass [M, B]: the head's probability summed over the nodes of each bucket
    (history items removed from both heads as in level_report); target [M]: the bucket of the target's node; nodes
    [M, B]: how many nodes fall in each bucket; ok as in level_report."""
    model.eval()
    rows = torch.arange(w["n"].numel(), device=w["item"].device)
    target = w["item"][rows, w["n"] - 1]
    hist = model._history(w)
    tree = model.score(w).float().scatter(1, hist, float("-inf"))
    flat = torch.log_softmax(model.flat_score(w).float().scatter(1, hist, float("-inf")), -1)
    node = getattr(model, f"node{model.levels - 1}")  # [N]: the parent node of each item
    k, m = int(node.max()) + 1, tree.shape[0]
    seen = torch.zeros_like(tree, dtype=torch.bool).scatter_(1, hist, True)[:, 1:]
    count = torch.zeros(m, k, device=tree.device).index_add_(1, node, seen.float())
    bucket = torch.bucketize(count, torch.tensor(edges, device=tree.device, dtype=count.dtype), right=True)  # [M, k]
    b = len(edges) + 1
    out = {"ok": ~(hist == target[:, None]).any(1), "target": bucket.gather(1, node[(target - 1).clamp(min=0)][:, None]).squeeze(1),
           "nodes": torch.zeros(m, b, dtype=torch.long, device=tree.device).scatter_add_(1, bucket, torch.ones_like(bucket))}
    for name, lp in (("tree", tree), ("flat", flat)):
        mass = torch.zeros(m, k, device=tree.device).index_add_(1, node, lp[:, 1:].exp())
        out[f"{name}_mass"] = torch.zeros(m, b, device=tree.device).scatter_add_(1, bucket, mass)
    return out


@torch.no_grad()
def vector_gain(model, w: dict) -> dict[str, torch.Tensor]:
    """What the cluster vectors of a two-level model add to the target of each window (its last row).

    with / without [M]: the target's log-probability as the model scores it and with the vectors left out of the cluster
    scores (cfg node_vec off: a cluster is then the log-sum-exp of its unseen items, which needs protos_tie). bonus [M]:
    the score of the target's cluster with its vector minus without; with one query for both steps the vectors add
    exactly this, softplus(z v_c - log of the mass of the cluster's unseen items), to every item of a cluster on top of
    the flat softmax. ok and touched as in level_report."""
    if not model.tied:
        raise ValueError("vector_gain compares a cluster with and without its own vector: needs protos_tie")
    model.eval()
    rows = torch.arange(w["n"].numel(), device=w["item"].device)
    target = w["item"][rows, w["n"] - 1]
    hist = model._history(w)
    h = model.states(w)[rows, w["n"] - 2].float()
    dense, bias = model._dense(hist), model._last_bias(w)
    node = getattr(model, f"node{model.levels - 1}")  # [N]: the parent node of each item
    own = node[(target - 1).clamp(min=0)]
    seen = torch.zeros(len(rows), node.numel() + 1, dtype=torch.bool, device=hist.device).scatter_(1, hist, True)[:, 1:]
    out = {"ok": ~(hist == target[:, None]).any(1), "touched": (seen & (node[None, :] == own[:, None])).sum(1)}
    keep, cluster = model.node_vec, {}
    try:
        for name, on in (("with", True), ("without", False)):
            model.node_vec = on
            out[name] = model.score(w).float().gather(1, target[:, None]).squeeze(1)
            z, extra = model._zx(0, h)
            logit = model._code_logits(0, z.float(), torch.zeros_like(own), extra, dense, bias)
            cluster[name] = logit.gather(1, own[:, None]).squeeze(1)
    finally:
        model.node_vec = keep
    out["bonus"] = cluster["with"] - cluster["without"]
    return out


@torch.no_grad()
def mixed_scores(model, w: dict, a: float) -> torch.Tensor:
    """Item log-scores [B, N + 1] of a tree model with a flat head when the node of an item (its parent in the tree) is
    drawn from the geometric mixture tree^(1 - a) * flat^a of the two heads' node distributions and the item inside the
    node from the tree. a = 0 is the tree (renormalised), a = 1 the flat head's nodes with the tree's items; history items and item 0
    score -inf. A diagnostic: is the evidence the two heads have about the node the same evidence?"""
    model.eval()
    hist = model._history(w)
    tree = model.score(w).float().scatter(1, hist, float("-inf"))
    flat = torch.log_softmax(model.flat_score(w).float().scatter(1, hist, float("-inf")), -1)
    node = getattr(model, f"node{model.levels - 1}")
    mass = [torch.zeros(tree.shape[0], int(node.max()) + 1, device=tree.device).index_add_(1, node, lp[:, 1:].exp()).clamp(min=1e-30).log()
            for lp in (tree, flat)]
    shift = torch.log_softmax((1 - a) * mass[0] + a * mass[1], -1) - mass[0]
    out = tree.clone()
    out[:, 1:] = tree[:, 1:] + shift[:, node]
    return out


@torch.no_grad()
def evaluate_mixed(model, data, drop: int, a: float, batch: int = 1024) -> np.ndarray:
    """Rank of each user's target by mixed_scores (0 = test, 1 = validation, as evaluate)."""
    out = []
    for users in torch.arange(data.n_users).split(batch):
        w, target, history = _targets(model, data, users, drop)
        out.append(ranks_from_scores(mixed_scores(model, w, a), target, history).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def prefiltered_scores(model, w: dict, first: int, keep: int, by: str = "count") -> torch.Tensor:
    """Item log-probabilities [B, N + 1] of a protos_tie model whose cluster step runs in two passes. Pass 1 scores
    every cluster from its own vector and its first `first` unseen items and keeps the `keep` best clusters; pass 2
    gives those the model's own logits (all the items that speak for them), normalised over the kept clusters. The
    items of the other clusters and of the history get -inf; with every cluster kept this is the model itself.
    by: which items come first in pass 1. "count" = the order of the tree (the most shown items of the cluster);
    "bias" = the items of the cluster with the highest item-by-time bias at this request (a table lookup per day,
    no dot product), taken among the items that speak for the cluster in the model."""
    rows, last = torch.arange(w["n"].numel(), device=w["n"].device), w["n"] - 2
    hist = model._history(w)
    tree = model.score(w).float().scatter(1, hist, float("-inf"))
    z, extra = model._zx(0, model.states(w)[rows, last].float())
    dead = model._dense(hist) if model.cfg.get("leaf_mask") else None
    used = model.allowed0[0]  # [k]: the first-level codes that lead to an item
    bias = model._last_bias(w)
    args = (0, z.float(), torch.zeros_like(last), extra, dead, bias)
    if by == "bias":
        if bias is None:
            raise ValueError("by = 'bias' orders the items by the item-by-time bias: the model has none (cfg tbias)")
        items = model.proto_items  # [k, m] item ids, 0 = no such item
        top = bias.float()[:, items].masked_fill(items == 0, float("-inf")).argsort(-1, descending=True)[..., :first]
        pick = {"members": items.expand(len(last), -1, -1).gather(2, top)}  # [B, k, first]
    elif by == "count":
        pick = {"first": first}
    else:
        raise ValueError(f"by = {by!r}")
    with torch.autocast(z.device.type, enabled=False):  # a matmul under autocast would come back in half precision
        fine = model._code_logits(*args).float().masked_fill(~used, float("-inf"))
        coarse = model._code_logits(*args, **pick).float().masked_fill(~used, float("-inf"))
    kept = torch.zeros_like(fine, dtype=torch.bool).scatter_(1, coarse.topk(min(keep, int(used.sum())), dim=1).indices, True)
    shift = torch.log_softmax(fine.masked_fill(~kept, float("-inf")), -1) - torch.log_softmax(fine, -1)
    shift = torch.where(kept, shift, torch.full_like(shift, float("-inf")))  # [B, k]: the same constant on every kept code
    out = tree.clone()
    out[:, 1:] = tree[:, 1:] + shift[:, model.codes[:, 0]]
    return out


@torch.no_grad()
def evaluate_prefiltered(model, data, drop: int, first: int, keep: int, batch: int = 1024, by: str = "count") -> np.ndarray:
    """Rank of each user's target by prefiltered_scores (0 = test, 1 = validation, as evaluate)."""
    model.eval()
    out = []
    for users in torch.arange(data.n_users).split(batch):
        w, target, history = _targets(model, data, users, drop)
        out.append(ranks_from_scores(prefiltered_scores(model, w, first, keep, by), target, history).cpu())
    return torch.cat(out).numpy()


def output_dot_products(n_items: int, k: int, first: int, keep: int = 0, beam: int = 50) -> int:
    """Dot products of the output side per request for a two-level tree of k clusters (the flat softmax costs n_items):
    every cluster's vector and its first `first` items, with keep > 0 the other items of the `keep` clusters a second
    pass rescores, and the items of the clusters the last step expands (`beam` of them, at most the kept ones)."""
    per = n_items / k
    cost = k + k * min(first, per) + (keep * max(per - first, 0) if keep else 0) + (min(beam, keep) if keep else beam) * per
    return round(cost)
