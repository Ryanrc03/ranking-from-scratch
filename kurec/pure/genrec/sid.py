"""Semantic IDs: every item becomes a short tuple of codes (one per level) by residual quantisation of an item vector.

rq_kmeans is the tokenizer of OneRec (k-means on the residual of the previous level); make_unique moves colliding items
to free codes of the last level so that a code tuple names exactly one item; prefix_tables turns the codes into the
lookup tables that constrained decoding and exact scoring walk level by level.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _sqdist(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return (x * x).sum(1, keepdim=True) - 2 * x @ c.T + (c * c).sum(1)[None, :]


def _balanced_assign(dist: torch.Tensor, cap: int, nearest: int = 32) -> torch.Tensor:
    """Each point to a center, at most `cap` points per center: (point, center) pairs are taken in order of distance
    (only the `nearest` centers of a point are tried first; a point they all refuse goes to the closest center with room)."""
    n, k = dist.shape
    near_d, near_c = dist.topk(min(nearest, k), dim=1, largest=False)
    near_d, near_c = near_d.cpu().numpy(), near_c.cpu().numpy()
    assign, room = np.full(n, -1), np.full(k, cap)
    for flat in np.argsort(near_d, axis=None, kind="stable"):
        i, j = divmod(int(flat), near_d.shape[1])
        c = near_c[i, j]
        if assign[i] < 0 and room[c] > 0:
            assign[i] = c
            room[c] -= 1
    rest = np.flatnonzero(assign < 0)
    if rest.size:
        full = dist[torch.as_tensor(rest, device=dist.device)].cpu().numpy()
        for i in rest[np.argsort(full.min(1))]:
            row = np.where(room > 0, dist[i].cpu().numpy(), np.inf)
            c = int(row.argmin())
            assign[i] = c
            room[c] -= 1
    return torch.as_tensor(assign, dtype=torch.long, device=dist.device)


def kmeans(x: torch.Tensor, k: int, iters: int = 50, seed: int = 0, balanced: bool = False,
           weight: torch.Tensor | None = None, cap: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Lloyd's k-means with k-means++ seeding. Returns centers [k, D] and the assignment [N]; an empty cluster takes the
    point that is farthest from its own center, so no cluster is empty when N >= k distinct points exist.
    balanced: no cluster may hold more than ceil(N / k) points (the tokenizer of OneRec), so every code is used;
    cap: the same with a limit of one's own. weight [N]: a point counts that many times (in the seeding and in the
    centers), so the centers follow the mass of the points rather than their number."""
    x = x.float()
    n = x.shape[0]
    wt = torch.ones(n, device=x.device) if weight is None else weight.float().to(x.device)
    cap = -(-n // k) if balanced else cap
    g = torch.Generator().manual_seed(seed)
    first = int(torch.multinomial(wt.double().cpu() / wt.double().sum().cpu(), 1, generator=g)) if weight is not None         else int(torch.randint(n, (1,), generator=g))
    centers = [x[first]]
    d = _sqdist(x, x[first][None]).squeeze(1).clamp(min=0)
    for _ in range(1, k):
        p = (d * wt).double().cpu()
        nxt = int(torch.multinomial(p / p.sum(), 1, generator=g)) if float(p.sum()) > 0 else int(torch.randint(n, (1,), generator=g))
        centers.append(x[nxt])
        d = torch.minimum(d, _sqdist(x, x[nxt][None]).squeeze(1).clamp(min=0))
    c = torch.stack(centers)
    for it in range(iters + 1):
        dist = _sqdist(x, c)
        own, assign = dist.min(1)
        if cap:
            assign = _balanced_assign(dist, cap)
            own = dist.gather(1, assign[:, None]).squeeze(1)
        count = torch.bincount(assign, minlength=k)
        empty = (count == 0).nonzero().squeeze(1)
        if empty.numel():  # hand the farthest points to the empty clusters
            far = own.argsort(descending=True)[:empty.numel()]
            assign[far] = empty
            count = torch.bincount(assign, minlength=k)
        if it == iters:
            break
        mass = torch.zeros(k, device=x.device).index_add_(0, assign, wt)
        new = torch.zeros_like(c).index_add_(0, assign, x * wt[:, None]) / mass.clamp(min=1e-12)[:, None]
        new = torch.where((count > 0)[:, None], new, c)
        if torch.allclose(new, c, atol=1e-7):
            c = new
            break
        c = new
    return c, assign


def cluster_codes(assign: torch.Tensor, k: int, order: torch.Tensor | None = None) -> torch.Tensor:
    """Two-level codes [N, 2] of a clustering: the cluster, then the item's number inside its cluster: by ascending
    `order` [N] when given (e.g. minus the item's count: the most shown item of a cluster is its item 0), else in item
    order. The second code names an item, it carries no meaning of its own: a tree for the item-leaf models."""
    assign = assign.long().cpu()
    n = assign.numel()
    count = torch.bincount(assign)
    if int(count.max()) > k:
        raise ValueError(f"a cluster holds {int(count.max())} items but a level has {k} codes")
    rank = torch.arange(n) if order is None else torch.argsort(torch.argsort(order.cpu(), stable=True), stable=True)
    perm = torch.argsort(assign * n + rank, stable=True)
    start = torch.cumsum(count, 0) - count
    inside = torch.empty_like(assign)
    inside[perm] = torch.arange(n) - start[assign[perm]]
    return torch.stack([assign, inside], 1)


def anchor_assign(x: torch.Tensor, weight: torch.Tensor, k: int, cap: int | None = None) -> torch.Tensor:
    """Clusters around the k heaviest items: anchor r (heaviest first) is cluster r, every other item joins the nearest
    anchor (squared distance; with cap, at most that many items per cluster, closest pairs first)."""
    x = x.float()
    anchors = torch.argsort(weight.float(), descending=True, stable=True)[:k]
    dist = _sqdist(x, x[anchors]).clamp(min=0)
    dist[anchors] = float("inf")
    dist[anchors, torch.arange(k, device=x.device)] = -1.0  # an anchor is the first member of its own cluster
    if cap:
        return _balanced_assign(dist, cap, nearest=k).cpu()
    return dist.argmin(1).cpu()


def rq_kmeans(x: torch.Tensor, levels: int = 3, k: int = 256, iters: int = 50, seed: int = 0, balanced: bool = False):
    """Residual k-means: level l clusters what the levels before it left over. Returns codes [N, L] and the codebooks."""
    residual, codes, books = x.float().clone(), [], []
    for lv in range(levels):
        c, a = kmeans(residual, k, iters, seed + lv, balanced)
        codes.append(a)
        books.append(c)
        residual = residual - c[a]
    return torch.stack(codes, 1).long(), books


def make_unique(codes: torch.Tensor, x: torch.Tensor, books: list[torch.Tensor]) -> torch.Tensor:
    """Give every item its own code tuple by re-assigning the last level inside each group of items that share the
    earlier levels: the assignment with the smallest total distance to the last codebook in which no code repeats.
    Groups without a collision keep their codes."""
    codes = codes.clone()
    k = books[-1].shape[0]
    residual = x.float() - sum(b[codes[:, lv]] for lv, b in enumerate(books[:-1]))
    _, group = torch.unique(codes[:, :-1], dim=0, return_inverse=True)
    order = torch.argsort(group, stable=True)
    bounds = torch.bincount(group).cumsum(0).tolist()
    start = 0
    for end in bounds:
        idx = order[start:end]
        start = end
        if idx.numel() > k:
            raise ValueError(f"{idx.numel()} items share a prefix but the last level has {k} codes")
        if codes[idx, -1].unique().numel() == idx.numel():
            continue
        cost = _sqdist(residual[idx], books[-1].float()).cpu().numpy()
        rows, cols = linear_sum_assignment(cost)
        codes[idx[torch.as_tensor(rows)], -1] = torch.as_tensor(cols, dtype=codes.dtype, device=codes.device)
    return codes


def rows_per_item(offset: np.ndarray, item: np.ndarray, n_items: int, drop: int = 2) -> np.ndarray:
    """Rows per item (items 1..n_items) of sequences stored back to back (user u: item[offset[u]:offset[u + 1]]) once
    the last `drop` rows of every user are removed: the counts the training rows of that phase show."""
    keep = np.ones(len(item), bool)
    for d in range(1, drop + 1):
        keep[offset[1:] - d] = False
    return np.bincount(item[keep], minlength=n_items + 1)[1:]


def random_codes(n: int, levels: int, k: int, seed: int = 0) -> torch.Tensor:
    """n distinct code tuples drawn uniformly: the control without any structure."""
    flat = np.random.default_rng(seed).choice(k ** levels, size=n, replace=False)
    return torch.as_tensor(np.stack([(flat // k ** (levels - 1 - lv)) % k for lv in range(levels)], 1), dtype=torch.long)


def sid_stats(codes: torch.Tensor, k: int) -> dict:
    """Collisions (items that share their full code), the codes in use and their perplexity per level, and the number
    of distinct prefixes of each depth."""
    n, levels = codes.shape
    _, inv, count = torch.unique(codes, dim=0, return_inverse=True, return_counts=True)
    used, ppl = [], []
    for lv in range(levels):
        p = torch.bincount(codes[:, lv], minlength=k).double() / n
        used.append(int((p > 0).sum()))
        ppl.append(float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())))
    return {
        "items": n, "unique": int(count.numel()), "collision_rate": float((count[inv] > 1).double().mean()),
        "largest_group": int(count.max()), "used": used, "perplexity": ppl,
        "prefixes": [int(torch.unique(codes[:, :lv + 1], dim=0).shape[0]) for lv in range(levels)],
    }


def prefix_tables(codes: torch.Tensor, k: int) -> dict:
    """The code tree as tables, for codes [N, L] of the items 1..N (every row distinct).

    A node of depth l is a distinct prefix of l codes (depth 0 is the root, node 0). Per level l:
    allowed[l] [P_l, k] says which codes continue a node, child[l] [P_l, k] gives the node of depth l + 1 they lead to
    (-1 when not allowed; after the last level it is the item id), item_prefix[l] [N] is each item's node of depth l.
    """
    n, levels = codes.shape
    if torch.unique(codes, dim=0).shape[0] != n:
        raise ValueError("codes are not unique")
    node = torch.zeros(n, dtype=torch.long)
    out = {"n_prefix": [], "allowed": [], "child": [], "item_prefix": [], "codes": codes.clone(), "k": k}
    for lv in range(levels):
        p = int(node.max()) + 1
        out["n_prefix"].append(p)
        out["item_prefix"].append(node.clone())
        child = torch.full((p, k), -1, dtype=torch.long)
        if lv == levels - 1:
            nxt = torch.arange(1, n + 1)
        else:
            _, nxt = torch.unique(node * k + codes[:, lv], return_inverse=True)
        child[node, codes[:, lv]] = nxt
        out["child"].append(child)
        out["allowed"].append(child >= 0)
        node = nxt
    return out


def prepare(x: torch.Tensor, pca: int = 0) -> torch.Tensor:
    """Centre the item vectors, optionally keep their first `pca` principal axes, and scale so that the mean squared
    norm is 1 (two sources prepared this way can be concatenated with equal weight)."""
    x = x.float() - x.float().mean(0, keepdim=True)
    if pca:
        _, _, v = torch.linalg.svd(x, full_matrices=False)
        x = x @ v[:pca].T
    return x / x.norm(dim=1).pow(2).mean().sqrt()


def purity(cluster: torch.Tensor, label: list) -> float:
    """Share of the items whose label is the most frequent label of their cluster."""
    names = {v: i for i, v in enumerate(dict.fromkeys(label))}
    lab = torch.tensor([names[v] for v in label])
    table = torch.zeros(int(cluster.max()) + 1, len(names), dtype=torch.long)
    table.index_put_((cluster.long().cpu(), lab), torch.ones_like(lab), accumulate=True)
    return float(table.max(1).values.sum()) / len(label)


def rq_vae(x: torch.Tensor, levels: int = 3, k: int = 256, latent: int = 32, hidden: tuple = (512, 256, 128), steps: int = 3000,
           lr: float = 1e-3, beta: float = 0.25, seed: int = 0):
    """RQ-VAE (the tokenizer of TIGER and MiniOneRec): an MLP encoder to a small latent, residual quantisation there
    with learnt codebooks (started from residual k-means of the untrained latents), an MLP decoder back; trained in
    full batches on reconstruction + codebook + beta * commitment loss with a straight-through gradient.
    The input is divided by its root mean square first: with small inputs the reconstruction loss is negligible next
    to the quantisation loss and the encoder collapses every latent to one point.
    Returns codes [N, L], the latents [N, latent], the codebooks and {"recon": final reconstruction MSE, input units}."""
    torch.manual_seed(seed)
    rms = x.float().pow(2).mean().sqrt().clamp(min=1e-12)
    x = x.float() / rms
    dims = [x.shape[1], *hidden, latent]

    def mlp(sizes):
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
        return torch.nn.Sequential(*layers[:-1])

    enc, dec = mlp(dims).to(x.device), mlp(dims[::-1]).to(x.device)
    with torch.no_grad():
        r, init = enc(x), []
        for lv in range(levels):
            c, a = kmeans(r, k, 20, seed + lv)
            init.append(c.clone())
            r = r - c[a]
    books = [torch.nn.Parameter(c) for c in init]
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters(), *books], lr=lr)

    def quantize(z):
        residual, codes, loss, zq = z, [], 0.0, 0.0
        for b in books:
            c = _sqdist(residual, b).argmin(1)
            e = b[c]
            loss = loss + ((e - residual.detach()) ** 2).mean() + beta * ((residual - e.detach()) ** 2).mean()
            zq, residual = zq + e, residual - e.detach()
            codes.append(c)
        return z + (zq - z).detach(), torch.stack(codes, 1), loss

    for _ in range(steps):
        z = enc(x)
        zq, _, qloss = quantize(z)
        loss = ((dec(zq) - x) ** 2).mean() + qloss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        z = enc(x)
        zq, codes, _ = quantize(z)
        recon = float(((dec(zq) - x) ** 2).mean() * rms ** 2)
    return codes.long(), z.detach(), [b.detach().clone() for b in books], {"recon": recon}
