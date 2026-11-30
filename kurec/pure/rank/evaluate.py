"""Two ways of scoring a ranker on KuaiRand-Pure.

Exposure rows (RowEval): every tab-1 exposure of the window is scored with the features of its own time; GAUC per task
on standard exposures (biased) and on random exposures (unbiased), side by side. This is the model-selection ruler.

Snapshot funnel (funnel): the retrieval candidates of each user are scored at the snapshot time T and re-ordered; the
top of the list is checked against the window's clicks with the retrieval-stage Evaluator, so numbers are comparable
with docs/RECALL_RESULTS.zh-CN.md.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from kurec.metrics import auc, calibration_ratio, grouped_auc_sorted, logloss
from kurec.pure.rank.data import LABELS, RankData

SHORT = {"is_click": "click", "long_view": "lv", "is_like": "like"}


def user_auc(y, p, g):
    """(per-user AUC with NaN for single-class users, per-user sample count), users in sorted order."""
    a, n, _ = grouped_auc_sorted(y, p, g)
    return a, n


def row_metrics(y: np.ndarray, p: np.ndarray, g: np.ndarray, tasks: list[str], prefix: str) -> dict:
    """y, p: [N, len(tasks)]. Sample-weighted GAUC, AUC, logloss and mean(p) / mean(y) per task."""
    out = {}
    for k, task in enumerate(tasks):
        s = SHORT[task]
        a, n = user_auc(y[:, k], p[:, k], g)
        keep = ~np.isnan(a)
        out[f"{prefix}/gauc_{s}"] = float(np.average(a[keep], weights=n[keep])) if keep.any() else float("nan")
        out[f"{prefix}/auc_{s}"] = auc(y[:, k], p[:, k])
        out[f"{prefix}/ll_{s}"] = logloss(y[:, k], p[:, k])
        out[f"{prefix}/calib_{s}"] = calibration_ratio(y[:, k], p[:, k])
    return out


def select_score(m: dict, tasks: list[str], rulers=("std", "rand")) -> float:
    """Mean GAUC of click and long view over the standard and the random ruler (the tasks the model has; like alone
    is too sparse to select on unless it is the only task)."""
    use = [SHORT[t] for t in tasks if t in ("is_click", "long_view")] or [SHORT[t] for t in tasks]
    return float(np.mean([m[f"{r}/gauc_{s}"] for r in rulers for s in use]))


class RowEval:
    """GAUC on the exposure rows of one window ("valid" or "test")."""

    def __init__(self, data: RankData, split: str, snap_t: int | None = None):
        self.data, self.split, self.snap_t = data, split, snap_t
        self.sets = {r: data.rows[f"{split}_{r}"] for r in ("std", "rand")}
        self.y = {r: rows["y"].cpu().numpy() for r, rows in self.sets.items()}
        self.g = {r: rows["u"].cpu().numpy() for r, rows in self.sets.items()}
        # "snap": the standard rows again, every feature frozen at snap_t (the window start). Within a user's few
        # rows, counters and histories that move with the user's own feedback are mechanically anti-correlated with
        # the next label (a positive row is preceded by fewer positives than a negative one); frozen features are not.
        if snap_t is not None:
            self.y["snap"], self.g["snap"] = self.y["std"], self.g["std"]

    def predict(self, model) -> dict[str, np.ndarray]:
        from kurec.pure.rank.train import predict
        # standard rows were chosen by the old system: p(feedback | exposed). Random rows were not: the joint score
        out = {r: predict(model, self.data, rows, joint=(r == "rand")) for r, rows in self.sets.items()}
        if self.snap_t is not None:
            from kurec.pure.rank.train import eval_batch, task_probs
            rows, parts, step = self.sets["std"], [], eval_batch(model, 1 << 16)
            with torch.no_grad():
                for a in range(0, rows["u"].numel(), step):
                    sl = slice(a, a + step)
                    b = self.data.pairs(rows["u"][sl], rows["i"][sl], self.snap_t, rows["tab"][sl], model.cfg.get("snap_stale", 0))
                    parts.append(task_probs(model, model(b, self.data), False).float().cpu().numpy())
            out["snap"] = np.concatenate(parts) if parts else np.zeros((0, len(model.tasks)), dtype=np.float32)
        return out

    def metrics(self, preds: dict[str, np.ndarray], tasks: list[str]) -> dict:
        cols = [LABELS.index(t) for t in tasks]
        m = {}
        for r, p in preds.items():
            m.update(row_metrics(self.y[r][:, cols], p, self.g[r], tasks, r))
        m["sel"] = select_score(m, tasks)
        if "snap" in preds:  # the same with the frozen-feature standard rows in place of the live ones
            m["sel_snap"] = select_score(m, tasks, ("snap", "rand"))
        return m

    def evaluate(self, model) -> dict:
        return self.metrics(self.predict(model), model.cfg["tasks"])

    def per_user(self, preds: dict[str, np.ndarray], tasks: list[str]) -> dict[str, np.ndarray]:
        """Per-user AUC and counts for paired bootstraps: {"std/click": auc, "std/click_n": n, ...}."""
        out = {}
        for r, p in preds.items():
            for k, task in enumerate(tasks):
                a, n = user_auc(self.y[r][:, LABELS.index(task)], p[:, k], self.g[r])
                out[f"{r}/{SHORT[task]}"], out[f"{r}/{SHORT[task]}_n"] = a.astype(np.float32), n.astype(np.float32)
        return out


@torch.no_grad()
def pair_scorer(model, data: RankData, t: int, tab: int = 1, chunk: int | None = None):
    """score(u, i) -> [N, n_tasks] probabilities of flat (u, i) pairs with features frozen at time t (joint with the
    exposure head when the model has one: snapshot pairs were not chosen by the old system)."""
    from kurec.pure.rank.train import eval_batch, task_probs
    model.eval()
    chunk = chunk or eval_batch(model, 100_000)

    def score(u, i):
        out = [task_probs(model, model(data.pairs(u[a:a + chunk], i[a:a + chunk], t, tab, model.cfg.get("snap_stale", 0)), data), True) for a in range(0, u.numel(), chunk)]
        return torch.cat(out) if out else torch.zeros(0, len(model.tasks), device=data.device)
    return score


@torch.no_grad()
def rerank(cands: np.ndarray, score, k: int | None = None, chunk_users: int = 512, device: str = "cuda") -> np.ndarray:
    """Re-order each user's candidates by score(u, i) -> [N] (higher first); keep the first k."""
    n, width = cands.shape
    k = width if k is None else k
    out = np.empty((n, k), dtype=np.int16)
    for lo in range(0, n, chunk_users):
        c = torch.as_tensor(cands[lo:lo + chunk_users].astype(np.int64), device=device)
        u = torch.arange(lo, lo + c.shape[0], device=device)[:, None].expand_as(c)
        s = score(u.reshape(-1), c.reshape(-1)).view(c.shape)
        out[lo:lo + c.shape[0]] = c.gather(1, s.topk(k, dim=1).indices).cpu().numpy().astype(np.int16)
    return out


@torch.no_grad()
def user_funnel(ev, top: np.ndarray, prefix: str = "") -> dict:
    """Per-user hr@10 and ndcg@10 of a ranked list against the standard clicks, for paired comparisons."""
    pu = ev.per_user(top, "std", ks=(10,))
    return {f"{prefix}hr@10": pu["hr@10"].astype(np.float32), f"{prefix}ndcg@10": pu["ndcg@10"].astype(np.float32)}


@torch.no_grad()
def funnel(model, data: RankData, ev, cands: np.ndarray, width: int, keep: int = 100, fuse: tuple = (),
           per_user: dict | None = None) -> dict:
    """Score each user's first `width` retrieval candidates at ev.t, order them by p(click) and by p(long view), and
    evaluate the first `keep` against the window's ground truth. Also scores the random-exposure list at the snapshot
    (the same list the retrieval stage reports rand GAUC on) and the scoring throughput in pairs per second.
    fuse: weights w; for each, the click order is fused with the retrieval order by reciprocal ranks,
    1 / (60 + retrieval rank) + w / (60 + ranker rank), and reported under f/fuse<w>/.
    per_user: a dict that receives per-user hr@10 / ndcg@10 (std clicks) of the retrieval order ("recall/"), the
    ranker's click order and each fused order ("fuse<w>/"), and under "top" the ranker's click order itself
    ([n_users, width] item ids), for fusing several rankers afterwards."""
    tasks = model.cfg["tasks"]
    sc = pair_scorer(model, data, ev.t)
    dev = data.device
    n = cands.shape[0]
    probs = torch.empty(n, width, len(tasks), device="cpu")
    if dev != "cpu":
        torch.cuda.synchronize()
    t0 = time.time()
    for lo in range(0, n, 512):
        c = torch.as_tensor(cands[lo:lo + 512, :width].astype(np.int64), device=dev)
        u = torch.arange(lo, lo + c.shape[0], device=dev)[:, None].expand_as(c)
        probs[lo:lo + c.shape[0]] = sc(u.reshape(-1), c.reshape(-1)).view(*c.shape, -1).cpu()
    if dev != "cpu":
        torch.cuda.synchronize()
    sec = time.time() - t0
    rl = sc(torch.as_tensor(ev.rl_u, device=dev), torch.as_tensor(ev.rl_i, device=dev)).cpu().numpy()
    base = torch.as_tensor(cands[:, :width].astype(np.int64))
    out = {"f/pairs_per_s": n * width / sec, "f/seconds": sec, "f/width": width}
    for task, gts in (("is_click", ("std", "rand")), ("long_view", ("std_lv", "rand_lv"))):
        if task not in tasks:
            continue
        k = tasks.index(task)
        top = base.gather(1, probs[:, :, k].topk(min(keep, width), dim=1).indices).numpy().astype(np.int16)
        m = ev.evaluate(top, rl[:, k])
        if per_user is not None and task == "is_click":
            per_user["top"] = base.gather(1, probs[:, :, k].argsort(dim=1, descending=True)).numpy().astype(np.int16)
            per_user.update(user_funnel(ev, top))
            per_user.update(user_funnel(ev, cands[:, :min(keep, width)], "recall/"))
        for gt in gts:
            for name in ("hr@10", "ndcg@10", "recall@10", "recall@50", "recall@100"):
                if f"{gt}/{name}" in m:
                    out[f"f/{gt}/{name}"] = m[f"{gt}/{name}"]
        out["f/rand/gauc" if task == "is_click" else "f/rand/gauc_lv"] = m["rand/gauc" if task == "is_click" else "rand/gauc_lv"]
    if fuse and "is_click" in tasks:
        from kurec.pure.recall.analysis import merge
        order = base.gather(1, probs[:, :, tasks.index("is_click")].argsort(dim=1, descending=True)).numpy().astype(np.int16)
        for w in fuse:
            top = merge([cands[:, :width], order], data.n_items, min(keep, width), weights=[1.0, float(w)], device=dev)
            m = ev.evaluate(top)
            if per_user is not None:
                per_user.update(user_funnel(ev, top, f"fuse{w}/"))
            for name in ("hr@10", "ndcg@10", "recall@10", "recall@50", "recall@100"):
                for gt in ("std", "rand"):
                    out[f"f/fuse{w}/{gt}/{name}"] = m[f"{gt}/{name}"]
    return out
