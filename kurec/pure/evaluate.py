"""Snapshot evaluator: top-K per user from a scoring function, then recall / ndcg / hr on std and random ground truth."""
from __future__ import annotations

import math

import numpy as np
import polars as pl
import torch

from kurec.metrics import grouped_auc_sorted, ranking_metrics, topk_hits
from kurec.pure.data import PURE_DIR, SNAPSHOT, SPLITS
from kurec.pure.snapshot import EventIndex, ground_truth, load_events, seen_pairs

GT_SETS = {"std": (0, "is_click"), "rand": (1, "is_click"), "std_lv": (0, "long_view"), "rand_lv": (1, "long_view")}
KS = (10, 50, 100, 500, 1000)  # cut-offs wider than the ranked list are skipped


class PureData:
    """Everything loaded once: events, sizes, train clicks, event indexes."""

    def __init__(self, processed_dir=PURE_DIR):
        self.dir = processed_dir
        self.ev = load_events(processed_dir)
        self.n_users = int(self.ev["u"].max()) + 1
        self.n_items = pl.read_parquet(processed_dir / "video_index.parquet").height
        clicks = self.ev.filter((pl.col("is_click") == 1) & (pl.col("is_hate") == 0))
        self.train_pos = clicks.filter((pl.col("split") == 0) & (pl.col("is_rand") == 0))
        self.click_index = EventIndex(clicks, self.n_users)
        self.all_index = EventIndex(self.ev, self.n_users)
        self.item_clicks = np.bincount(self.train_pos["i"].to_numpy(), minlength=self.n_items).astype(np.float64)


class Evaluator:
    def __init__(self, data: PureData, name: str, device: str = "cuda"):
        self.data, self.name, self.device = data, name, device
        self.t = SNAPSHOT[name]
        self.n_users, self.n_items = data.n_users, data.n_items
        self.gt = {k: ground_truth(data.ev, SPLITS[name], r, lab, self.n_users, self.n_items) for k, (r, lab) in GT_SETS.items()}
        self.gt_dense = {}
        for k, (keys, _) in self.gt.items():
            m = torch.zeros(self.n_users * self.n_items, dtype=torch.bool, device=device)
            m[torch.as_tensor(keys, device=device)] = True
            self.gt_dense[k] = m.view(self.n_users, self.n_items)
        self._disc = 1.0 / torch.log2(torch.arange(max(KS), device=device) + 2.0)
        self._ideal = torch.cat([torch.zeros(1, device=device), torch.cumsum(self._disc, 0)])
        su, si = seen_pairs(data.ev, self.t)
        self.seen = torch.zeros(self.n_users, self.n_items, dtype=torch.bool, device=device)
        self.seen[torch.as_tensor(su, device=device), torch.as_tensor(si, device=device)] = True
        order = np.argsort(np.argsort(data.item_clicks, kind="stable"), kind="stable")
        self.pop_pct = order / (self.n_items - 1)
        # every randomly exposed (u, i) in the window with its label: a fully labelled, uniformly sampled list per user
        rl = (data.ev.filter((pl.col("split") == SPLITS[name]) & (pl.col("is_rand") == 1))
              .group_by("u", "i").agg(pl.col("is_click").max(), pl.col("long_view").max()).sort("u", "i"))
        self.rl_u, self.rl_i = rl["u"].to_numpy().astype(np.int64), rl["i"].to_numpy().astype(np.int64)
        self.rl_y = {"click": rl["is_click"].to_numpy(), "lv": rl["long_view"].to_numpy()}
        self._rl_u = torch.as_tensor(self.rl_u, device=device)
        self._rl_i = torch.as_tensor(self.rl_i, device=device)
        self._rl_start = np.searchsorted(self.rl_u, np.arange(self.n_users + 1))

    @torch.no_grad()
    def rank(self, score_fn, k: int = 500, chunk: int = 2048):
        """score_fn(u: LongTensor[c]) -> FloatTensor[c, n_items].
        Returns (top-k per user with items seen before the snapshot removed, scores of the random-exposure list)."""
        out = np.empty((self.n_users, k), dtype=np.int16)
        rl = np.empty(self.rl_u.size, dtype=np.float32)
        for lo in range(0, self.n_users, chunk):
            hi = min(lo + chunk, self.n_users)
            u = torch.arange(lo, hi, device=self.device)
            s = score_fn(u).float()
            a, b = self._rl_start[lo], self._rl_start[hi]
            rl[a:b] = s[self._rl_u[a:b] - lo, self._rl_i[a:b]].cpu().numpy()
            s = s.masked_fill(self.seen[u], float("-inf"))
            out[lo:hi] = s.topk(k, dim=1).indices.cpu().numpy().astype(np.int16)
        return out, rl

    def topk(self, score_fn, k: int = 500, chunk: int = 2048) -> np.ndarray:
        return self.rank(score_fn, k, chunk)[0]

    def per_user(self, topk: np.ndarray, gt: str, ks=KS) -> dict[str, np.ndarray]:
        ks = [k for k in ks if k <= topk.shape[1]]
        keys, n_pos = self.gt[gt]
        return ranking_metrics(topk_hits(topk, keys, self.n_items), n_pos, ks)

    def _gpu_metrics(self, topk_t: torch.Tensor, gt: str) -> dict:
        """Mean recall / ndcg / hr over users with positives, computed on the GPU (same numbers as per_user)."""
        n_pos = torch.as_tensor(self.gt[gt][1], device=self.device)
        rows = torch.nonzero(n_pos > 0).squeeze(1)
        hits = self.gt_dense[gt][rows[:, None], topk_t[rows]].float()
        npos = n_pos[rows].float()
        ch, cd = torch.cumsum(hits, 1), torch.cumsum(hits * self._disc[None, : hits.shape[1]], 1)
        out = {}
        for k in [k for k in KS if k <= hits.shape[1]]:
            rec = ch[:, k - 1] / npos
            out[f"recall@{k}"] = rec.mean().item()
            out[f"hr@{k}"] = (ch[:, k - 1] > 0).float().mean().item()
            out[f"ndcg@{k}"] = (cd[:, k - 1] / self._ideal[npos.clamp(max=k).long()]).mean().item()
            if k == 100:
                out["recall@100_se"] = (rec.std() / math.sqrt(rows.numel())).item()
        out["n_users"] = rows.numel()
        return out

    def rand_gauc(self, rl_scores: np.ndarray, label: str = "click") -> float:
        """Sample-weighted per-user AUC over the uniformly exposed list (unbiased within-user ranking)."""
        a, n, _ = grouped_auc_sorted(self.rl_y[label], rl_scores, self.rl_u)
        keep = ~np.isnan(a)
        return float(np.average(a[keep], weights=n[keep]))

    def rand_auc_per_user(self, rl_scores: np.ndarray, label: str = "click"):
        """(auc, n) per user that has random exposures, in user order; NaN where the user has a single class."""
        a, n, _ = grouped_auc_sorted(self.rl_y[label], rl_scores, self.rl_u)
        return a, n

    def evaluate(self, topk, rl_scores: np.ndarray | None = None) -> dict:
        if isinstance(topk, tuple):
            topk, rl_scores = topk
        out = {}
        topk_t = torch.as_tensor(topk.astype(np.int64), device=self.device)
        for gt in GT_SETS:
            m = self._gpu_metrics(topk_t, gt)
            names = ["recall@10", "recall@50", "recall@100", "hr@10", "ndcg@10"]
            if gt in ("std", "rand"):
                names += ["recall@500", "recall@1000", "ndcg@100", "recall@100_se"]
            for n in names:  # cut-offs wider than the list are absent
                if n in m:
                    out[f"{gt}/{n}"] = m[n]
            out[f"{gt}/n_users"] = m["n_users"]
        if rl_scores is not None:
            out["rand/gauc"] = self.rand_gauc(rl_scores, "click")
            out["rand/gauc_lv"] = self.rand_gauc(rl_scores, "lv")
        top = topk[:, :100].astype(np.int64)
        out["coverage@100"] = float(np.unique(top).size / self.n_items)
        out["pop_pct@100"] = float(self.pop_pct[top].mean())
        return out


def fmt(m: dict) -> str:
    g = f"rand GAUC {m['rand/gauc']:.4f} | " if "rand/gauc" in m else ""
    return (g + f"rand R@50/100/500 {m['rand/recall@50']:.4f}/{m['rand/recall@100']:.4f}/{m['rand/recall@500']:.4f} "
            f"| std {m['std/recall@50']:.4f}/{m['std/recall@100']:.4f}/{m['std/recall@500']:.4f} "
            f"| ndcg@100 r/s {m['rand/ndcg@100']:.4f}/{m['std/ndcg@100']:.4f} | hr@10 std {m['std/hr@10']:.4f} "
            f"| cov {m['coverage@100']:.3f} pop {m['pop_pct@100']:.3f}")
