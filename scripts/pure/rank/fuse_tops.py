"""Reciprocal-rank fusion of the retrieval order with the stored orders of one or more rankers (top_<split>.npy,
written by run.py / listwise.py), evaluated on the snapshot funnel.

    python scripts/pure/rank/fuse_tops.py --split test --mix "fin5_e0:0.25" "fin5_e0:0.25,fin6_lw_set_tt:0.25"

Each --mix item is a comma list of <variant>:<weight>; the retrieval order always has weight 1. Seed k of every
variant in a mix is fused together (the first min(seeds) seeds), metrics are averaged over seeds, and the paired
difference to the retrieval order (and to the first mix) is bootstrapped over users on the seed-averaged per-user values.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.config import RUNS_DIR
from kurec.pure.evaluate import Evaluator, PureData
from kurec.pure.rank.analysis import collect
from kurec.pure.rank.evaluate import user_funnel
from kurec.pure.recall.analysis import merge, paired_bootstrap

CANDS = "20261118_095521_pure_recall_merge_k1000/top1000_{split}_rrf_tt_std_x4.npy"


def diff(a, b):
    d, lo, hi = paired_bootstrap(a, b)
    star = "**" if lo > 0 or hi < 0 else ""
    return f"{star}{d:+.4f}{star} [{lo:+.4f}, {hi:+.4f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid")
    ap.add_argument("--mix", nargs="+", required=True)
    ap.add_argument("--width", type=int, default=200)
    ap.add_argument("--keep", type=int, default=100)
    a = ap.parse_args()
    pure = PureData()
    ev = Evaluator(pure, a.split)
    cands = np.load(RUNS_DIR / CANDS.format(split=a.split))[:, :a.width]
    runs = collect(RUNS_DIR)
    base = user_funnel(ev, cands[:, :a.keep])
    print(f"{a.split}，召回原序：HR@10 {np.nanmean(base['hr@10']):.4f}，NDCG@10 {np.nanmean(base['ndcg@10']):.4f}\n")
    print("| 融合（召回序权重 1） | 种子 | HR@10 | NDCG@10 | Δ HR@10 对召回原序 | Δ NDCG@10 对召回原序 | Δ NDCG@10 对第一行 |")
    print("|" + " --- |" * 7)
    first = None
    for mix in a.mix:
        parts = [(p.split(":")[0], float(p.split(":")[1])) for p in mix.split(",")]
        tops = [[np.load(d / f"top_{a.split}.npy") for _, d in sorted(runs[n].items()) if (d / f"top_{a.split}.npy").exists()] for n, _ in parts]
        k = min(len(t) for t in tops)
        per = []
        for s in range(k):
            top = merge([cands] + [t[s][:, :a.width] for t in tops], pure.n_items, a.keep, weights=[1.0] + [w for _, w in parts], device="cuda")
            per.append(user_funnel(ev, top))
        hr, nd = (np.mean([p[key] for p in per], axis=0) for key in ("hr@10", "ndcg@10"))
        seed = lambda key: f"{np.mean([np.nanmean(p[key]) for p in per]):.4f} ± {np.std([np.nanmean(p[key]) for p in per]):.4f}"  # noqa: E731
        vs_first = "基线" if first is None else diff(nd, first)
        first = nd if first is None else first
        print(f"| {mix} | {k} | {seed('hr@10')} | {seed('ndcg@10')} | {diff(hr, base['hr@10'])} | {diff(nd, base['ndcg@10'])} | {vs_first} |")


if __name__ == "__main__":
    main()
