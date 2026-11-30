"""Paired funnel comparisons from the per-user metrics that run.py and listwise.py store (fuser_<split>.npz): each
variant's own order and its fusion with the retrieval order, against the retrieval order and against a base variant.

    python scripts/pure/rank/funnel_pairs.py --match fin5_,fin6_ --split test --base fin5_e0

Per-user hr@10 / ndcg@10 are averaged over a variant's seeds first (the same number of seeds on both sides), then the
difference is bootstrapped over users. ** marks an interval that excludes 0.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.config import RUNS_DIR
from kurec.pure.rank.analysis import collect
from kurec.pure.recall.analysis import paired_bootstrap


def diff(a, b):
    d, lo, hi = paired_bootstrap(a, b)
    star = "**" if lo > 0 or hi < 0 else ""
    return f"{star}{d:+.4f}{star} [{lo:+.4f}, {hi:+.4f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", required=True, help="comma list of variant-name prefixes")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--base", default="", help="variant to compare the others with (besides the retrieval order)")
    ap.add_argument("--fuse", default="0.25")
    a = ap.parse_args()
    runs = collect(RUNS_DIR)
    pre = tuple(a.match.split(","))
    load = lambda n: [dict(np.load(d / f"fuser_{a.split}.npz")) for _, d in sorted(runs[n].items()) if (d / f"fuser_{a.split}.npz").exists()]  # noqa: E731
    names = [n for n in sorted(runs) if n.startswith(pre) or n == a.base]
    data = {n: load(n) for n in names}
    data = {n: v for n, v in data.items() if v}
    f = f"fuse{float(a.fuse)}/"
    mean = lambda ps, k, n=None: np.mean([p[k] for p in ps[:n]], axis=0)  # noqa: E731
    cols = ["HR@10", "Δ 对召回原序", "NDCG@10", "Δ 对召回原序", "融合 HR@10", "Δ 对召回原序", "融合 NDCG@10", "Δ 对召回原序"]
    if a.base:
        cols += [f"Δ HR@10 对 {a.base}", f"Δ 融合 NDCG@10 对 {a.base}"]
    print("| variant | seeds | " + " | ".join(cols) + " |")
    print("|" + " --- |" * (len(cols) + 2))
    for n, ps in data.items():
        seed = lambda k: f"{np.mean([np.nanmean(p[k]) for p in ps]):.4f} ± {np.std([np.nanmean(p[k]) for p in ps]):.4f}"  # noqa: E731
        has_ref = "recall/hr@10" in ps[0]
        ref = lambda k: diff(mean(ps, k), ps[0]["recall/" + k.split("/")[-1]]) if has_ref else "—"  # noqa: E731
        cells = [seed("hr@10"), ref("hr@10"), seed("ndcg@10"), ref("ndcg@10")]
        cells += [seed(f + "hr@10"), ref(f + "hr@10"), seed(f + "ndcg@10"), ref(f + "ndcg@10")] if f + "hr@10" in ps[0] else ["—"] * 4
        if a.base and a.base in data:
            b = data[a.base]
            k = min(len(ps), len(b))
            cells += ["基线", "基线"] if n == a.base else [diff(mean(ps, "hr@10", k), mean(b, "hr@10", k)),
                                                        diff(mean(ps, f + "ndcg@10", k), mean(b, f + "ndcg@10", k)) if f + "ndcg@10" in ps[0] and f + "ndcg@10" in b[0] else "—"]
        print(f"| {n} | {len(ps)} | " + " | ".join(cells) + " |")
    any_ref = next((ps[0] for ps in data.values() if "recall/hr@10" in ps[0]), None)
    if any_ref is not None:
        print(f"\n召回原序：HR@10 {np.nanmean(any_ref['recall/hr@10']):.4f}，NDCG@10 {np.nanmean(any_ref['recall/ndcg@10']):.4f}"
              f"（{int((~np.isnan(any_ref['recall/hr@10'])).sum())} 个有正例的用户）")


if __name__ == "__main__":
    main()
