"""Summarise ranker runs per variant: seed mean (std), and the paired difference to a baseline variant.

    python scripts/pure/rank/table.py --base x_base --match "x_"            # valid, variants whose name starts with x_
    python scripts/pure/rank/table.py --base e_base --match "e_" --split test
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.config import RUNS_DIR
from kurec.pure.rank.analysis import collect, paired_seed_diff, seed_stats

COLS = ["std/gauc_click", "std/gauc_lv", "snap/gauc_click", "snap/gauc_lv", "rand/gauc_click", "rand/gauc_lv", "f/std/hr@10", "f/std/ndcg@10", "f/rand/gauc"]
DIFF = ["std/click", "std/lv", "snap/click", "snap/lv", "rand/click", "rand/lv"]
EXTRA = ["std/gauc_like", "std/auc_like", "rand/gauc_like", "std/calib_click", "rand/calib_click", "f/std/recall@50", "f/rand/recall@50",
         "f/pairs_per_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--match", default="")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    runs = collect(RUNS_DIR)
    names = [n for n in runs if n.startswith(a.match) or n == a.base]
    load = lambda n: [dict(np.load(d / f"uauc_{a.split}.npz")) for _, d in sorted(runs[n].items())]  # noqa: E731
    base = load(a.base)
    cols = COLS + (EXTRA if a.extra else [])
    print("| variant | seeds | " + " | ".join(cols) + " | " + " | ".join(f"Δ {k}" for k in DIFF) + " | params | train s | best ep |")
    print("|" + " --- |" * (len(cols) + len(DIFF) + 5))
    for n in sorted(names, key=lambda n: (n != a.base, n)):
        dirs = [d for _, d in sorted(runs[n].items())]
        s = seed_stats(dirs, a.split, cols)
        top = seed_stats(dirs, a.split, ["n_params", "train_seconds", "best_epoch"])
        cells = [f"{s[k][0]:.4f} ± {s[k][1]:.4f}" if k in s else "—" for k in cols]
        diffs = []
        if n != a.base:
            pu = load(n)
            for k in DIFF:
                if k in pu[0] and k in base[0]:
                    d, lo, hi = paired_seed_diff(pu, base, k)
                    diffs.append(f"{'**' if lo > 0 or hi < 0 else ''}{d:+.4f}{'**' if lo > 0 or hi < 0 else ''} [{lo:+.4f}, {hi:+.4f}]")
                else:
                    diffs.append("—")
        else:
            diffs = ["基线"] * len(DIFF)
        print(f"| {n} | {len(dirs)} | " + " | ".join(cells) + " | " + " | ".join(diffs) +
              f" | {top['n_params'][0] / 1e6:.2f}M | {top['train_seconds'][0]:.0f} | {top['best_epoch'][0]:.1f} |")


if __name__ == "__main__":
    main()
