"""Paired GAUC difference between two ranker variants per bucket of the user's click-history length at the snapshot.

    python scripts/pure/rank/segment.py --a fin4_e_din --b fin4_e_cf_tt --split test --key rand/click

Per-user AUCs come from each run's uauc_<split>.npz (users in sorted order of the row set).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import polars as pl

from kurec.config import RUNS_DIR
from kurec.pure.data import SNAPSHOT
from kurec.pure.evaluate import PureData
from kurec.pure.rank.analysis import collect, paired_seed_diff

BUCKETS = [(0, 5), (6, 20), (21, 50), (51, 10 ** 9)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--key", default="rand/click", help="comma list of <ruler>/<task>, ruler in std, snap, rand")
    a = ap.parse_args()
    ev = PureData().ev
    runs = collect(RUNS_DIR)
    load = lambda n: [dict(np.load(d / f"uauc_{a.split}.npz")) for _, d in sorted(runs[n].items())]  # noqa: E731
    pa, pb = load(a.a), load(a.b)
    clicks = ev.filter((pl.col("is_rand") == 0) & (pl.col("is_click") == 1) & (pl.col("time_ms") < SNAPSHOT[a.split]))
    n_click = np.bincount(clicks["u"].to_numpy(), minlength=int(ev["u"].max()) + 1)
    print(f"{a.a} - {a.b}, {a.split}; buckets = std clicks before the {a.split} snapshot\n")
    print("| key | " + " | ".join(f"{lo}–{hi}" if hi < 10 ** 9 else f"> {lo - 1}" for lo, hi in BUCKETS) + " | all |")
    print("|" + " --- |" * (len(BUCKETS) + 2))
    for key in a.key.split(","):
        ruler = key.split("/")[0]
        rows = ev.filter((pl.col("split") == {"valid": 1, "test": 2}[a.split]) & (pl.col("tab") == 1)
                         & (pl.col("is_rand") == (1 if ruler == "rand" else 0)))
        users = np.unique(rows["u"].to_numpy())
        assert users.size == pa[0][key].size, (users.size, pa[0][key].size)
        cells = []
        for lo, hi in BUCKETS + [(0, 10 ** 9)]:
            m = (n_click[users] >= lo) & (n_click[users] <= hi)
            sub = lambda ps: [{k: v[m] for k, v in p.items() if k in (key, f"{key}_n")} for p in ps]  # noqa: E731
            d, l, h = paired_seed_diff(sub(pa), sub(pb), key)
            star = "**" if l > 0 or h < 0 else ""
            cells.append(f"{star}{d:+.4f}{star} [{l:+.4f}, {h:+.4f}] (n={int(m.sum())})")
        print(f"| {key} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
