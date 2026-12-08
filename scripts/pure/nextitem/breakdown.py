"""Where the test gains of the next-item benchmark come from: hr@10 / ndcg@10 of each variant (mean over its seeds)
by the gap between the last history row and the test target, by the target's day, by history length and by the tab
of the request.

    python scripts/pure/nextitem/breakdown.py --variants a0_sasrec_recipe,f1_rope,f1_time [--json out.json]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.config import RUNS_DIR
from kurec.metrics import rank_metrics
from kurec.pure.nextitem.data import NEXT_DIR
from kurec.pure.nextitem.evaluate import KS, RANK_CAP
from kurec.pure.rank.analysis import collect

GAP_EDGES = [0.5, 60, 600, 3600, 6 * 3600, 24 * 3600, 3 * 24 * 3600]
GAP_NAMES = ["0 s", "<1 min", "1-10 min", "10-60 min", "1-6 h", "6-24 h", "1-3 d", ">3 d"]
DAY_EDGES = [14, 21, 26, 28, 29]  # days since 2022-04-09 (Beijing)
DAY_NAMES = ["4/09-4/22", "4/23-4/29", "4/30-5/04", "5/05-5/06", "5/07", "5/08"]
LEN_EDGES = [10, 20, 50, 100, 200]
LEN_NAMES = ["4-9", "10-19", "20-49", "50-99", "100-199", "200+"]
TABS = [1, 0, 4, 2, 6]  # the request tabs with enough test users; the rest go to "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True)
    ap.add_argument("--json")
    args = ap.parse_args()
    z = np.load(NEXT_DIR / "seq.npz")
    off, time, item = z["offset"], z["time"], z["item"]
    last = off[1:] - 1
    gap = (time[last] - time[last - 1]) / 1000.0
    day = (time[last] + 8 * 3600_000) // 86_400_000 - (time.min() + 8 * 3600_000) // 86_400_000
    hist = off[1:] - off[:-1] - 1
    tab = z["tab"][last]
    tab_idx = np.full(tab.shape, len(TABS))
    for k, v in enumerate(TABS):
        tab_idx[tab == v] = k
    groups = {"gap": (np.digitize(gap, GAP_EDGES), GAP_NAMES), "day": (np.digitize(day, DAY_EDGES), DAY_NAMES),
              "history": (np.digitize(hist, LEN_EDGES), LEN_NAMES), "tab": (tab_idx, [f"tab {v}" for v in TABS] + ["other"])}
    runs = collect(RUNS_DIR, "pure_next_")
    out = {}
    per = {}
    for name in args.variants.split(","):
        ms = [rank_metrics(np.load(d / "ranks_test.npy"), KS, RANK_CAP) for d in runs[name].values() if (d / "ranks_test.npy").exists()]
        per[name] = {k: np.mean([m[k] for m in ms], axis=0) for k in ("hr@10", "ndcg@10")}
    for g, (idx, names) in groups.items():
        print(f"== by {g}: users | " + " | ".join(f"{n} hr@10 ndcg@10" for n in per))
        out[g] = []
        for b, label in enumerate(names):
            m = idx == b
            row = {"bucket": label, "users": int(m.sum()), **{n: {k: float(v[m].mean()) for k, v in p.items()} for n, p in per.items()}}
            out[g].append(row)
            print(f"{label:10s} {row['users']:6d} | " + " | ".join(f"{row[n]['hr@10']:.4f} {row[n]['ndcg@10']:.4f}" for n in per))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
