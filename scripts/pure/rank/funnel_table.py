"""Snapshot-funnel summary of the final ranker runs (seed means read from metrics.json): ranker order at each width,
fusion with the retrieval order, and the exponent on p(exposed).

    python scripts/pure/rank/funnel_table.py --match fin_ --split test
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.config import RUNS_DIR
from kurec.pure.rank.analysis import collect

KEYS = ["std/hr@10", "std/ndcg@10", "std/recall@50", "std_lv/hr@10", "rand/hr@10", "rand/recall@50", "rand/gauc"]


def table(title, head, rows):
    print(f"\n{title}\n\n| " + " | ".join(head) + " |\n|" + " --- |" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")


def cell(ms, key):
    v = [m[key] for m in ms if key in m]
    return f"{np.mean(v):.4f} ± {np.std(v):.4f}" if v else "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="fin_")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    runs = {n: [json.loads((d / "metrics.json").read_text())[a.split] for _, d in sorted(s.items())]
            for n, s in sorted(collect(RUNS_DIR).items()) if n.startswith(a.match)}
    prefixes = sorted({k.split("/")[0] for ms in runs.values() for k in ms[0] if k.startswith("f") and k.endswith("/width")})
    for p in prefixes:
        rows = []
        for n, ms in runs.items():
            fuses = sorted({k.split("/")[1] for k in ms[0] if k.startswith(f"{p}/fuse")}, key=lambda s: float(s[4:]))
            rows.append([n, str(len(ms)), "ranker"] + [cell(ms, f"{p}/{k}") for k in KEYS] + [cell(ms, f"{p}/pairs_per_s")])
            rows += [[n, str(len(ms)), f] + [cell(ms, f"{p}/{f}/{k}") for k in KEYS] + ["—"] for f in fuses]
        table(f"{a.split}, {p}: width {int(next(iter(runs.values()))[0][p + '/width'])}",
              ["variant", "seeds", "order"] + KEYS + ["pairs/s"], rows)
    rows = []
    for n, ms in runs.items():
        for al in ms[0].get("alpha", {}):
            sub = [m["alpha"][al] for m in ms]
            rows.append([n, al] + [cell(sub, k) for k in ["rand/gauc_click", "rand/gauc_lv", "f/std/hr@10", "f/std/ndcg@10", "f/rand/gauc"]])
    table(f"{a.split}: exponent on p(exposed)", ["variant", "alpha", "rand/gauc_click", "rand/gauc_lv", "f/std/hr@10", "f/std/ndcg@10", "f/rand/gauc"], rows)


if __name__ == "__main__":
    main()
