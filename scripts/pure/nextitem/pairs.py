"""Final (test) numbers of the next-item benchmark with seed spread, and paired user bootstraps against a base variant.

    python scripts/pure/nextitem/pairs.py --base f0_recipe --vs f0_full,f0_time [--json out.json] [--family ml1m_file]

Per-user metrics come from ranks_test.npy of every seed (mean over seeds), users resampled 2000 times. "ci" is the
95% user-bootstrap interval of the variant's own mean (to set against a published constant).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.config import RUNS_DIR
from kurec.metrics import rank_metrics
from kurec.pure.nextitem.evaluate import KS, RANK_CAP
from kurec.pure.rank.analysis import collect
from kurec.pure.recall.analysis import paired_bootstrap

KEYS = ["hr@10", "ndcg@10", "hr@50", "ndcg@50", "mrr"]


def per_user(dirs):
    """{metric: per-user value averaged over seeds}, {metric: per-seed means}."""
    ms = [rank_metrics(np.load(d / "ranks_test.npy"), KS, RANK_CAP) for d in dirs]
    return {k: np.mean([m[k] for m in ms], axis=0) for k in KEYS}, {k: [float(m[k].mean()) for m in ms] for k in KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--vs", required=True)
    ap.add_argument("--json")
    ap.add_argument("--family", default="pure_next", help="run-name prefix given to run.py")
    args = ap.parse_args()
    runs = {k: v for k, v in collect(RUNS_DIR, f"{args.family}_").items()}
    names = [args.base] + args.vs.split(",")
    out = {}
    base_u = None
    print(f"{'variant':26s} seeds | " + " | ".join(f"{k:19s}" for k in KEYS))
    for name in names:
        dirs = [d for _, d in sorted(runs[name].items()) if (d / "ranks_test.npy").exists()]
        u, seeds = per_user(dirs)
        row = {"seeds": len(dirs), "mean": {k: float(np.mean(seeds[k])) for k in KEYS}, "std": {k: float(np.std(seeds[k])) for k in KEYS},
               "min": {k: float(np.min(seeds[k])) for k in KEYS},
               "epochs": [json.loads((d / "metrics.json").read_text())["test"]["epochs"] for d in dirs]}
        print(f"{name:26s} {len(dirs)}     | " + " | ".join(f"{row['mean'][k]:.4f} ±{row['std'][k]:.4f}".ljust(19) for k in KEYS))
        row["ci"] = {k: paired_bootstrap(u[k], np.zeros_like(u[k]), n_boot=2000)[1:] for k in KEYS}
        print(f"{'  95% interval':26s}       | " + " | ".join(f"[{row['ci'][k][0]:.4f}, {row['ci'][k][1]:.4f}]".ljust(19) for k in KEYS))
        if base_u is None:
            base_u = u
        else:
            row["diff"] = {k: paired_bootstrap(u[k], base_u[k], n_boot=2000) for k in KEYS}
            print(f"{'  vs ' + args.base:26s}       | " + " | ".join(f"{row['diff'][k][0]:+.4f}".ljust(19) for k in KEYS))
            print(f"{'':26s}       | " + " | ".join(f"[{row['diff'][k][1]:+.4f}, {row['diff'][k][2]:+.4f}]".ljust(19) for k in KEYS))
        out[name] = row
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
