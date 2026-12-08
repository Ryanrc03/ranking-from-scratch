"""Table of the next-item benchmark runs: one line per variant, mean (std) over its seeds.

    python scripts/pure/nextitem/table.py [--prefix b0_] [--test] [--family ml1m_file]

--family picks the runs of another data file (the --prefix of run.py; default: the KuaiRand-Pure benchmark).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.config import RUNS_DIR

SHOW = ["hr@10", "ndcg@10", "hr@50", "ndcg@50", "mrr"]


def collect(prefix: str = "", family: str = "pure_next"):
    """{variant: {seed: metrics.json}} of the finished runs, the latest run of a (variant, seed) winning."""
    out = defaultdict(dict)
    for d in sorted(RUNS_DIR.glob(f"*_{family}_{prefix}*")):
        if (d / "metrics.json").exists():
            name, seed = d.name.split(f"_{family}_")[1].rsplit("_s", 1)
            out[name][int(seed)] = json.loads((d / "metrics.json").read_text())
    return out


def cell(vals):
    return f"{np.mean(vals):.4f}" + (f" ({np.std(vals):.4f})" if len(vals) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--family", default="pure_next")
    args = ap.parse_args()
    runs = collect(args.prefix, args.family)
    print(f"{'variant':30s} n  | " + " | ".join(SHOW) + " | epoch | params | s/epoch")
    for name, seeds in runs.items():
        for part, pick in (("valid", "best"), ("test", "final")):
            ms = [m for m in seeds.values() if part in m]
            if not ms or (part == "test") != args.test:
                continue
            ep = [m[part]["epochs"] if part == "test" else m[part]["best"]["epoch"] for m in ms]
            sec = [m[part]["history"][-1]["seconds"] / m[part]["history"][-1]["epoch"] for m in ms]
            line = " | ".join(cell([m[part][pick][k] for m in ms]) for k in SHOW)
            extra = ""
            if part == "test":
                extra = " | peek " + " ".join(f"{np.mean([m['test']['peek'][k] for m in ms]):.4f}" for k in ("hr@10", "ndcg@10"))
            print(f"{name:30s} {len(ms)}  | {line} | {np.mean(ep):5.1f} | {ms[0]['n_params'] / 1e6:.2f}M | {np.mean(sec):.1f}{extra}")


if __name__ == "__main__":
    main()
