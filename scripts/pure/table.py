"""Summarise Pure runs. Two-tower: one line per run at its best-rand-GAUC epoch and best-std epoch.
CF sweeps: top rows of sweep.jsonl.

    python scripts/pure/table.py tt t1_          # runs named pure_tt_t1_*
    python scripts/pure/table.py cf icf --key std/recall@100 --top 8
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kurec.config import RUNS_DIR


def tt(prefix: str, sort: str):
    rows = []
    for d in sorted(RUNS_DIR.glob(f"*_pure_tt_{prefix}*")):
        f = d / "metrics.json"
        if not f.exists():
            continue
        hist = json.loads(f.read_text())["history"]
        bg = max(hist, key=lambda h: h["rand/gauc"])
        bs = max(hist, key=lambda h: h["std/recall@100"])
        rows.append((d.name.split("_pure_tt_")[1], bg, bs, len(hist)))
    key = (lambda r: -r[1]["rand/gauc"]) if sort == "gauc" else (lambda r: -r[2]["std/recall@100"])
    print(f"{'run':36s} | best rand GAUC: gauc  rR@100 rR@500 sR@100 ep | best std R@100: sR@100 sR@500 gauc   rR@100 cov   ep/n")
    for name, bg, bs, n in sorted(rows, key=key):
        print(f"{name:36s} | {bg['rand/gauc']:.4f} {bg['rand/recall@100']:.4f} {bg['rand/recall@500']:.4f} "
              f"{bg['std/recall@100']:.4f} {bg['epoch']:2d} | {bs['std/recall@100']:.4f} {bs['std/recall@500']:.4f} "
              f"{bs['rand/gauc']:.4f} {bs['rand/recall@100']:.4f} {bs['coverage@100']:.3f} {bs['epoch']:2d}/{n}")


def cf(stage: str, key: str, top: int):
    for d in sorted(RUNS_DIR.glob(f"*_pure_cf_{stage}")):
        f = d / "sweep.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        rows = [r for r in rows if key in r["metrics"]]
        print(f"== {d.name}: {len(rows)} configs, top {top} by {key}")
        for r in sorted(rows, key=lambda r: -r["metrics"][key])[:top]:
            m = r["metrics"]
            g = f"{m['rand/gauc']:.4f}" if "rand/gauc" in m else "  -   "
            print(f"gauc {g} rR@100 {m['rand/recall@100']:.4f} rR@500 {m['rand/recall@500']:.4f} sR@100 {m['std/recall@100']:.4f} "
                  f"sR@500 {m['std/recall@500']:.4f} hr10 {m['std/hr@10']:.4f} cov {m['coverage@100']:.3f} :: {r['config']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["tt", "cf"])
    ap.add_argument("prefix")
    ap.add_argument("--sort", default="gauc")
    ap.add_argument("--key", default="rand/gauc")
    ap.add_argument("--top", type=int, default=6)
    a = ap.parse_args()
    tt(a.prefix, a.sort) if a.kind == "tt" else cf(a.prefix, a.key, a.top)
