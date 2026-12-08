"""Tables of the generative runs on the next-item benchmark.

    python scripts/pure/genrec/table.py [--prefix a0_] [--test]          # one line per variant, mean (std) over seeds
    python scripts/pure/genrec/table.py --buckets a0_cf,a0_text64 --base pure_next_f1_a [--part test_noretrain]
    python scripts/pure/genrec/table.py --part test --pair f3_a_id,f4_a_gen_shared_nocond             # paired bootstrap
    python scripts/pure/genrec/table.py --part test --pair f3_a_id,f4_a_gen_shared_nocond --by touched [--sid cfbp_2x256]
    python scripts/pure/genrec/table.py --part test --pair f3_a_id,f4_a_gen_shared_nocond --by freq

Families: pure_gen (scripts/pure/genrec/run.py), pure_genlm (lm_run.py) and pure_next (the ID models of
scripts/pure/nextitem/run.py). Without --test only validation numbers are shown; --test adds the test target scored
by the validation-phase model ("noretrain") and, where a run has it, the retrained test of the benchmark protocol.
--buckets splits hr@10 / ndcg@10 by how often the target item occurs in the training rows, from the saved ranks.
--pair with --by: the paired bootstrap inside buckets of users. touched: by how many distinct history items sit in the
cluster of the target (tree --sid; 0 / 1 / 2-4 / 5+). freq: by the training frequency of the target (1-19 / 20-99 /
100-499 / 500+).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.config import RUNS_DIR
from kurec.metrics import rank_metrics
from kurec.pure.nextitem.data import NEXT_DIR

FAMILIES = ("pure_genlm", "pure_gen", "pure_next")
EDGES = [1, 5, 20, 100, 500, 10 ** 9]
NAMES = ["1-4", "5-19", "20-99", "100-499", "500+"]


def collect(prefix=""):
    """{(family, variant): {seed: (metrics, run dir)}}, the latest finished run of a (variant, seed) winning."""
    out = defaultdict(dict)
    for d in sorted(RUNS_DIR.glob("*_pure_*")):
        if not (d / "metrics.json").exists():
            continue
        for fam in FAMILIES:
            if f"_{fam}_" in d.name:
                name, seed = d.name.split(f"_{fam}_")[1].rsplit("_s", 1)
                if name.startswith(prefix):
                    out[(fam, name)][int(seed)] = (json.loads((d / "metrics.json").read_text()), d)
                break
    return out


def pick(m, part):
    """hr / ndcg dict of one run for a part: valid, test_noretrain or test."""
    if part == "valid":
        v = m.get("valid", {})
        return v.get("best") or v.get("final")
    return m.get(part, {}).get("final")


def cell(vals):
    return f"{np.mean(vals):.4f}" + (f"+-{np.std(vals):.4f}" if len(vals) > 1 else "")


def main_table(args):
    parts = ["valid"] + (["test_noretrain", "test"] if args.test else [])
    print(f"{'variant':34s} n | " + " | ".join(f"{p}: hr@10 ndcg@10" for p in parts) + " | epoch | params | beam (valid): hr@10 ndcg@10 kept")
    for (fam, name), seeds in collect(args.prefix).items():
        ms = [m for m, _ in seeds.values()]
        cols = []
        for p in parts:
            got = [pick(m, p) for m in ms if pick(m, p)]
            cols.append(f"{cell([g['hr@10'] for g in got])} {cell([g['ndcg@10'] for g in got])}" if got else "-")
        m0 = ms[0]
        ep = m0.get("best_epoch") or (m0.get("valid", {}).get("best", {}) or {}).get("epoch") or m0.get("test", {}).get("epochs", 0)
        beam = m0.get("valid", {}).get("beam", {})
        bs = "  ".join(f"{w}: {b['hr@10']:.4f} {b['ndcg@10']:.4f} {b['kept_top10']:.3f}" for w, b in beam.items())
        print(f"{fam[5:] + ':' + name:34s} {len(ms)} | " + " | ".join(cols) + f" | {ep:3d} | {m0.get('n_params', 0) / 1e6:6.2f}M | {bs}")


def frequency(drop=2):
    with np.load(NEXT_DIR / "seq.npz") as z:
        off, item = z["offset"], z["item"]
    keep = np.ones(len(item), bool)
    for d in range(1, drop + 1):
        keep[off[1:] - d] = False
    return np.bincount(item[keep], minlength=int(item.max()) + 1), item[off[1:] - 1], item[off[1:] - 2]


def bucket_table(args):
    count, test_target, valid_target = frequency()
    target = valid_target if args.part == "valid" else test_target
    runs = collect()
    names = [n for n in ([args.base] if args.base else []) + args.buckets.split(",")]
    rows = {}
    for full in names:
        fam = next((f for f in FAMILIES if full.startswith(f + "_")), None)
        key = (fam, full[len(fam) + 1:]) if fam else next((k for k in runs if k[1] == full), None)
        if key not in runs:
            print("no run:", full)
            continue
        per = []
        for m, d in runs[key].values():
            f = d / f"ranks_{args.part}.npy"
            if f.exists():
                per.append(np.load(f))
        if per:
            rows[full] = per
    b = np.digitize(count[target], EDGES) - 1  # 0 = 1-4 training rows, ..., 4 = 500+ (no target has 0)
    print(f"part {args.part}; hr@10 / ndcg@10 by the training frequency of the target item (mean over seeds)")
    print(f"{'variant':30s} | " + " | ".join(f"{n:>13s}" for n in ["all"] + NAMES))
    print(f"{'users':30s} | " + " | ".join(f"{v:13d}" for v in [len(target)] + [int((b == i).sum()) for i in range(len(NAMES))]))
    for name, per in rows.items():
        ms = [rank_metrics(r, (10,), 2500) for r in per]
        hr, nd = np.mean([m["hr@10"] for m in ms], 0), np.mean([m["ndcg@10"] for m in ms], 0)
        cells = [f"{hr.mean():.4f}/{nd.mean():.4f}"] + [f"{hr[b == i].mean():.4f}/{nd[b == i].mean():.4f}" for i in range(len(NAMES))]
        print(f"{name:30s} | " + " | ".join(f"{c:>13s}" for c in cells))


def ranks_of(runs, full, part):
    fam = next((f for f in FAMILIES if full.startswith(f + "_")), None)
    key = (fam, full[len(fam) + 1:]) if fam else next((k for k in runs if k[1] == full), None)
    per = [np.load(d / f"ranks_{part}.npy") for _, d in runs.get(key, {}).values() if (d / f"ranks_{part}.npy").exists()]
    if not per:
        raise SystemExit(f"no ranks_{part}.npy for {full}")
    return per


def pair_table(args):
    """Paired user bootstrap of variant - base on hr@10 / ndcg@10 (per-user metrics averaged over each side's seeds)."""
    runs = collect()
    base, *others = args.pair.split(",")
    per_user = lambda per: {k: np.mean([rank_metrics(r, (10,), 2500)[k] for r in per], 0) for k in ("hr@10", "ndcg@10")}  # noqa: E731
    b = per_user(ranks_of(runs, base, args.part))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(b["hr@10"]), (2000, len(b["hr@10"])))
    print(f"part {args.part}; base {base}: hr@10 {b['hr@10'].mean():.4f} ndcg@10 {b['ndcg@10'].mean():.4f}")
    for name in others:
        v = per_user(ranks_of(runs, name, args.part))
        cells = []
        for k in ("hr@10", "ndcg@10"):
            d = v[k] - b[k]
            lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
            cells.append(f"{k} {v[k].mean():.4f} ({d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}])")
        print(f"  {name:32s} " + " | ".join(cells))


def pair_buckets(args):
    """--pair with --by: variant - base on ndcg@10 inside each bucket of users (per-user metrics averaged over seeds)."""
    import torch

    from kurec.pure.data import PURE_DIR
    from kurec.pure.genrec.evaluate import touched_counts
    from kurec.pure.nextitem.data import SeqData

    drop = 1 if args.part == "valid" else 0
    if args.by == "touched":
        codes = torch.as_tensor(np.load(PURE_DIR / "genrec" / "sid" / f"{args.sid}.npy").astype(np.int64))
        key = touched_counts(SeqData.load(device="cpu"), codes, drop, args.max_len)
        cuts, what = [(0, 0, "0"), (1, 1, "1"), (2, 4, "2-4"), (5, 10 ** 9, "5+")], f"distinct history items in the target's cluster ({args.sid})"
    else:
        count, test_target, valid_target = frequency()
        key = count[valid_target if args.part == "valid" else test_target]
        cuts, what = [(1, 19, "1-19"), (20, 99, "20-99"), (100, 499, "100-499"), (500, 10 ** 9, "500+")], "training rows of the target item"
    runs = collect()
    base, *others = args.pair.split(",")
    per_user = lambda name: np.mean([rank_metrics(r, (10,), 2500)["ndcg@10"] for r in ranks_of(runs, name, args.part)], 0)  # noqa: E731
    b = per_user(base)
    rng = np.random.default_rng(0)
    print(f"part {args.part}; ndcg@10 of each variant minus {base}, paired user bootstrap inside buckets of: {what}")
    print(f"{'bucket':8s} {'users':>14s} {'base':>7s} | " + " | ".join(f"{n:>26s}" for n in others))
    diffs = [per_user(n) - b for n in others]
    for lo, hi, label in cuts:
        m = (key >= lo) & (key <= hi)
        n = int(m.sum())
        idx = rng.integers(0, n, (2000, n))
        cells = []
        for d in diffs:
            q = np.quantile(d[m][idx].mean(1), [0.025, 0.975])
            cells.append(f"{d[m].mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}]" + ("*" if q[0] > 0 or q[1] < 0 else " "))
        print(f"{label:8s} {n:6d} ({n / key.size:5.1%}) {b[m].mean():7.4f} | " + " | ".join(f"{c:>26s}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--buckets", default=None, help="comma-separated variants (optionally with their family prefix)")
    ap.add_argument("--base", default=None)
    ap.add_argument("--part", default="valid", choices=["valid", "test_noretrain", "test"])
    ap.add_argument("--pair", default=None, help="base,variant[,variant...]: paired user bootstrap on the saved ranks of --part")
    ap.add_argument("--by", default=None, choices=["touched", "freq"], help="with --pair: the paired bootstrap inside buckets of users")
    ap.add_argument("--sid", default="cfbp_2x256", help="with --by touched: the tree whose clusters are counted")
    ap.add_argument("--max-len", type=int, default=200, help="with --by touched: the window of history rows the models read")
    args = ap.parse_args()
    if args.pair:
        return pair_buckets(args) if args.by else pair_table(args)
    bucket_table(args) if args.buckets else main_table(args)


if __name__ == "__main__":
    main()
