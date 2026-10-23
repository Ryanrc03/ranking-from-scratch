"""Compare seed variants against a baseline variant (docs/ROADMAP_1K.zh-CN.md §1.2).

Usage: python scripts/variant_compare.py [--labels is_click,long_view,is_like] <baseline> <variant> [more variants...]
Prints, per variant: seed mean ± std of the main metrics, and paired diffs vs the baseline on the seed-averaged scores
(test tab 1 grouped by user and by request, random grouped by user), plus a draft EXPERIMENT_LOG row.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

from kurec.variants import compare, seed_runs, summary


def fmt(v) -> str:
    return f"{v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]"


if __name__ == "__main__":
    args, labels = sys.argv[1:], ("is_click", "long_view", "is_like")
    if args[0] == "--labels":
        labels, args = tuple(args[1].split(",")), args[2:]
    base = seed_runs(args[0])
    print(f"baseline {args[0]}: {len(base)} seeds")
    for name in [args[0], *args[1:]]:
        runs = seed_runs(name)
        s = summary(runs)
        print(f"\n== {name} ({len(runs)} seeds) " + "  ".join(f"{k}={m:.4f}±{sd:.4f}" for k, (m, sd, _) in s.items()))
        if name == args[0]:
            continue
        tab1 = compare(base, runs, "test_tab1", labels=labels)
        rnd = compare(base, runs, "random", labels=("is_click", "long_view"))
        for lab in labels:
            line = f"  {lab:9s} tab1 user {fmt(tab1[lab]['user'])}  tab1 request {fmt(tab1[lab]['request'])}"
            if lab in rnd:
                line += f"  random {fmt(rnd[lab]['user'])}"
            print(line)
        row = (f"| | {name} | {len(runs)} | {s['click_tab1'][0]:.4f}±{s['click_tab1'][1]:.4f} / {s['click_tab1_req'][0]:.4f} / "
               f"{s['click_random'][0]:.4f} | {s['lv_tab1'][0]:.4f} / {s['lv_random'][0]:.4f} | {s['like_tab1'][0]:.4f} | "
               f"click {tab1['is_click']['user']['diff']:+.4f} [{tab1['is_click']['user']['lo']:+.4f}, {tab1['is_click']['user']['hi']:+.4f}], "
               f"req {tab1['is_click']['request']['diff']:+.4f}, rnd {rnd['is_click']['user']['diff']:+.4f}; "
               f"lv {tab1['long_view']['user']['diff']:+.4f}, rnd {rnd['long_view']['user']['diff']:+.4f}"
               + (f"; like {tab1['is_like']['user']['diff']:+.4f} [{tab1['is_like']['user']['lo']:+.4f}, {tab1['is_like']['user']['hi']:+.4f}]" if "is_like" in tab1 else "")
               + " | |")
        print("  log row: " + row)
