"""Paired GAUC difference. Usage: python scripts/compare_runs.py [--set test_tab1] [--labels is_like,is_follow] <baseline_run> <run> [more runs...]

Runs are directory names under runs/ (or paths); a unique suffix such as `d2_mlp_f1_is_click` also works.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

from kurec.compare import compare_runs
from kurec.config import RUNS_DIR


def resolve(name: str) -> Path:
    if Path(name).is_dir():
        return Path(name)
    hits = sorted(RUNS_DIR.glob(f"*{name}"))
    if len(hits) != 1:
        raise SystemExit(f"{name!r} matches {len(hits)} runs: {[h.name for h in hits]}")
    return hits[0]


if __name__ == "__main__":
    args = sys.argv[1:]
    set_name, labels = "random", ("is_click", "long_view")
    while args[0].startswith("--"):
        if args[0] == "--set":
            set_name = args[1]
        elif args[0] == "--labels":
            labels = tuple(args[1].split(","))
        args = args[2:]
    base = resolve(args[0])
    for other in args[1:]:
        run = resolve(other)
        out = compare_runs(run, base, set_name=set_name, labels=labels)
        cells = "  ".join(f"{lab} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for lab, v in out.items())
        print(f"[{set_name}] {run.name} - {base.name}: {cells}")
