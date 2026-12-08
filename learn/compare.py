"""Paired GAUC difference between runs, learning runs and earlier kurec runs alike. From the project root:

    D:/code/miniconda3/envs/rec/python.exe -m learn.compare [--set test_tab1] [--labels is_click,long_view] <baseline> <run> [more runs...]

A name is a directory path or a run-name suffix, looked up in learn/runs/ first (several matches: the latest run),
then in runs/ (must be unique there).
"""
import sys
from pathlib import Path

from kurec.compare import compare_runs
from kurec.config import RUNS_DIR as KUREC_RUNS
from learn.train import RUNS_DIR


def resolve(name: str) -> Path:
    if Path(name).is_dir():
        return Path(name)
    hits = sorted(RUNS_DIR.glob(f"*_{name}"))  # a re-run of a learning run supersedes it: the latest timestamp wins
    if len(hits) > 1:
        print(f"{name}: {len(hits)} runs, using the latest {hits[-1].name}", file=sys.stderr)
    if hits:
        return hits[-1]
    hits = sorted(KUREC_RUNS.glob(f"*{name}"))
    if len(hits) > 1:
        raise SystemExit(f"{name!r} matches {len(hits)} runs in {KUREC_RUNS}: {[h.name for h in hits]}")
    if hits:
        return hits[0]
    raise SystemExit(f"{name!r} matches no run in {RUNS_DIR} or {KUREC_RUNS}")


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
