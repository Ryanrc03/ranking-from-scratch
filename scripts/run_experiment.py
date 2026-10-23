"""Usage: python scripts/run_experiment.py [--seeds 0,1,2] configs/<name>.json [more configs...]

--seeds runs every config once per seed as <name>_s<k> (a seed variant, kurec/variants.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import json

from kurec.train import run_experiment
from kurec.variants import seeded

if __name__ == "__main__":
    args, seeds = sys.argv[1:], None
    if args[0] == "--seeds":
        seeds, args = [int(s) for s in args[1].split(",")], args[2:]
    for cfg_path in args:
        config = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        for c in ([config] if seeds is None else [seeded(config, s) for s in seeds]):
            run_dir = run_experiment(c)
            print((run_dir / "log_row.md").read_text(encoding="utf-8"))
