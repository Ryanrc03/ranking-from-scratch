"""Usage: python scripts/run_experiment.py configs/<name>.json [more configs...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import json

from kurec.train import run_experiment

if __name__ == "__main__":
    for cfg_path in sys.argv[1:]:
        run_dir = run_experiment(json.loads(Path(cfg_path).read_text()))
        print((run_dir / "log_row.md").read_text())
