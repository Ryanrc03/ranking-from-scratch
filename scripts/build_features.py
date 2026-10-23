"""Rolling point-in-time features -> data/processed/feat_*.parquet. Usage: python scripts/build_features.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import json
import time

from kurec.features import build_rolling_features

if __name__ == "__main__":
    t0 = time.time()
    print(json.dumps(build_rolling_features(), indent=1))
    print(f"done in {time.time() - t0:.0f}s")
