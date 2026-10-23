"""csv -> data/processed/{log,user,video}.parquet. Usage: python scripts/build_data.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import json
import time

from kurec.data import build_all

if __name__ == "__main__":
    t0 = time.time()
    print(json.dumps(build_all(), indent=1))
    print(f"done in {time.time() - t0:.0f}s")
