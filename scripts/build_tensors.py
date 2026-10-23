"""Usage: python scripts/build_tensors.py [feature_set=F1]  -> data/processed/tensors/<feature_set>/"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import json

from kurec.config import PROCESSED_DIR
from kurec.tensors import build_tensors

if __name__ == "__main__":
    out = build_tensors(PROCESSED_DIR, sys.argv[1] if len(sys.argv) > 1 else "F1")
    enc = out["encoder"]
    print(json.dumps({"splits": out["splits"], "fields": dict(zip(enc["cat_fields"], enc["cardinalities"])), "dense": len(enc["dense"]),
                      "nan_cols": enc["nan_cols"]}, indent=1))
