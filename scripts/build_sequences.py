"""Usage: python scripts/build_sequences.py [feature_set=F1]  -> data/processed/tensors/<feature_set>/{seq_events.npz,<split>_seq.npy}

Needs the tensors of the same feature set (scripts/build_tensors.py): items are encoded with its vocabulary.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import json

from kurec.config import PROCESSED_DIR
from kurec.seq import build_sequences

if __name__ == "__main__":
    print(json.dumps(build_sequences(PROCESSED_DIR, sys.argv[1] if len(sys.argv) > 1 else "F1"), indent=1))
