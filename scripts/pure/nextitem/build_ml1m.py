"""Build MovieLens-1M sequences in the layout of the next-item benchmark (calibration of the implementation).

    python scripts/pure/nextitem/build_ml1m.py                 # ties in file order -> data/processed/ml1m/seq_file.npz
    python scripts/pure/nextitem/build_ml1m.py --ties reverse  # or quicksort (what the public preprocessing computes)
    python scripts/pure/nextitem/build_ml1m.py --ties random --seed 1

Needs ratings.dat and movies.dat of ml-1m.zip (files.grouplens.org) in data/raw/ml-1m/extracted/.
Checks the counts against the published table (FuXi-gamma, Table 1; the public code expects 3,706 rated movies).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.pure.nextitem.data import build_sequences, stats
from kurec.pure.nextitem.ml1m import ML1M_DIR, read_movie_ids, read_ratings, tie_order

PUBLISHED = {"users": 6040, "rated": 3706, "rows": 1000209, "avg_len": 165.6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ties", default="file", choices=["file", "reverse", "random", "quicksort"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    arrays = build_sequences(tie_order(read_ratings(), args.ties, args.seed), min_len=1, events=["rating"],
                             videos=read_movie_ids())
    s = stats(arrays)
    s = {"users": s["users"], "rated": len(np.unique(arrays["item"])), "rows": s["rows"], "avg_len": s["avg_len"]}
    print("built    ", s, "| candidates", len(arrays["video"]))
    print("published", PUBLISHED, "-> match" if s == PUBLISHED else "-> MISMATCH")
    t, o = arrays["time"], arrays["offset"]
    same = t[1:] == t[:-1]
    same[o[1:-1] - 1] = False  # pairs that straddle two users
    last = o[1:] - 1
    print(f"rows sharing a second with the previous row: {same.mean():.1%}; "
          f"users whose last two rows share a second: {(t[last] == t[last - 1]).mean():.1%}")
    ML1M_DIR.mkdir(parents=True, exist_ok=True)
    out = ML1M_DIR / (f"seq_{args.ties}.npz" if args.ties != "random" else f"seq_random{args.seed}.npz")
    np.savez(out, **arrays)
    print("saved", out)


if __name__ == "__main__":
    main()
