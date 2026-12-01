"""Build the sequences of the public next-item benchmark from the raw KuaiRand-Pure standard logs.

    python scripts/pure/nextitem/build.py
    python scripts/pure/nextitem/build.py --order date hourmin --shuffle 0 --out seq_hour_shuffled.npz

Writes data/processed/pure/nextitem/seq.npz and checks the counts against the published table (FuXi-gamma, Table 1).
--order / --shuffle build what-if variants of the row order (the published preprocessing is not public): sort a user's
rows by other log columns instead of time_ms, and break ties at random instead of in file order.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.pure.nextitem.data import NEXT_DIR, build_sequences, read_standard, stats
from kurec.pure.nextitem.ml1m import tie_order

PUBLISHED = {"users": 25634, "items": 7550, "rows": 1432897, "avg_len": 55.9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", nargs="+", default=["time_ms"], help="sort key within a user")
    ap.add_argument("--shuffle", type=int, default=None, help="seed: break ties at random instead of in file order")
    ap.add_argument("--out", default="seq.npz")
    args = ap.parse_args()
    df = read_standard()
    if args.shuffle is not None:
        df = tie_order(df, "random", args.shuffle)
    arrays = build_sequences(df, order=args.order)
    s = stats(arrays)
    print("built    ", s)
    print("published", PUBLISHED, "-> match" if s == PUBLISHED else "-> MISMATCH")
    NEXT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(NEXT_DIR / args.out, **arrays)
    print("saved", NEXT_DIR / args.out)


if __name__ == "__main__":
    main()
