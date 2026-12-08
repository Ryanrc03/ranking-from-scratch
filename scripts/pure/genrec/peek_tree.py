"""The videos inside a cluster of a two-level tree: number in the cluster, rows in the training data, category, caption.

    python scripts/pure/genrec/peek_tree.py --tree cfbp_2x256 --clusters 0,100 [--top 5]

Reads data/processed/pure/genrec/sid/<tree>.npy (row j: the codes of item j + 1) and genrec/item_text.parquet (same
order). The rows are counted as build_tree.py counts them: every sequence without its last two rows.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import polars as pl

from kurec.pure.data import PURE_DIR
from kurec.pure.genrec.sid import rows_per_item
from kurec.pure.nextitem.data import NEXT_DIR

GEN_DIR = PURE_DIR / "genrec"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default="cfbp_2x256")
    ap.add_argument("--clusters", default="0,100")
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    codes = np.load(GEN_DIR / "sid" / f"{args.tree}.npy")
    text = pl.read_parquet(GEN_DIR / "item_text.parquet")
    with np.load(NEXT_DIR / "seq.npz") as z:
        count = rows_per_item(z["offset"], z["item"], len(z["video"]), drop=2)
    for c in (int(x) for x in args.clusters.split(",")):
        rows = np.flatnonzero(codes[:, 0] == c)
        rows = rows[np.argsort(codes[rows, 1])]
        print(f"{args.tree} cluster {c}: {len(rows)} videos, {int(count[rows].sum())} training rows")
        for r in rows[:args.top].tolist():
            caption = (text["caption"][r] or "").replace("\n", " ")[:30]
            print(f"  #{int(codes[r, 1]):2d}  rows {int(count[r]):5d}  {text['cat1'][r]}/{text['cat2'][r]}  {caption}")


if __name__ == "__main__":
    main()
