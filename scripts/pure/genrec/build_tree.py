"""Two-level trees for the item-leaf generative model: a clustering of the benchmark items (level 1) with the items
numbered inside their cluster (level 2, the leaf: it names an item and has no meaning of its own).

    python scripts/pure/genrec/build_tree.py --kind wkm --k 256       # k-means weighted by how often an item is shown
    python scripts/pure/genrec/build_tree.py --kind anchor --k 256    # the k most shown items each seed a cluster
    python scripts/pure/genrec/build_tree.py --kind km --k 256        # plain k-means (no balance)
    python scripts/pure/genrec/build_tree.py --kind from --from-sid cfb_2x256 --name cfbp_2x256   # clusters of a code file
    python scripts/pure/genrec/build_tree.py --kind random --k 256 --name rand_2x256   # equal-sized random clusters (control)

Inside a cluster the items are numbered by count, most shown first (what "protos_tie" reads as the first items).

The item vectors are those of build_sid.py (--source cf / text). The weights are the item counts in the training rows of
the validation phase (every sequence without its last two rows), to the power --power.
Writes data/processed/pure/genrec/sid/<name>.npy and its statistics into sid/stats.json; <name> is
<source><kind letter>_2x<k> unless --name is given (cfw_2x256, cfa_2x256, cfk_2x256).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from kurec.pure.data import PURE_DIR
from kurec.pure.genrec.sid import anchor_assign, cluster_codes, kmeans, prepare, rows_per_item, sid_stats
from kurec.pure.nextitem.data import NEXT_DIR

GEN_DIR = PURE_DIR / "genrec"
SID_DIR = GEN_DIR / "sid"
LETTER = {"wkm": "w", "anchor": "a", "km": "k", "from": "p", "random": "r"}


def train_counts() -> np.ndarray:
    """Rows per item (items 1..N) once the last two rows of every user are removed."""
    with np.load(NEXT_DIR / "seq.npz") as z:
        return rows_per_item(z["offset"], z["item"], len(z["video"]), drop=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=list(LETTER))
    ap.add_argument("--source", default="cf", choices=["cf", "text"])
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--cap", type=int, default=256, help="most items a cluster may hold (the width of the leaf level)")
    ap.add_argument("--power", type=float, default=1.0, help="weight = count ** power")
    ap.add_argument("--pca", type=int, default=64, help="principal axes kept of the text vectors")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--from-sid", default=None, help="--kind from: the code file whose first level gives the clusters")
    args = ap.parse_args()
    name = args.name or f"{args.source}{LETTER[args.kind]}_2x{args.k}"
    x = prepare(torch.as_tensor(np.load(GEN_DIR / f"emb_{args.source}.npy")), args.pca if args.source == "text" else 0)
    count = train_counts()
    weight = torch.as_tensor(count, dtype=torch.float32).clamp(min=1.0) ** args.power
    if args.kind == "from":  # the clusters of an existing code file, renumbered inside by count
        assign = torch.as_tensor(np.load(SID_DIR / f"{args.from_sid}.npy").astype(np.int64))[:, 0]
    elif args.kind == "random":  # a control: clusters of equal size that mean nothing
        assign = torch.randperm(len(count), generator=torch.Generator().manual_seed(args.seed)) % args.k
    elif args.kind == "anchor":
        assign = anchor_assign(x, weight, args.k, args.cap)
    else:
        _, assign = kmeans(x, args.k, seed=args.seed, weight=weight if args.kind == "wkm" else None, cap=args.cap)
    codes = cluster_codes(assign, max(args.k, args.cap), order=-torch.as_tensor(count, dtype=torch.float32))  # most shown first
    c1 = codes[:, 0].numpy()
    hot = count >= 500
    size, nhot = np.bincount(c1, minlength=args.k), np.bincount(c1, weights=hot, minlength=args.k)
    mass = np.bincount(c1, weights=count, minlength=args.k)
    top = np.zeros(args.k)
    np.maximum.at(top, c1, count)
    row = count / count.sum()
    pm = mass[mass > 0] / mass.sum()
    stats = {"source": args.source, "kind": args.kind, "levels": 2, "k": args.k, "cap": args.cap, "power": args.power, "seed": args.seed,
             **sid_stats(codes, max(args.k, args.cap)),
             "size_min_med_max": [int(size.min()), int(np.median(size)), int(size.max())],
             "codes_without_hot_item": int((nhot == 0).sum()),
             "hot_siblings_per_row": float((row * nhot[c1]).sum()),   # hot items (500+ rows) in the cluster of a random training row
             "top_item_share_per_row": float((row * (top / np.maximum(mass, 1))[c1]).sum()),
             "mass_perplexity": float(np.exp(-(pm * np.log(pm)).sum()))}
    np.save(SID_DIR / f"{name}.npy", codes.numpy().astype(np.int16))
    path = SID_DIR / "stats.json"
    allstats = json.loads(path.read_text()) if path.exists() else {}
    allstats[name] = stats
    path.write_text(json.dumps(allstats, indent=1))
    print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
