"""Collaborative item vectors for the semantic IDs: the item embeddings of the ID model (tier A of the next-item
benchmark), trained on every sequence without its last two rows, so neither the validation nor the test target is seen.

    python scripts/pure/genrec/cf_emb.py        # -> data/processed/pure/genrec/emb_cf.npy, row r = item r + 1
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from kurec.pure.data import PURE_DIR
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.model import DEFAULTS
from kurec.pure.nextitem.train import train

GEN_DIR = PURE_DIR / "genrec"
TIER_A = {"rope": ["pos", "time"], "pos": "none", "hist_mask": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=76)  # the epoch the validation phase of tier A selected
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    data = SeqData.load(device="cuda" if torch.cuda.is_available() else "cpu")
    cfg = {**DEFAULTS, **TIER_A, "epochs": args.epochs, "eval_every": 19, "patience": 0, "seed": args.seed}
    model, hist = train(cfg, data, drop=2, eval_drop=1)
    np.save(GEN_DIR / "emb_cf.npy", model.item_emb.weight[1:].detach().float().cpu().numpy())
    print("saved", GEN_DIR / "emb_cf.npy", "| valid", {k: round(hist[-1][k], 4) for k in ("hr@10", "ndcg@10")})


if __name__ == "__main__":
    main()
