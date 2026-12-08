"""Semantic IDs of the benchmark items from one source of item vectors.

    python scripts/pure/genrec/build_sid.py --source text            # Qwen3-Embedding of category + caption
    python scripts/pure/genrec/build_sid.py --source cf              # item embeddings of the ID model
    python scripts/pure/genrec/build_sid.py --source hybrid          # both, concatenated with equal weight
    python scripts/pure/genrec/build_sid.py --source random          # distinct random codes (control)

Writes data/processed/pure/genrec/sid/<name>.npy (codes [N, L], row r = item r + 1) and adds the statistics of the
codes to sid/stats.json. <name> is <source>_<L>x<k> unless --name is given.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import polars as pl
import torch

from kurec.pure.data import PURE_DIR
from kurec.pure.genrec.sid import make_unique, prepare, purity, random_codes, rq_kmeans, rq_vae, sid_stats

GEN_DIR = PURE_DIR / "genrec"
SID_DIR = GEN_DIR / "sid"


def vectors(source: str, pca: int, tag: str = "") -> torch.Tensor:
    load = lambda f: torch.as_tensor(np.load(GEN_DIR / f"{f}{tag}.npy"))  # noqa: E731
    if source == "text":
        return prepare(load("emb_text"), pca)
    if source == "cf":
        return prepare(load("emb_cf"))
    if source == "hybrid":
        return torch.cat([prepare(load("emb_text"), pca or 64), prepare(load("emb_cf"))], 1)
    raise ValueError(source)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["text", "cf", "hybrid", "random"])
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--pca", type=int, default=0, help="principal axes kept of the text vectors (0 = all)")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--balanced", action="store_true", help="balanced k-means: at most ceil(N / k) items per code")
    ap.add_argument("--quantizer", default="kmeans", choices=["kmeans", "rqvae"], help="rqvae: learnt encoder + codebooks (TIGER / MiniOneRec)")
    ap.add_argument("--steps", type=int, default=3000, help="rqvae: full-batch training steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--space", default="next", choices=["next", "pure"], help="pure: the whole pool of the funnel; names get a pure_ prefix")
    args = ap.parse_args()
    tag = "" if args.space == "next" else "_pure"
    name = tag[1:] + tag[:1] + (args.name or f"{args.source}_{args.levels}x{args.k}")
    SID_DIR.mkdir(parents=True, exist_ok=True)
    text = pl.read_parquet(GEN_DIR / f"item_text{tag}.parquet")
    n = text.height
    stats = {"source": args.source, "levels": args.levels, "k": args.k, "pca": args.pca, "seed": args.seed, "balanced": args.balanced,
             "quantizer": args.quantizer}
    if args.source == "random":
        codes = random_codes(n, args.levels, args.k, args.seed)
    else:
        x = vectors(args.source, args.pca, tag)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if args.quantizer == "rqvae":  # quantises its own latents: the statistics below are measured there
            raw, z, books, info = rq_vae(x.to(dev), args.levels, args.k, steps=args.steps, seed=args.seed)
            stats["rqvae_recon"], stats["input_energy"] = info["recon"], float((x ** 2).mean())
            x = z.cpu() / z.cpu().norm(dim=1).pow(2).mean().sqrt()
            books = [b / z.cpu().norm(dim=1).pow(2).mean().sqrt().to(b.device) for b in books]
        else:
            raw, books = rq_kmeans(x.to(dev), args.levels, args.k, args.iters, args.seed, args.balanced)
        raw, books = raw.cpu(), [b.cpu() for b in books]
        stats["before_unique"] = sid_stats(raw, args.k)
        err, recon = [], torch.zeros_like(x)
        for lv in range(args.levels):
            recon = recon + books[lv][raw[:, lv]]
            err.append(float(((x - recon) ** 2).sum(1).mean()))
        stats["residual_energy"] = err  # mean squared norm left after each level (1.0 before the first)
        codes = make_unique(raw, x, books)
        stats["moved"] = int((codes != raw).any(1).sum())
    stats.update(sid_stats(codes, args.k))
    for lv, col in (("cat1", "cat1"), ("cat2", "cat2")):
        label = text[col].fill_null("UNKNOWN").to_list()
        stats[f"purity_{lv}_level1"] = purity(codes[:, 0], label)
        _, pair = torch.unique(codes[:, :2], dim=0, return_inverse=True)
        stats[f"purity_{lv}_level2"] = purity(pair, label)
    np.save(SID_DIR / f"{name}.npy", codes.numpy().astype(np.int16))
    path = SID_DIR / "stats.json"
    allstats = json.loads(path.read_text()) if path.exists() else {}
    allstats[name] = stats
    path.write_text(json.dumps(allstats, indent=1))
    show = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items() if k != "before_unique"}
    print(name, json.dumps(show, ensure_ascii=False))
    if "before_unique" in stats:
        b = stats["before_unique"]
        print("  before unique: collision_rate", round(b["collision_rate"], 4), "unique", b["unique"], "largest_group", b["largest_group"])


if __name__ == "__main__":
    main()
