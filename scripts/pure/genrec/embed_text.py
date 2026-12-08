"""Text vectors of the benchmark items: Qwen3-Embedding over "category path + caption + cover text".

    python scripts/pure/genrec/embed_text.py        # -> data/processed/pure/genrec/{item_text.parquet, emb_text.npy}

Row r of both files is item r + 1 of the next-item benchmark (the `video` array of seq.npz). --space pure covers the
whole candidate pool of the funnel instead (row r = dense item index r of video_index.parquet), files *_pure.*.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from kurec.pure.data import PURE_DIR
from kurec.pure.genrec.text import read_text
from kurec.pure.nextitem.data import NEXT_DIR

GEN_DIR = PURE_DIR / "genrec"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max_tokens", type=int, default=192)
    ap.add_argument("--space", default="next", choices=["next", "pure"])
    args = ap.parse_args()
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    tag = "" if args.space == "next" else "_pure"
    if args.space == "next":
        with np.load(NEXT_DIR / "seq.npz") as z:
            video = z["video"]
    else:
        import polars as pl
        video = pl.read_parquet(PURE_DIR / "video_index.parquet").sort("i")["video_id"].to_numpy()
    df = read_text(video.tolist())
    df.write_parquet(GEN_DIR / f"item_text{tag}.parquet")
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float16).cuda().eval()
    texts, out = df["text"].to_list(), []
    with torch.no_grad():
        for i in range(0, len(texts), args.batch):
            b = tok(texts[i:i + args.batch], padding=True, truncation=True, max_length=args.max_tokens, return_tensors="pt").to("cuda")
            h = model(**b).last_hidden_state[:, -1]  # last-token pooling (left padding), as the model card prescribes
            out.append(F.normalize(h.float(), dim=-1).cpu())
    emb = torch.cat(out).numpy()
    np.save(GEN_DIR / f"emb_text{tag}.npy", emb)
    print("items", emb.shape, "| empty caption", float((df["caption"].fill_null("").str.len_chars() == 0).mean()))


if __name__ == "__main__":
    main()
