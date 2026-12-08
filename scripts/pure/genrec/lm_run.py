"""Language-model runs over semantic-ID tokens on the public next-item benchmark. A sweep file is a JSON list of
{"name": ..., "seeds": [...], "sid": ..., "backbone": ..., **overrides}; one run per (item, seed), pure_genlm_<name>_s<seed>.

    python scripts/pure/genrec/lm_run.py --sweep configs/pure/genrec/sweeps/l0_lm.json

backbone is a Hugging Face repo ("Qwen/Qwen2.5-0.5B-Instruct": pretrained weights, frozen, LoRA of rank lora_r plus the
code embeddings are trained; lora_r 0 trains everything) or {"hidden": .., "layers": .., "heads": .., "ff": ..}: the
same architecture with random weights, trained in full (no text, so no alignment tasks).

One training run on every sequence without its last two rows; cfg eval_users users are scored on the second-to-last
row after every epoch and the best epoch's weights are kept. That model then scores all users on the second-to-last
row ("valid") and on the last row ("test_noretrain": it never trained on the validation row) by beam search of
cfg width; the ranks are saved next to metrics.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import polars as pl
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from kurec.config import RUNS_DIR
from kurec.pure.data import PURE_DIR
from kurec.pure.genrec.lm import SidLM, add_lora, evaluate_lm, train_lm
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.evaluate import summarize
from kurec.pure.runlog import Run

GEN_DIR = PURE_DIR / "genrec"
SHOW = ["hr@10", "ndcg@10", "hr@50", "ndcg@50", "mrr"]
DEFAULTS = {
    "backbone": "Qwen/Qwen2.5-0.5B-Instruct", "lora_r": 64, "lora_alpha": 128, "lora_dropout": 0.0,
    "lr": 2e-4, "lr_emb": 1e-3, "wd": 0.0, "epochs": 3, "tokens": 3000, "max_items": 50, "warmup": 100, "clip": 1.0,
    "width": 50, "eval_users": 3000, "eval_every": 1, "eval_batch": 64, "amp": True, "seed": 0, "hist_mask": True,
    "align": 0.0, "align_batch": 32, "align_w": 1.0, "max_text": 64, "log_every": 200,
    "prefix": "用户依次看到的短视频：",
    "to_sid": "\n这个视频的编号是：", "to_text": "\n这个编号对应的视频是：",
}
SKIP = ("name", "seeds", "sid", "k")


def finished(name):
    return any((d / "metrics.json").exists() for d in RUNS_DIR.glob(f"*_{name}"))


def build(cfg, codes, k, device):
    spec = cfg["backbone"]
    if isinstance(spec, dict):  # random weights, small vocabulary: ids 1.. are the prefix tokens
        conf = Qwen2Config(vocab_size=32, hidden_size=spec["hidden"], intermediate_size=spec["ff"], num_hidden_layers=spec["layers"],
                           num_attention_heads=spec["heads"], num_key_value_heads=spec.get("kv_heads", spec["heads"]),
                           max_position_embeddings=1024, tie_word_embeddings=True, attention_dropout=spec.get("dropout", 0.0))
        torch.manual_seed(cfg["seed"])
        model = SidLM(Qwen2ForCausalLM(conf), codes, k, torch.arange(1, 5), cfg["hist_mask"])
        return model.to(device), None
    tok = AutoTokenizer.from_pretrained(spec)
    lora = cfg["lora_r"] > 0
    backbone = AutoModelForCausalLM.from_pretrained(spec, torch_dtype=torch.bfloat16 if lora else torch.float32)
    if lora:
        add_lora(backbone, cfg["lora_r"], cfg["lora_alpha"], dropout=cfg["lora_dropout"])
    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    torch.manual_seed(cfg["seed"])
    model = SidLM(backbone, codes, k, torch.tensor(ids(cfg["prefix"])), cfg["hist_mask"]).to(device)
    if cfg["align"] > 0:
        text = pl.read_parquet(GEN_DIR / "item_text.parquet")["text"].to_list()
        enc = tok(text, add_special_tokens=False, truncation=True, max_length=cfg["max_text"])["input_ids"]
        model.set_text({i + 1: v for i, v in enumerate(enc)}, ids(cfg["to_sid"]), ids(cfg["to_text"]), tok.eos_token_id, cfg["max_text"])
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--prefix", default="pure_genlm")
    ap.add_argument("--head_users", type=int, default=0, help="keep only the first users (smoke tests)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.9)  # fail instead of spilling into shared memory
    data = SeqData.load(device=device)
    if args.head_users:
        from kurec.pure.nextitem.data import NEXT_DIR
        with np.load(NEXT_DIR / "seq.npz") as z:
            rows = int(z["offset"][args.head_users])
            data = SeqData({f: (z[f][:args.head_users + (f == "offset")] if f in ("user", "offset") else z[f] if f == "video" else z[f][:rows])
                            for f in z.files}, device)
    for item in json.loads(Path(args.sweep).read_text(encoding="utf-8")):
        cfg0 = {**DEFAULTS, **{f: v for f, v in item.items() if f not in SKIP}}
        codes = torch.as_tensor(np.load(GEN_DIR / "sid" / f"{item['sid']}.npy").astype(np.int64))
        k = item.get("k", int(codes.max()) + 1)
        for seed in item.get("seeds", [cfg0["seed"]]):
            name = f"{args.prefix}_{item['name']}_s{seed}"
            if args.resume and finished(name):
                continue
            cfg = {**cfg0, "seed": seed}
            run = Run(name, {**cfg, "sid": item["sid"]})
            try:
                model, _ = build(cfg, codes, k, device)
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                total = sum(p.numel() for p in model.parameters())
                run.log(f"params {total / 1e6:.1f}M, trainable {trainable / 1e6:.2f}M")
                best = {"ndcg": -1.0, "state": None, "epoch": 0}

                def keep(hist):
                    if "ndcg@10" in hist[-1] and hist[-1]["ndcg@10"] > best["ndcg"]:
                        best.update(ndcg=hist[-1]["ndcg@10"], epoch=hist[-1]["epoch"],
                                    state={n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad})

                t0 = time.time()
                hist = train_lm(cfg, model, data, drop=2, eval_drop=1, log=run.log, on_eval=keep)
                train_s = time.time() - t0
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in best["state"]:
                            p.copy_(best["state"][n].to(p.device))
                out = {"n_params": total, "n_trainable": trainable, "history": hist, "best_epoch": best["epoch"], "train_seconds": train_s,
                       "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0.0}
                users = torch.arange(data.n_users)
                for part, drop in (("valid", 1), ("test_noretrain", 0)):
                    t1 = time.time()
                    ranks = evaluate_lm(model, data, drop, users, cfg["width"], cfg["max_items"], cfg["eval_batch"], cfg["amp"] and device == "cuda")
                    np.save(run.dir / f"ranks_{part}.npy", ranks.astype(np.int32))
                    out[part] = {"final": summarize(ranks), "seconds": time.time() - t1, "width": cfg["width"]}
                    run.log(f"{part.upper()} (epoch {best['epoch']}, beam {cfg['width']}): " + " ".join(f"{m} {out[part]['final'][m]:.4f}" for m in SHOW))
                run.metrics(out)
                del model
            except Exception as e:  # keep the sweep alive
                run.log(f"FAILED {type(e).__name__}: {e}")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
