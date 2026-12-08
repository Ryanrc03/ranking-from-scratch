"""Training loop of the public next-item benchmark: one window per user and epoch, every row but the first is a target."""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from kurec.pure.nextitem.evaluate import evaluate, summarize
from kurec.pure.nextitem.model import NextItem


def _lr_factor(step: int, total: int, warmup: int, sched: str) -> float:
    if step < warmup:
        return (step + 1) / warmup
    if sched == "cos":
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return 1.0


def make_optimizer(cfg: dict, model) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, cfg["beta2"]), weight_decay=cfg["wd"])


def _swap(model, shadow: dict | None) -> None:
    """Exchange the model's parameters with the tensors of `shadow` (by parameter name) in place; None: nothing."""
    if shadow is None:
        return
    with torch.no_grad():
        for n, p in model.named_parameters():
            keep = p.detach().clone()
            p.copy_(shadow[n])
            shadow[n].copy_(keep)


def train(cfg: dict, data, drop: int, eval_drop: int | None = None, device=None, log=print, model_fn=NextItem,
          keep_best: bool = False, init: dict | None = None, on_epoch=None):
    """Train on every user's sequence without its last `drop` rows. With eval_drop, evaluates that target every
    cfg["eval_every"] epochs (and after the last one) and stops after cfg["patience"] evaluations without a better
    ndcg@10 (0 = never). model_fn builds the model from (cfg, n_items, t_min, t_max, n_users). Returns the model and the
    evaluation history; with keep_best the model carries the weights of its best evaluated epoch. init is a state dict
    to start from (a later training stage); on_epoch(model, epoch) runs after every epoch. With cfg ema the evaluated,
    kept and returned weights are a running average of the trained ones with that decay (warmed up over the first
    steps); on_epoch still sees the trained weights."""
    device = torch.device(device) if device is not None else data.device
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = model_fn(cfg, data.n_items, data.t_min, data.t_max, data.n_users).to(device)
    if init is not None:
        model.load_state_dict(init)
    opt = make_optimizer(cfg, model)
    amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator().manual_seed(cfg["seed"])
    accum = cfg["accum"]  # batches per optimizer step: data-parallel training on that many devices
    steps = math.ceil(data.n_users / cfg["batch"])
    total, step, t0 = math.ceil(steps / accum) * cfg["epochs"], 0, time.time()
    hist, best, bad, best_state = [], -1.0, 0, None
    ema = float(cfg.get("ema", 0.0))
    shadow = {n: p.detach().clone() for n, p in model.named_parameters()} if ema > 0 else None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        tot = 0.0
        batches = torch.randperm(data.n_users, generator=gen).split(cfg["batch"])
        for k in range(0, len(batches), accum):
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * _lr_factor(step, total, cfg["warmup"], cfg["sched"])
            group = batches[k:k + accum]
            opt.zero_grad(set_to_none=True)
            for users in group:
                w = data.window(users, drop, cfg["max_len"])
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    loss = model.loss(w)
                scaler.scale(loss / len(group)).backward()
                tot += float(loss.detach())
            if cfg["clip"] > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            scaler.step(opt)
            scaler.update()
            if shadow is not None:
                keep = min(ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        shadow[n].lerp_(p.detach(), 1 - keep)
            step += 1
        if on_epoch is not None:
            on_epoch(model, epoch)
        if eval_drop is not None and (epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]):
            _swap(model, shadow)  # the averaged weights are the ones evaluated and kept
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                m = summarize(evaluate(model, data, eval_drop, cfg["eval_batch"]))
            hist.append({"epoch": epoch, "seconds": time.time() - t0, "loss": tot / steps, **m})
            log(f"epoch {epoch:3d} loss {tot / steps:.4f} | hr@10 {m['hr@10']:.4f} ndcg@10 {m['ndcg@10']:.4f} "
                f"hr@50 {m['hr@50']:.4f} ndcg@50 {m['ndcg@50']:.4f} mrr {m['mrr']:.4f} | {time.time() - t0:.0f}s")
            if m["ndcg@10"] > best:
                best, bad = m["ndcg@10"], 0
                if keep_best:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            _swap(model, shadow)
            if cfg["patience"] and bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        _swap(model, shadow)
    return model, hist
