"""Training loop, evaluation and run archive for the learning track (docs/LEARN_3DAY.zh-CN.md).

Kept short on purpose: the whole train split sits on the GPU (5.0M rows, ~2.3 GB), batches are random index slices.
Evaluation is the fixed protocol of PLAN §4 through kurec.metrics: test tab 1 (per-user and per-request GAUC) and the
random-exposure set (per-user GAUC with a bootstrap interval). Runs land in runs/<timestamp>_<name>/ with the same
pred_<set>.parquet layout as kurec runs, so scripts/compare_runs.py pairs a learning run with any earlier run.
"""
from __future__ import annotations

import copy
import inspect
import json
import time
from datetime import datetime

import numpy as np
import polars as pl
import torch
from torch import nn

from kurec.config import RUNS_DIR
from kurec.features import LABELS_EVAL
from kurec.metrics import evaluate, gauc
from kurec.train import request_ids
from learn import data
from learn.models import MODELS

REPORT = [("test_tab1", "is_click", "gauc"), ("test_tab1", "is_click", "gauc_request"), ("random", "is_click", "gauc"),
          ("test_tab1", "long_view", "gauc"), ("random", "long_view", "gauc"), ("test_tab1", "is_like", "gauc"),
          ("test_tab1", "is_follow", "gauc"), ("random", "is_click", "calib_ratio")]


def build(model: str, tasks: list[str], ids: bool = False, seed: int = 0, **kw) -> nn.Module:
    torch.manual_seed(seed)
    cls = MODELS[model]
    _, names, cards = data.fields(ids)
    if "field_names" in inspect.signature(cls).parameters:
        kw["field_names"] = names
    return cls(cards, data.n_dense(), len(tasks), **kw)


@torch.no_grad()
def predict(model: nn.Module, cat: np.ndarray, dense: np.ndarray, device: str, batch_size: int = 1 << 15) -> np.ndarray:
    """Probabilities [n, T]."""
    model.eval()
    out = []
    for b in range(0, cat.shape[0], batch_size):
        c = torch.from_numpy(cat[b:b + batch_size]).to(device).long()
        d = torch.from_numpy(dense[b:b + batch_size]).to(device)
        out.append(torch.sigmoid(model(c, d)).float().cpu().numpy())
    model.train()
    return np.concatenate(out)


def fit(model: nn.Module, tr: data.Split, va: data.Split, task_weights=None, lr: float = 1e-3, epochs: int = 3,
        batch_size: int = 4096, evals_per_epoch: int = 2, device: str = "cuda", log=print) -> dict:
    """Adam on sum_k w_k * BCE_k. Valid GAUC of the first task after every 1/evals_per_epoch epoch; keeps the best weights."""
    model.to(device)
    cat = torch.from_numpy(tr.cat).to(device).long()
    dense = torch.from_numpy(tr.dense).to(device)
    Y = torch.from_numpy(tr.Y).to(device)
    w = torch.tensor(task_weights or [1.0] * Y.shape[1], device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    n, steps = cat.shape[0], -(-cat.shape[0] // batch_size)
    eval_at = {round(steps * (k + 1) / evals_per_epoch) for k in range(evals_per_epoch)}
    users = va.meta["user_id"].to_numpy()
    best, curve, losses, t0 = (-1.0, None, None), [], [], time.time()
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for step in range(steps):
            idx = perm[step * batch_size:(step + 1) * batch_size]
            loss = (bce(model(cat[idx], dense[idx]), Y[idx]).mean(0) * w).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0:
                losses.append(loss.item())
            if step + 1 in eval_at:
                g = gauc(va.Y[:, 0], predict(model, va.cat, va.dense, device)[:, 0], users)
                at = round(epoch + (step + 1) / steps, 2)
                curve.append({"epoch": at, "valid_gauc": g})
                log(f"epoch {at:.2f}  train loss {np.mean(losses[-50:]):.4f}  valid gauc {g:.4f}  {time.time() - t0:.0f}s")
                if g > best[0]:
                    best = (g, at, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    del cat, dense, Y
    torch.cuda.empty_cache()
    return {"best_valid_gauc": best[0], "best_epoch": best[1], "curve": curve, "train_seconds": time.time() - t0}


def score(p: np.ndarray, tasks: list[str]) -> dict[str, np.ndarray]:
    """Score per evaluated label: its own head if trained on it, else the first task's head."""
    return {lab: p[:, tasks.index(lab) if lab in tasks else 0] for lab in LABELS_EVAL}


def evaluate_sets(model: nn.Module, tasks: list[str], ids: bool, device: str, bootstrap: int = 1000, run_dir=None, log=print) -> dict:
    results = {}
    for set_name, split, tab in (("test_tab1", "test", 1), ("random", "random", None)):
        s = data.load(split, tasks, ids=ids, tab=tab)
        p = predict(model, s.cat, s.dense, device)
        req = request_ids(s.meta) if set_name == "test_tab1" else None  # random: one video per request
        users = s.meta["user_id"].to_numpy()
        sc = score(p, tasks)
        results[set_name] = {lab: evaluate(s.meta[lab].to_numpy(), sc[lab], users, request=req,
                                           bootstrap=bootstrap if set_name == "random" else 0) for lab in LABELS_EVAL}
        if run_dir is not None:
            frame = s.meta.select("row_id", "user_id", *LABELS_EVAL).with_columns(
                p=pl.Series(p[:, 0]), **{f"p_{t}": pl.Series(p[:, k]) for k, t in enumerate(tasks)})
            frame.with_columns(pl.col("^p.*$").cast(pl.Float32)).write_parquet(run_dir / f"pred_{set_name}.parquet")
        log(f"{set_name}: n={s.meta.height} " + " ".join(f"gauc[{lab}]={results[set_name][lab]['gauc']:.4f}" for lab in LABELS_EVAL))
        del s, p
    return results


def report_row(results: dict) -> dict:
    return {f"{lab}/{set_name}/{m}": results[set_name][lab][m] for set_name, lab, m in REPORT}


def run(name: str, model: str, tasks: list[str], model_kw: dict | None = None, train_kw: dict | None = None, ids: bool = False,
        seed: int = 0, device: str = "cuda", bootstrap: int = 1000):
    """Train + evaluate + archive one model. Returns the run directory."""
    model_kw, train_kw = dict(model_kw or {}), dict(train_kw or {})
    run_dir = RUNS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{name}"
    run_dir.mkdir(parents=True)
    config = {"name": name, "stage": "learn", "label": tasks[0], "labels": tasks, "feature_set": data.FEATURE_SET,
              "model": {"type": "learn", "arch": model, "ids": ids, "seed": seed, **model_kw}, "train": train_kw}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    log_file = open(run_dir / "log.txt", "w", encoding="utf-8")

    def log(msg: str):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    torch.manual_seed(seed)
    net = build(model, tasks, ids=ids, seed=seed, **model_kw)
    log(f"{name}: {model} tasks={tasks} params={sum(p.numel() for p in net.parameters()):,}")
    tr, va = data.load("train", tasks, ids=ids), data.load("valid", tasks, ids=ids)
    log(f"train {tr.cat.shape[0]:,} rows, valid {va.cat.shape[0]:,}; positive rate " +
        " ".join(f"{t}={tr.Y[:, k].mean():.4f}" for k, t in enumerate(tasks)))
    info = fit(net, tr, va, device=device, log=log, **train_kw)
    del tr, va
    torch.save(net.state_dict(), run_dir / "model.pt")
    results = evaluate_sets(net, tasks, ids, device, bootstrap, run_dir, log)
    metrics = {"run_id": run_dir.name, "train": info, "results": results, "summary": report_row(results)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    log("summary " + json.dumps({k: round(v, 4) for k, v in metrics["summary"].items()}))
    log_file.close()
    return run_dir
