"""Training loop, evaluation and run archive for the learning track (learn/PLAN.md).

Kept short on purpose: the whole train split sits on the GPU (5.0M rows, ~2.3 GB), batches are random index slices.
Evaluation is the fixed protocol of PLAN §4 through kurec.metrics: test tab 1 (per-user and per-request GAUC) and the
random-exposure set (per-user GAUC with a bootstrap interval). Runs land in learn/runs/<timestamp>_<name>/ with the same
pred_<set>.parquet layout as kurec runs, so learn/compare.py pairs a learning run with any earlier run.
"""
from __future__ import annotations

import copy
import inspect
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from kurec.features import LABELS_EVAL
from kurec.metrics import calibration_ratio, evaluate, gauc, logloss, per_group_auc
from kurec.train import request_ids
from learn import data
from learn.models import MODELS

RUNS_DIR = Path(__file__).resolve().parent / "runs"  # learning runs stay inside learn/ (git-ignored)

REPORT = [("test_tab1", "is_click", "gauc"), ("test_tab1", "is_click", "gauc_request"), ("random", "is_click", "gauc"),
          ("test_tab1", "long_view", "gauc"), ("random", "long_view", "gauc"), ("test_tab1", "is_like", "gauc"),
          ("test_tab1", "is_follow", "gauc"), ("random", "is_click", "calib_ratio"), ("test_tab1", "is_click", "calib_ratio"),
          ("test_tab1", "is_like", "calib_ratio")]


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


def calibrate(p: np.ndarray, alpha: float) -> np.ndarray:
    """排序01: undo negative down-sampling. Trained on all positives and a fraction alpha of the negatives, the model
    predicts p = P / (P + alpha * N) instead of the true rate P / (P + N); solving for the true rate gives
    p_true = alpha * p / ((1 - p) + alpha * p). Monotone in p, so AUC / GAUC are unchanged; only calibration moves."""
    return alpha * p / ((1 - p) + alpha * p)


def valid_point(model: nn.Module, va: data.Split, tasks: list[str], device: str, neg_rate=None) -> dict:
    """Per-task valid LogLoss, and GAUC for 0/1 targets (a soft target such as play_time has no AUC).
    With neg_rate the LogLoss is of the calibrated prediction, as at test time; the uncalibrated one is kept as _raw.
    valid_gauc/ is over all tabs; valid_gauc_tab1/ over tab 1 only, the scene the test set is restricted to (PLAN §4) --
    all tabs mixed lets scene differences into a per-user AUC."""
    p = predict(model, va.cat, va.dense, device)
    users = va.meta["user_id"].to_numpy()
    tab1 = (va.meta["tab"] == 1).to_numpy() if "tab" in va.meta.columns else None
    out = {}
    for k, t in enumerate(tasks):
        y = va.Y[:, k]
        if neg_rate is None:
            out[f"valid_logloss/{t}"] = logloss(y, p[:, k])
        else:
            out[f"valid_logloss/{t}"] = logloss(y, calibrate(p[:, k], neg_rate[k]))
            out[f"valid_logloss_raw/{t}"] = logloss(y, p[:, k])
        binary = np.isin(y, (0, 1)).all()
        out[f"valid_gauc/{t}"] = gauc(y, p[:, k], users) if binary else float("nan")
        if tab1 is not None:
            out[f"valid_gauc_tab1/{t}"] = gauc(y[tab1], p[tab1, k], users[tab1]) if binary else float("nan")
    return out


def selection_score(point: dict, tasks: list[str], select: str = "first", select_tab: int | None = None) -> float:
    """The number the best checkpoint is chosen by: valid GAUC of the first task ("first") or the mean over the tasks
    that have one ("mean"); on all tabs, or on tab 1 only (select_tab=1)."""
    prefix = "valid_gauc_tab1/" if select_tab == 1 else "valid_gauc/"
    if select == "first":
        return point[prefix + tasks[0]]
    if select == "mean":
        return float(np.nanmean([point[prefix + t] for t in tasks]))
    raise ValueError(f"unknown select {select!r}")


def fit(model: nn.Module, tr: data.Split, va: data.Split, tasks: list[str] | None = None, task_weights=None, neg_rate=None,
        lr: float = 1e-3, epochs: int = 3, batch_size: int = 4096, evals_per_epoch: int = 4, select: str = "first",
        select_tab: int | None = None, device: str = "cuda", log=print) -> dict:
    """Adam on sum_k w_k * BCE_k; keeps the weights with the best selection_score (default: valid GAUC of the first task
    on all tabs; select / select_tab change it, see selection_score).

    Every 1/evals_per_epoch epoch one curve point: per-task train loss (mean since the previous point, the loss each task
    actually optimised) and per-task valid GAUC / LogLoss. run() writes the points to curve.csv and plots them.

    neg_rate (E1.2): per-task fraction alpha_k of that task's negatives kept in its loss, redrawn every batch. Each task
    then trains as if on a data set down-sampled to alpha_k of its negatives (the rows still go through the forward pass,
    since another task may need them); the loss of task k is averaged over the rows it keeps.
    """
    model.to(device)
    cat = torch.from_numpy(tr.cat).to(device).long()
    dense = torch.from_numpy(tr.dense).to(device)
    Y = torch.from_numpy(tr.Y).to(device)
    tasks = tasks or [f"task{k}" for k in range(Y.shape[1])]
    w = torch.tensor(task_weights or [1.0] * Y.shape[1], device=device)
    alpha = None if neg_rate is None else torch.tensor(neg_rate, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    n, steps = cat.shape[0], -(-cat.shape[0] // batch_size)
    eval_at = {round(steps * (k + 1) / evals_per_epoch) for k in range(evals_per_epoch)}
    acc, n_acc = torch.zeros(len(tasks), device=device), 0  # per-task train loss summed on the GPU, read only at eval points
    best, curve, t0 = (-1.0, None, None), [], time.time()
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for step in range(steps):
            idx = perm[step * batch_size:(step + 1) * batch_size]
            y = Y[idx]
            per_row = bce(model(cat[idx], dense[idx]), y)
            if alpha is None:
                task_loss = per_row.mean(0)
            else:
                keep = ((y > 0) | (torch.rand_like(y) < alpha)).float()
                task_loss = (per_row * keep).sum(0) / keep.sum(0).clamp_min(1)
            loss = (task_loss * w).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            acc += task_loss.detach()
            n_acc += 1
            if step + 1 in eval_at:
                point = {"epoch": round(epoch + (step + 1) / steps, 2), "seconds": round(time.time() - t0, 1),
                         **{f"train_loss/{t}": v for t, v in zip(tasks, (acc / n_acc).tolist())},
                         **valid_point(model, va, tasks, device, neg_rate)}
                acc.zero_()
                n_acc = 0
                curve.append(point)
                log(f"epoch {point['epoch']:.2f}  " + "  ".join(
                    f"{t}: loss {point[f'train_loss/{t}']:.4f} vgauc {point[f'valid_gauc/{t}']:.4f}" for t in tasks)
                    + f"  {point['seconds']:.0f}s")
                g = point["select_score"] = selection_score(point, tasks, select, select_tab)
                if g > best[0]:
                    best = (g, point["epoch"], copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    del cat, dense, Y
    torch.cuda.empty_cache()
    return {"best_valid_gauc": best[0], "best_epoch": best[1], "curve": curve, "train_seconds": time.time() - t0}


def score(p: np.ndarray, tasks: list[str]) -> dict[str, np.ndarray]:
    """Score per evaluated label: its own head if trained on it, else the first task's head."""
    return {lab: p[:, tasks.index(lab) if lab in tasks else 0] for lab in LABELS_EVAL}


def evaluate_sets(model: nn.Module, tasks: list[str], ids: bool, device: str, bootstrap: int = 1000, run_dir=None, log=print,
                  neg_rate=None) -> dict:
    """neg_rate: the training down-sampling rates; predictions are calibrated back before scoring, and the
    uncalibrated calib_ratio / logloss are kept as calib_ratio_raw / logloss_raw.

    With run_dir, also writes the diagnostics a report needs beyond the headline numbers, for each trained 0/1 task:
      calibration.csv     20 equal-count bins of the prediction: mean predicted vs observed rate (reliability curve)
      per_user_auc.parquet  one AUC per (set, task, user) with n / n_pos: which users a change helps, paired across runs
    """
    results, calib_rows, user_frames = {}, [], []
    for set_name, split, tab in (("test_tab1", "test", 1), ("random", "random", None)):
        s = data.load(split, tasks, ids=ids, tab=tab)
        raw = predict(model, s.cat, s.dense, device)
        p = raw if neg_rate is None else np.stack([calibrate(raw[:, k], a) for k, a in enumerate(neg_rate)], axis=1)
        req = request_ids(s.meta) if set_name == "test_tab1" else None  # random: one video per request
        users = s.meta["user_id"].to_numpy()
        sc, sc_raw = score(p, tasks), score(raw, tasks)
        results[set_name] = {lab: evaluate(s.meta[lab].to_numpy(), sc[lab], users, request=req,
                                           bootstrap=bootstrap if set_name == "random" else 0) for lab in LABELS_EVAL}
        if neg_rate is not None:
            for lab in LABELS_EVAL:
                y = s.meta[lab].to_numpy()
                results[set_name][lab].update(calib_ratio_raw=calibration_ratio(y, sc_raw[lab]), logloss_raw=logloss(y, sc_raw[lab]))
        if run_dir is not None:
            frame = s.meta.select("row_id", "user_id", *LABELS_EVAL).with_columns(
                p=pl.Series(p[:, 0]), **{f"p_{t}": pl.Series(p[:, k]) for k, t in enumerate(tasks)})
            frame.with_columns(pl.col("^p.*$").cast(pl.Float32)).write_parquet(run_dir / f"pred_{set_name}.parquet")
            for t in (t for t in tasks if t in LABELS_EVAL):
                y = s.meta[t].to_numpy()
                calib_rows += [{"set": set_name, "task": t, **b} for b in reliability_bins(y, sc[t])]
                ids_, aucs, ns, npos = per_group_auc(y, sc[t], users)
                user_frames.append(pl.DataFrame({"set": set_name, "task": t, "user_id": ids_, "auc": aucs, "n": ns, "n_pos": npos}))
        log(f"{set_name}: n={s.meta.height} " + " ".join(f"gauc[{lab}]={results[set_name][lab]['gauc']:.4f}" for lab in LABELS_EVAL))
        del s, p, raw
    if run_dir is not None:
        pl.DataFrame(calib_rows).write_csv(run_dir / "calibration.csv")
        pl.concat(user_frames).write_parquet(run_dir / "per_user_auc.parquet")
    return results


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 20) -> list[dict]:
    """Equal-count bins of p: mean predicted vs observed positive rate. A calibrated model lies on the diagonal."""
    order = np.argsort(p, kind="stable")
    return [{"bin": b, "n": int(idx.size), "p_mean": float(p[idx].mean()), "y_rate": float(y[idx].mean())}
            for b, idx in enumerate(np.array_split(order, n_bins)) if idx.size]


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
    info = fit(net, tr, va, tasks=tasks, device=device, log=log, **train_kw)
    pl.DataFrame(info["curve"]).write_csv(run_dir / "curve.csv")
    diagnose(net, va, tasks, device, run_dir)
    del tr, va
    torch.save(net.state_dict(), run_dir / "model.pt")
    results = evaluate_sets(net, tasks, ids, device, bootstrap, run_dir, log, neg_rate=train_kw.get("neg_rate"))
    metrics = {"run_id": run_dir.name, "train": info, "results": results, "summary": report_row(results)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    log("summary " + json.dumps({k: round(v, 4) for k, v in metrics["summary"].items()}))
    log_file.close()
    from learn import plots  # matplotlib only once the run is safely on disk
    plots.plot_run(run_dir)
    return run_dir


@torch.no_grad()
def diagnose(model: nn.Module, va: data.Split, tasks: list[str], device: str, run_dir: Path, n: int = 1 << 16) -> None:
    """Model-specific internals -> diagnostics.json, when the model defines diagnose(cat, dense, tasks) -> JSON-able dict
    (e.g. MMoE's average gate weight per task and expert, SENet's average weight per field), on 65,536 valid rows."""
    if not hasattr(model, "diagnose"):
        return
    rows = np.random.default_rng(0).choice(va.cat.shape[0], size=min(n, va.cat.shape[0]), replace=False)
    model.eval()
    out = model.diagnose(torch.from_numpy(va.cat[rows]).to(device).long(), torch.from_numpy(va.dense[rows]).to(device), tasks)
    model.train()
    (run_dir / "diagnostics.json").write_text(json.dumps(out, indent=1, default=float))
