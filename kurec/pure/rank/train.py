"""Training loop for the Pure ranker: Adam on the sum of per-task BCEs over standard-exposure train rows, several
evaluations per epoch (deep CTR models peak inside the first epochs), best weights by cfg["select_on"]."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from kurec.pure.rank.data import RankData
from kurec.pure.rank.model import DEFAULTS, Ranker


@torch.no_grad()
def task_probs(model: Ranker, z: torch.Tensor, joint: bool) -> torch.Tensor:
    """Logits [B, n_out] -> [B, n_tasks] scores in (0, 1). joint: combined with the exposure head when the model has one
    (expo_form "prob": times p(exposed)^expo_alpha; "odds": times the exposure odds^expo_alpha, mapped back into (0, 1))."""
    z = z.float()
    nt = len(model.tasks)
    if not (joint and model.expo):
        return torch.sigmoid(z[:, :nt])
    if model.cfg.get("expo_form", "prob") == "odds":
        # the exposure head is trained against sampled pairs, so its logit is a log density ratio up to a constant; the
        # sigmoid saturates for every plausible candidate and flattens exactly the pairs a ranker has to order.
        # sigmoid(log p(feedback | exposed) + alpha * logit) is a monotone map of p(feedback | exposed) * odds^alpha
        return torch.sigmoid(F.logsigmoid(z[:, :nt]) + model.cfg["expo_alpha"] * z[:, nt:])
    return torch.sigmoid(z[:, :nt]) * torch.sigmoid(z[:, nt:]).pow(model.cfg["expo_alpha"])


def eval_batch(model: Ranker, default: int) -> int:
    """Rows per scoring batch: cfg["eval_batch"] when set (attention over long token lists needs smaller ones)."""
    return int(model.cfg.get("eval_batch") or default)


@torch.no_grad()
def predict(model: Ranker, data: RankData, rows: dict, batch: int | None = None, joint: bool = False) -> np.ndarray:
    """[N, n_tasks] probabilities for stored rows (features at each row's own time)."""
    model.eval()
    batch = batch or eval_batch(model, 1 << 16)
    n = rows["u"].numel()
    out = np.empty((n, len(model.tasks)), dtype=np.float32)
    for a in range(0, n, batch):
        idx = torch.arange(a, min(a + batch, n), device=data.device)
        out[a:a + batch] = task_probs(model, model(data.batch(rows, idx), data), joint).cpu().numpy()
    return out


def negatives(data: RankData, rows: dict, idx: torch.Tensor, k: int, stale_prob: float = 0.0, stale_days: float = 7.0,
              inbatch: float = 0.0, cand: float = 0.0) -> dict:
    """k pairs (user of a random row of the batch, uniformly sampled item) at that row's time and tab: items the old
    system did not show there. "src" holds the source row of each pair.
    cand: share of the pairs whose item is drawn from the user's retrieval candidates at the latest cut at or before
    the row (data.set_candidates) instead of the whole pool: items the retrieval stage would hand to the ranker.
    Rows before the first cut have no such list and stay uniform."""
    src = idx[torch.randint(0, idx.numel(), (k,), device=data.device)]
    item = torch.randint(0, data.n_items, (k,), device=data.device)
    if cand > 0:
        if data.neg_cands is None:
            raise ValueError("neg_cand needs the retrieval candidates: RankData.set_candidates")
        cut = torch.searchsorted(data.neg_times, rows["t"][src], right=True) - 1
        pick = torch.randint(0, data.neg_cands.shape[2], (k,), device=data.device)
        from_list = data.neg_cands[cut.clamp(min=0), rows["u"][src], pick].long()
        item = torch.where((cut >= 0) & (torch.rand(k, device=data.device) < cand), from_list, item)
    if inbatch > 0:  # a share drawn from the items of the batch: the exposure distribution instead of the uniform one
        other = rows["i"][idx[torch.randint(0, idx.numel(), (k,), device=data.device)]]
        item = torch.where(torch.rand(k, device=data.device) < inbatch, other, item)
    if stale_prob > 0:
        b = data.stale_pairs(rows["u"][src], item, rows["t"][src], rows["tab"][src], stale_prob, stale_days)
    else:
        b = data.pairs(rows["u"][src], item, rows["t"][src], rows["tab"][src])
    b["src"] = src
    return b


def train(cfg: dict, data: RankData, evaluator, log=print, model_cls=Ranker):
    """evaluator.evaluate(model) -> metrics dict containing cfg["select_on"]. Returns (best model, best metrics, history)."""
    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = model_cls(cfg, data).to(data.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    rows = data.rows["train"]
    n = rows["u"].numel()
    keep = None
    if cfg["train_frac"] < 1.0:  # a fixed random subset of the train rows (features still count every earlier event)
        g = torch.Generator().manual_seed(1000 + cfg["seed"])
        n = max(1, round(n * cfg["train_frac"]))
        keep = torch.randperm(rows["u"].numel(), generator=g)[:n].to(data.device)
    y_all = rows["y"][:, model.tasks]
    nt = len(model.tasks)
    if model.expo and cfg["neg_ratio"] <= 0:
        raise ValueError("expo_head needs sampled unexposed pairs: set neg_ratio > 0")
    tw = torch.tensor(cfg["task_weights"] or [1.0] * model.n_out, device=data.device)
    steps = math.ceil(n / cfg["batch"])
    eval_at = {round(k * steps / cfg["evals_per_epoch"]) for k in range(1, cfg["evals_per_epoch"] + 1)}
    key, best, best_state, bad, hist = cfg["select_on"], None, None, 0, []
    sp = cfg["stale_prob"]
    t0, t_eval, tot, cnt, step = time.time(), 0.0, 0.0, 0, 0
    for epoch in range(cfg["epochs"]):
        perm = torch.randperm(n, device=data.device)
        for s in range(1, steps + 1):
            model.train()
            idx = perm[(s - 1) * cfg["batch"]:s * cfg["batch"]]
            if keep is not None:
                idx = keep[idx]
            if sp > 0:  # a share of the rows with features from before their own time (as at a snapshot)
                b = data.stale_pairs(rows["u"][idx], rows["i"][idx], rows["t"][idx], rows["tab"][idx], sp, cfg["stale_days"])
            else:
                b = data.batch(rows, idx)
            logits = model(b, data)
            w = torch.where(rows["tab"][idx] == 1, 1.0, cfg["other_tab_weight"])[:, None]
            per_task = (F.binary_cross_entropy_with_logits(logits[:, :nt], y_all[idx], reduction="none") * w).sum(0) / w.sum()
            if cfg["neg_ratio"] > 0:  # sampled unexposed pairs (sample-selection bias, docs/RANK_PURE.zh-CN.md)
                nb = negatives(data, rows, idx, max(1, round(idx.numel() * cfg["neg_ratio"])), sp, cfg["stale_days"],
                               cfg["neg_inbatch"], cfg["neg_cand"])
                zn = model(nb, data)
                ze = logits[:, nt] if model.expo else None
                if model.expo and cfg["neg_cand"] > 0 and cfg["neg_cand_logq"]:  # undo the non-uniform sampling
                    # the list a pair was drawn from is the one of its source row's time (nb["t"] may be a stale feature time)
                    zn = torch.cat([zn[:, :nt], (zn[:, nt] - data.cand_offset(nb["u"], nb["i"], rows["t"][nb["src"]], cfg["neg_cand"]))[:, None]], 1)
                    ze = ze - data.cand_offset(rows["u"][idx], rows["i"][idx], rows["t"][idx], cfg["neg_cand"])
                neg = cfg["neg_weight"] * F.binary_cross_entropy_with_logits(zn, torch.zeros_like(zn), reduction="none").mean(0)
                if model.expo:  # they only train the exposure head; the feedback heads see exposure rows alone
                    seen = F.binary_cross_entropy_with_logits(ze, torch.ones_like(ze))
                    per_task = torch.cat([per_task, (seen + neg[nt])[None]])
                else:  # negatives of every task
                    per_task = per_task + neg
            loss = (per_task * tw).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            step += 1
            if cfg["warmup"] > 0:  # linear warm-up of the learning rate over the first steps
                for g in opt.param_groups:
                    g["lr"] = cfg["lr"] * min(1.0, step / cfg["warmup"])
            if cfg["clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            tot, cnt = tot + loss.item(), cnt + 1
            if s not in eval_at:
                continue
            te = time.time()
            train_s = te - t0 - t_eval  # training time only
            m = evaluator.evaluate(model)
            t_eval += time.time() - te
            m.update(epoch=round(epoch + s / steps, 3), train_loss=tot / cnt, seconds=round(train_s, 1))
            tot, cnt = 0.0, 0
            hist.append(m)
            log(f"ep {m['epoch']:.2f} loss {m['train_loss']:.4f} " + " ".join(f"{k} {v:.4f}" for k, v in m.items() if "gauc" in k or k == key))
            if best is None or m[key] > best[key]:
                best, best_state, bad = m, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            if bad >= cfg["patience"]:
                break
        if bad >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    return model, best, hist
