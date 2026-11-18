"""Two-tower retrieval on KuaiRand-Pure. Same towers for every loss family; only the loss and its negatives change.

Everything lives on the GPU: train rows, per-user event streams (history is gathered by pointer, never materialised
per sample), feature tables, and the user x item masks used for false-negative masking and hard-negative weighting.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from kurec.pure.recall import losses
from kurec.pure.data import SNAPSHOT
from kurec.pure.evaluate import Evaluator, PureData
from kurec.pure.snapshot import EventIndex

DEFAULTS = dict(
    seed=0, dim=64, hist="click", hist_len=50, pool="mean", use_uid=False, use_user_feats=True, use_gap=True,
    item_id=True, item_side=True, id_dropout=0.0, cold_id_min=0, mlp_layers=1, hidden=256, dropout=0.0,
    loss="softmax_full", tau=0.07, mask_fn=True, hard_alpha=1.0, hard="all",
    n_neg=4, neg_hard=0.0, neg_inbatch=0.0, margin=0.3, logq=True, logq_kind="click", rows="pos",
    prior_beta=0.0, prior_infer=0.0, item_bias=False, item_stats=False, sched="none", n_interest=1, tf_layers=1,
    lv_weight=1.0, lr=1e-3, wd=0.0, batch=4096, epochs=20, patience=3, eval_every=1, select_on="rand/recall@100",
)
USER_NUM = ["follow_user_num", "fans_user_num", "friend_user_num", "register_days"]
ITEM_NUM = ["video_duration", "aspect"]
N_GAP, N_CNT, N_FB = 14, 8, 4


def _codes(s: pl.Series, n_bins: int | None = None) -> np.ndarray:
    """Dense codes for a categorical column, or quantile-bin codes for a numeric one."""
    x = s.fill_null(-1).to_numpy()
    if n_bins is not None:
        edges = np.unique(np.quantile(x.astype(np.float64), np.linspace(0, 1, n_bins + 1)[1:-1]))
        return np.searchsorted(edges, x).astype(np.int64)
    return np.unique(x, return_inverse=True)[1].astype(np.int64)


def _table(df: pl.DataFrame, index: pl.DataFrame, key: str, pos: str, num: list[str], skip: list[str]) -> np.ndarray:
    """[n, n_features] codes aligned to the dense index; rows missing from df get their own code."""
    df = index.join(df, on=key, how="left").sort(pos)
    cols = [c for c in df.columns if c not in (key, pos, *skip)]
    return np.stack([_codes(df[c].cast(pl.Float64) if c in num else df[c].cast(pl.Int64, strict=False), 16 if c in num else None)
                     for c in cols], axis=1)


class TTData:
    """GPU tensors shared by every run in a process."""

    def __init__(self, data: PureData, device: str = "cuda"):
        self.data, self.device = data, device
        nu, ni = data.n_users, data.n_items
        self.n_users, self.n_items = nu, ni
        d = data.dir
        self.user_cat = torch.as_tensor(_table(pl.read_parquet(d / "user.parquet"), pl.read_parquet(d / "user_index.parquet"),
                                               "user_id", "u", USER_NUM, []), device=device)
        video = pl.read_parquet(d / "video.parquet").with_columns(pl.col("upload_dt").cast(pl.Int32))
        self.item_cat = torch.as_tensor(_table(video, pl.read_parquet(d / "video_index.parquet"),
                                               "video_id", "i", ITEM_NUM, []), device=device)
        self.user_card = (self.user_cat.max(0).values + 1).tolist()
        self.item_card = (self.item_cat.max(0).values + 1).tolist()

        ev = data.ev.filter(pl.col("is_hate") == 0)
        fb = (pl.when(pl.col("long_view") == 1).then(3).when(pl.col("is_click") == 1).then(2)
              .when(pl.col("play_time_ms") >= 3000).then(1).otherwise(0).cast(pl.Int64).alias("fb"))
        ev = ev.with_columns(fb)
        self.streams = {}
        std = ev.filter(pl.col("is_rand") == 0)  # *_std streams leave random-exposure events out of the history
        for name, frame in (("click", ev.filter(pl.col("is_click") == 1)), ("all", ev),
                            ("click_std", std.filter(pl.col("is_click") == 1)), ("all_std", std)):
            ix = EventIndex(frame, nu)
            self.streams[name] = dict(
                index=ix, item=torch.as_tensor(ix.item, device=device), time=torch.as_tensor(ix.time, device=device),
                fb=torch.as_tensor(ix.frame["fb"].to_numpy(), device=device))

        tr = ev.filter((pl.col("split") == 0) & (pl.col("is_rand") == 0)).sort(["u", "time_ms", "i"])
        self.rows = {k: torch.as_tensor(tr[c].to_numpy().astype(np.int64), device=device)
                     for k, c in (("u", "u"), ("i", "i"), ("t", "time_ms"), ("y", "is_click"), ("lv", "long_view"))}
        self.ptr = {}
        for name, s in self.streams.items():
            lo, hi = s["index"].pointers(tr["u"].to_numpy(), tr["time_ms"].to_numpy())
            self.ptr[name] = (torch.as_tensor(lo, device=device), torch.as_tensor(hi, device=device))
        self.pos_rows = torch.nonzero(self.rows["y"] == 1).squeeze(1)

        u, i, y = (self.rows[k] for k in ("u", "i", "y"))
        self.pos_mask = torch.zeros(nu, ni, dtype=torch.bool, device=device)
        self.pos_mask[u[y == 1], i[y == 1]] = True
        short = torch.as_tensor(tr["play_time_ms"].to_numpy() < 3000, device=device)
        self.hard_mask = {}
        for name, sel in (("all", y == 0), ("short", (y == 0) & short)):
            m = torch.zeros(nu, ni, dtype=torch.bool, device=device)
            m[u[sel], i[sel]] = True
            self.hard_mask[name] = m & ~self.pos_mask
        # per-user lists of exposed-not-clicked items, for sampling hard negatives
        self.hard_list = {}
        for name, m in self.hard_mask.items():
            nz = m.nonzero()
            cnt = torch.bincount(nz[:, 0], minlength=nu)
            self.hard_list[name] = (nz[:, 1].contiguous(), torch.cumsum(cnt, 0) - cnt, cnt)
        freq = torch.bincount(i[y == 1], minlength=ni).float()
        self.logq = torch.log((freq + 1.0) / (freq.sum() + ni))
        self.item_clicks = freq
        expo = torch.bincount(i, minlength=ni).float()
        # item statistics over the train window only: counts (log2 buckets), click rate, recency of clicks
        t = self.rows["t"]
        late = t >= t.max() - 2 * 86400 * 1000
        lv = torch.bincount(i[self.rows["lv"] == 1], minlength=ni).float()
        recent = torch.bincount(i[(y == 1) & late], minlength=ni).float()
        first = torch.full((ni,), int(t.max()), device=device).scatter_reduce(0, i, t, reduce="amin")
        age_d = ((t.max() - first).float() / 86400e3).clamp(0, 15)
        self.item_stat = torch.stack([
            torch.log2(freq + 1).long(), torch.log2(expo + 1).long(), torch.log2(recent + 1).long(), torch.log2(lv + 1).long(),
            (10 * (freq + 2) / (expo + 4)).long().clamp(0, 10), (10 * (recent + 1) / (freq + 2)).long().clamp(0, 10),
            age_d.long(),
        ], 1)
        self.stat_card = (self.item_stat.max(0).values + 1).tolist()
        self.log_expo = torch.log(expo + 1.0)
        self.logq_expo = torch.log((expo + 1.0) / (expo.sum() + ni))

    def history(self, stream: str, lo, hi, n: int):
        idx = hi[:, None] - 1 - torch.arange(n, device=self.device)[None, :]
        mask = idx >= lo[:, None]
        return idx.clamp(min=0), mask

    def snapshot_pointers(self, stream: str, t: int):
        lo, hi = self.streams[stream]["index"].pointers(np.arange(self.n_users), np.full(self.n_users, t))
        return torch.as_tensor(lo, device=self.device), torch.as_tensor(hi, device=self.device)

    def sample_hard(self, u, k: int, kind: str):
        """k exposed-not-clicked items per user; users without any get uniform items."""
        items, start, cnt = self.hard_list[kind]
        r = torch.rand(u.numel(), k, device=self.device)
        idx = start[u][:, None] + (r * cnt[u][:, None]).long()
        out = items[idx.clamp(max=items.numel() - 1)]
        uni = torch.randint(0, self.n_items, out.shape, device=self.device)
        return torch.where(cnt[u][:, None] > 0, out, uni)


def _mlp(d_in: int, d_out: int, layers: int, hidden: int, dropout: float) -> nn.Sequential:
    mods, d = [], d_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
        d = hidden
    return nn.Sequential(*mods, nn.Linear(d, d_out))


class TwoTower(nn.Module):
    def __init__(self, cfg: dict, tt: TTData):
        super().__init__()
        self.cfg, d = cfg, cfg["dim"]
        self.n_items = tt.n_items
        self.item_id = nn.Embedding(tt.n_items, d)
        self.item_side = nn.ModuleList(nn.Embedding(c, d) for c in tt.item_card)
        self.item_mlp = _mlp(d, d, cfg["mlp_layers"], cfg["hidden"], cfg["dropout"]) if cfg["mlp_layers"] else nn.Identity()
        self.user_feat = nn.ModuleList(nn.Embedding(c, d) for c in tt.user_card)
        self.uid = nn.Embedding(tt.n_users, d) if cfg["use_uid"] else None
        self.fb = nn.Embedding(N_FB, d)
        self.fb_gate = nn.Parameter(torch.tensor([0.0, 0.0, 1.0, 1.0]))
        self.gap = nn.Embedding(N_GAP, d)
        self.cnt = nn.Embedding(N_CNT, d)
        self.pos_logit = nn.Parameter(torch.zeros(cfg["hist_len"]))
        self.attn_q = nn.Linear(d, d)
        self.interest_q = nn.Parameter(torch.randn(cfg["n_interest"], d) * 0.05)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, cfg["dropout"], batch_first=True, norm_first=True),
                                        cfg["tf_layers"], enable_nested_tensor=False) if cfg["pool"] == "tf" else None
        n_in = 2 + int(cfg["use_user_feats"]) + int(cfg["use_uid"])
        self.user_mlp = _mlp(n_in * d, d, cfg["mlp_layers"], cfg["hidden"], cfg["dropout"])
        self.bias = nn.Parameter(torch.tensor(-2.0))
        self.item_stat = nn.ModuleList(nn.Embedding(c, d) for c in tt.stat_card) if cfg["item_stats"] else None
        self.item_b = nn.Embedding(tt.n_items, 1) if cfg["item_bias"] else None
        self.stat_b = nn.ModuleList(nn.Embedding(c, 1) for c in tt.stat_card) if cfg["item_bias"] and cfg["item_stats"] else None
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.05)
        if self.item_b is not None:
            nn.init.zeros_(self.item_b.weight)
        self.register_buffer("cold", torch.zeros(tt.n_items, dtype=torch.bool), persistent=False)
        if cfg["cold_id_min"] > 0:
            self.cold = tt.item_clicks < cfg["cold_id_min"]

    def items(self, tt: TTData) -> torch.Tensor:
        """[n_items, dim], not normalised."""
        cfg = self.cfg
        out = 0.0
        if cfg["item_side"]:
            side = sum(e(tt.item_cat[:, k]) for k, e in enumerate(self.item_side))
            if self.item_stat is not None:
                side = side + sum(e(tt.item_stat[:, k]) for k, e in enumerate(self.item_stat))
            out = self.item_mlp(side)
        if cfg["item_id"]:
            e = self.item_id.weight
            if self.training and cfg["id_dropout"] > 0:
                e = e * (torch.rand(self.n_items, 1, device=e.device) >= cfg["id_dropout"])
            elif not self.training and cfg["cold_id_min"] > 0:
                e = e * (~self.cold)[:, None]
            out = out + e
        return out

    def item_logit_bias(self, tt: TTData) -> torch.Tensor:
        """[n_items] additive bias in logit units (zeros when disabled): per-id scalar plus scalars of the stat buckets."""
        if self.item_b is None:
            return torch.zeros(self.n_items, device=tt.device)
        b = self.item_b.weight.squeeze(1)
        if self.training and self.cfg["id_dropout"] > 0:
            b = b * (torch.rand(self.n_items, device=b.device) >= self.cfg["id_dropout"])
        if self.stat_b is not None:
            b = b + sum(e(tt.item_stat[:, k]).squeeze(1) for k, e in enumerate(self.stat_b))
        return b

    def users(self, tt: TTData, u, lo, hi, t_ref, v) -> torch.Tensor:
        """[B, dim], not normalised. History = the user's `hist_len` most recent events strictly before t_ref."""
        cfg = self.cfg
        s = tt.streams[cfg["hist"]]
        idx, mask = tt.history(cfg["hist"], lo, hi, cfg["hist_len"])
        fb = s["fb"][idx]
        h = v[s["item"][idx]] * self.fb_gate[fb][..., None] + self.fb(fb)
        if cfg["use_gap"]:
            gap_h = (t_ref[:, None] - s["time"][idx]).clamp(min=0).float() / 3.6e6
            h = h + self.gap(torch.log2(gap_h + 1.0).long().clamp(max=N_GAP - 1))
        feat = sum(e(tt.user_cat[u, k]) for k, e in enumerate(self.user_feat))
        if self.tf is not None:  # self-attention over the history before pooling; empty histories keep one dummy slot
            keep = mask.clone()
            keep[:, 0] |= ~mask.any(1)
            h = self.tf(h, src_key_padding_mask=~keep).nan_to_num(0.0)
        if cfg["n_interest"] > 1:  # K attention poolings with learned queries -> K user vectors
            a = (h @ self.interest_q.T).masked_fill(~mask[..., None], losses.NEG_INF)
            w = torch.softmax(a, 1).nan_to_num(0.0)
            pooled = torch.einsum("blk,bld->bkd", w, h)
            n_hist = (hi - lo).clamp(min=0).float()
            parts = [self.cnt(torch.log2(n_hist + 1.0).long().clamp(max=N_CNT - 1))]
            if cfg["use_user_feats"]:
                parts.append(feat)
            if cfg["use_uid"]:
                parts.append(self.uid(u))
            rest = torch.cat(parts, 1)[:, None, :].expand(-1, cfg["n_interest"], -1)
            return self.user_mlp(torch.cat([pooled, rest], 2))
        if cfg["pool"] in ("mean", "tf"):
            w = mask.float()
        elif cfg["pool"] == "pos":
            w = torch.softmax(self.pos_logit[None, :].masked_fill(~mask, losses.NEG_INF), 1).nan_to_num(0.0)
        else:  # attention with the user-feature vector as query
            a = (h @ self.attn_q(feat)[:, :, None]).squeeze(2) / math.sqrt(cfg["dim"])
            w = torch.softmax(a.masked_fill(~mask, losses.NEG_INF), 1).nan_to_num(0.0)
        pooled = (h * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-6)
        n_hist = (hi - lo).clamp(min=0).float()
        parts = [pooled, self.cnt(torch.log2(n_hist + 1.0).long().clamp(max=N_CNT - 1))]
        if cfg["use_user_feats"]:
            parts.append(feat)
        if cfg["use_uid"]:
            parts.append(self.uid(u))
        return self.user_mlp(torch.cat(parts, 1))


def batch_loss(model: TwoTower, tt: TTData, rows: torch.Tensor) -> torch.Tensor:
    cfg = model.cfg
    u, i, t, y, lv = (tt.rows[k][rows] for k in ("u", "i", "t", "y", "lv"))
    lo, hi = (p[rows] for p in tt.ptr[cfg["hist"]])
    v_raw = model.items(tt)
    v = F.normalize(v_raw, dim=1)
    uv = F.normalize(model.users(tt, u, lo, hi, t, v_raw), dim=-1)  # [B, d], or [B, K, d] with multi-interest
    if uv.dim() == 3 and cfg["loss"] != "softmax_full":
        raise ValueError("multi-interest is only wired for softmax_full")
    w = 1.0 + (cfg["lv_weight"] - 1.0) * lv.float()
    tau, kind = cfg["tau"], cfg["loss"]
    ib = model.item_logit_bias(tt)

    if kind == "softmax_full":
        hard = tt.hard_mask[cfg["hard"]][u] if cfg["hard_alpha"] != 1.0 else None
        prior = ib + cfg["prior_beta"] * tt.log_expo if (cfg["prior_beta"] or cfg["item_bias"]) else None
        loss = losses.full_softmax_loss(uv, v, i, tau, tt.pos_mask[u] if cfg["mask_fn"] else None, hard, cfg["hard_alpha"], prior)
    elif kind == "softmax_inbatch":
        fn = tt.pos_mask[u][:, i] if cfg["mask_fn"] else None
        lq = (tt.logq if cfg["logq_kind"] == "click" else tt.logq_expo)[i] if cfg["logq"] else torch.zeros_like(ib[i])
        loss = losses.inbatch_softmax_loss(uv, v[i], i, tau, lq - ib[i], fn)
    else:
        k = cfg["n_neg"]
        k_hard = int(round(k * cfg["neg_hard"]))
        k_in = int(round(k * cfg["neg_inbatch"]))
        neg = [torch.randint(0, tt.n_items, (u.numel(), k - k_hard - k_in), device=u.device)]
        if k_hard:
            neg.append(tt.sample_hard(u, k_hard, cfg["hard"]))
        if k_in:
            neg.append(i[torch.randint(0, u.numel(), (u.numel(), k_in), device=u.device)])
        neg = torch.cat(neg, 1)
        ok = ~tt.pos_mask[u[:, None], neg] if cfg["mask_fn"] else torch.ones_like(neg, dtype=torch.bool)
        s_pos = (uv * v[i]).sum(1) + tau * ib[i]
        s_neg = (uv[:, None, :] * v[neg]).sum(2) + tau * ib[neg]
        if kind == "bpr":
            loss = losses.bpr_loss(s_pos, s_neg, tau, ok)
        elif kind == "hinge":
            loss = losses.hinge_loss(s_pos, s_neg, cfg["margin"], ok)
        elif kind == "bce":
            lp = losses.bce_loss(s_pos / tau + model.bias, y.float())
            ln = losses.bce_loss(s_neg / tau + model.bias, torch.zeros_like(s_neg)) * ok
            loss = lp + ln.sum(1) * y.float()  # sampled negatives only accompany positive rows
            if k == 0:
                loss = lp
        else:
            raise ValueError(kind)
    return (loss * w).sum() / w.sum()


@torch.no_grad()
def scorer(model: TwoTower, tt: TTData, t: int):
    """score_fn for Evaluator.topk at snapshot time t."""
    model.eval()
    v_raw = model.items(tt)
    v = F.normalize(v_raw, dim=1)
    lo, hi = tt.snapshot_pointers(model.cfg["hist"], t)
    tt_ref = torch.full((tt.n_users,), t, device=tt.device)

    prior = model.cfg["tau"] * (model.cfg["prior_infer"] * model.cfg["prior_beta"] * tt.log_expo + model.item_logit_bias(tt))

    def score(u):
        s = F.normalize(model.users(tt, u, lo[u], hi[u], tt_ref[u], v_raw), dim=-1) @ v.T
        return (s.max(1).values if s.dim() == 3 else s) + prior
    return score


def train(cfg: dict, tt: TTData, ev: Evaluator, log=print):
    """Train with early stopping on the valid snapshot. Returns (model with best weights, best metrics, history)."""
    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = TwoTower(cfg, tt).to(tt.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    rows_all = tt.pos_rows if cfg["rows"] == "pos" else torch.arange(tt.rows["u"].numel(), device=tt.device)
    key, best, best_state, bad, hist = cfg["select_on"], None, None, 0, []
    steps = cfg["epochs"] * math.ceil(rows_all.numel() / cfg["batch"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=cfg["lr"] * 0.05) if cfg["sched"] == "cosine" else None
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        perm = rows_all[torch.randperm(rows_all.numel(), device=tt.device)]
        tot, n = 0.0, 0
        for b in range(0, perm.numel(), cfg["batch"]):
            loss = batch_loss(model, tt, perm[b:b + cfg["batch"]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            tot, n = tot + loss.item(), n + 1
        if epoch % cfg["eval_every"] and epoch != cfg["epochs"]:
            continue
        m = ev.evaluate(ev.rank(scorer(model, tt, ev.t)))
        m.update(epoch=epoch, train_loss=tot / n, seconds=time.time() - t0)
        hist.append(m)
        log(f"ep {epoch:2d} loss {tot / n:.4f} rand GAUC {m['rand/gauc']:.4f} R@100 {m['rand/recall@100']:.4f} std R@100 {m['std/recall@100']:.4f} "
            f"rand R@500 {m['rand/recall@500']:.4f} cov {m['coverage@100']:.3f} ({time.time() - t0:.0f}s)")
        if best is None or m[key] > best[key]:
            best, best_state, bad = m, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best, hist
