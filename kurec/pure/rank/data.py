"""Ranking samples for KuaiRand-Pure, all on the GPU.

A sample is one exposure (u, i, t). Its features are user / item attribute codes, the tab, and counters over the
standard-exposure events strictly before t: per user, per item and per (user, tag). Counters are looked up with a binary
search over (entity, time)-sorted streams, so the same code serves stored rows (features at the row's own time) and
snapshot pairs (features frozen at T). Random-exposure events never enter a counter or the history
(docs/RECALL_RESULTS.zh-CN.md §7): no such event exists before the valid window, so they would be a train / test shift.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import torch

TIME_BITS = 42  # time_ms < 2**41 until 2039
DAY_MS = 86400 * 1000
HOUR_MS = 3600 * 1000
LABELS = ("is_click", "long_view", "is_like")
N_TAB = 15
# row sets: (split, is_rand, tab filter). Evaluation keeps tab 1 only: 99% of random exposures are there, and across
# tabs the click rate ranges from 0.09 to 0.62, which a tab feature alone would be rewarded for.
SETS = {"train": (0, 0, None), "valid_std": (1, 0, 1), "valid_rand": (1, 1, 1), "test_std": (2, 0, 1), "test_rand": (2, 1, 1)}
PRIOR_N = 10.0

# (name, cardinality) of every counter field, in column order; STAT_GROUPS slices them into feature groups
STAT_FIELDS = [
    ("u_n", 16), ("u_ctr", 21), ("u_lvr", 21), ("u_n1d", 12), ("u_gap", 15),
    ("i_n", 18), ("i_ctr", 21), ("i_lvr", 21), ("i_liker", 21), ("i_n1d", 16), ("i_ctr1d", 21), ("i_age", 15),
    ("ut_n", 12), ("ut_ctr", 21), ("ut_lvr", 21),
    # rt: the user's short-term state. Rates over the last 10 / 50 exposures, exposures in the last hour, time since the last click
    ("u_ctr10", 21), ("u_ctr50", 21), ("u_lvr10", 21), ("u_n1h", 8), ("u_cgap", 15),
    # tab1: item and user counters over tab-1 exposures only (the evaluation domain)
    ("i1_n", 18), ("i1_ctr", 21), ("i1_lvr", 21), ("u1_n", 16), ("u1_ctr", 21), ("u1_lvr", 21),
    ("hour", 24),
    # cf: ItemCF similarity of the candidate to the user's click history (sum, max, mean), similarities as of the day's start
    ("cf_sum", 31), ("cf_max", 31), ("cf_mean", 31),
    # tt: rank code of the candidate in the two-tower scores of the latest snapshot before the sample (cascade.py)
    ("tt_rank", 33),
]
STAT_GROUPS = {"ustat": slice(0, 5), "istat": slice(5, 12), "utag": slice(12, 15), "rt": slice(15, 20), "tab1": slice(20, 26),
               "ctx": slice(26, 27), "cf": slice(27, 30), "tt": slice(30, 31)}
CF_BINS = 30
CF_HIST = 50
N_GAP = 15  # codes of log2(hours since the event)
N_STALE = 9  # code 0 = features at the sample's own time, k = features k - 1 to k days old (capped)
PLAY_EDGES = (0.05, 0.15, 0.3, 0.6, 0.9, 1.2, 2.0)  # bins of play time / duration of a sequence event
N_PLAY = len(PLAY_EDGES) + 3  # 0 = not played, 1.. = ratio bins, last = unknown duration


def count_code(n: torch.Tensor, cap: int) -> torch.Tensor:
    """floor(log2(n + 1)), clipped to cap - 1."""
    return torch.log2(n.float() + 1.0).long().clamp(max=cap - 1)


def rate_code(c: torch.Tensor, n: torch.Tensor, p0: float, a: float = PRIOR_N, top: float = 1.0, bins: int = 20) -> torch.Tensor:
    """Bin of the smoothed rate (c + a * p0) / (n + a) over [0, top]: bins + 1 codes."""
    r = (c.float() + a * p0) / (n.float() + a).clamp(min=1e-9)
    return (r / top * bins).long().clamp(0, bins)


def play_code(play_ms: np.ndarray, duration_ms: np.ndarray) -> np.ndarray:
    """Code of how much of the video an exposure played: 0 = nothing, then the bin of play time / duration, and
    N_PLAY - 1 when the duration is unknown."""
    play, dur = np.asarray(play_ms, dtype=np.float64), np.asarray(duration_ms, dtype=np.float64)
    code = 1 + np.searchsorted(np.asarray(PLAY_EDGES), play / np.maximum(dur, 1.0), side="right")
    return np.where(dur <= 0, N_PLAY - 1, np.where(play <= 0, 0, code)).astype(np.int64)


def gap_code(ms: torch.Tensor, n: int) -> torch.Tensor:
    """floor(log2(hours + 1)) clipped to n - 1; code n when there is no earlier event (ms < 0)."""
    code = torch.log2(ms.clamp(min=0).float() / HOUR_MS + 1.0).long().clamp(max=n - 1)
    return torch.where(ms < 0, torch.full_like(code, n), code)


class Stream:
    """Events sorted by (entity, time) with prefix sums; window(e, t) = that entity's events strictly before t."""

    def __init__(self, entity, time, sums: dict[str, np.ndarray], n_entities: int, device: str):
        entity, time = np.asarray(entity, dtype=np.int64), np.asarray(time, dtype=np.int64)
        order = np.lexsort((time, entity))
        self.order = order  # payload columns of the events are stored in this order
        e, t = entity[order], time[order]
        self.key = torch.as_tensor((e << TIME_BITS) | t, device=device)
        self.time = torch.as_tensor(t, device=device)
        self.start = torch.as_tensor(np.searchsorted(e, np.arange(n_entities + 1)), device=device)
        self.cs = {k: torch.as_tensor(np.concatenate([[0], np.cumsum(np.asarray(v)[order].astype(np.int64))]), device=device)
                   for k, v in sums.items()}

    def window(self, e, t, since=None):
        """[lo, hi) of events with since <= time < t (since = None: from the entity's first event)."""
        hi = torch.searchsorted(self.key, (e << TIME_BITS) | t)
        lo = self.start[e]
        if since is not None:
            lo = torch.maximum(lo, torch.searchsorted(self.key, (e << TIME_BITS) | since.clamp(min=0)))
        return lo, hi

    def last(self, e, t, n: int):
        """([B, n] positions of the entity's n most recent events before t, most recent first; validity mask)."""
        lo, hi = self.window(e, t)
        idx = hi[:, None] - 1 - torch.arange(n, device=hi.device)[None, :]
        return idx.clamp(min=0), idx >= lo[:, None]

    def sums(self, lo, hi) -> dict[str, torch.Tensor]:
        return {k: cs[hi] - cs[lo] for k, cs in self.cs.items()}

    def last_gap(self, e, t):
        """t - time of the entity's last event before t; -1 when there is none."""
        lo, hi = self.window(e, t)
        return torch.where(hi > lo, t - self.time[(hi - 1).clamp(min=0)], torch.full_like(t, -1))

    def first_age(self, e, t):
        """t - time of the entity's first event, when that event is before t; else -1."""
        lo, hi = self.window(e, t)
        return torch.where(hi > lo, t - self.time[lo.clamp(max=self.time.numel() - 1)], torch.full_like(t, -1))


class RankData:
    def __init__(self, ev: pl.DataFrame, user_cat: np.ndarray, item_cat: np.ndarray, item_tag: np.ndarray,
                 n_users: int, n_items: int, device: str = "cuda", anchor: int = 0, cf: bool = False,
                 tt: tuple | None = None):
        """anchor: a day boundary in ms (days and hours are counted from it). cf: build the per-day ItemCF similarities
        behind the "cf" fields (n_days * n_items^2 half floats on the device); without it those fields are all zero."""
        self.device, self.n_users, self.n_items, self.anchor = device, n_users, n_items, anchor
        # tt = (snapshot times [K] ascending, rank codes [K, n_users, n_items] uint8): the "tt" field; without it the
        # field is the "no snapshot" code everywhere
        self.tt_times = self.tt_codes = None
        self.neg_times = self.neg_cands = None  # set_candidates(): retrieval candidates to draw negatives from
        if tt is not None:
            self.tt_times = torch.as_tensor(np.asarray(tt[0], dtype=np.int64), device=device)
            self.tt_codes = torch.as_tensor(np.asarray(tt[1]), device=device)
        self.user_cat = torch.as_tensor(np.asarray(user_cat, dtype=np.int64), device=device)
        self.item_cat = torch.as_tensor(np.asarray(item_cat, dtype=np.int64), device=device)
        self.user_card = (self.user_cat.max(0).values + 1).tolist()
        self.item_card = (self.item_cat.max(0).values + 1).tolist()
        self.item_tag = torch.as_tensor(np.asarray(item_tag, dtype=np.int64), device=device)
        self.n_tag = int(self.item_tag.max()) + 1
        self.stat_card = [c for _, c in STAT_FIELDS]

        std = ev.filter(pl.col("is_rand") == 0)
        u, i, tm = (std[c].to_numpy().astype(np.int64) for c in ("u", "i", "time_ms"))
        lab = {"click": std["is_click"].to_numpy(), "lv": std["long_view"].to_numpy(), "like": std["is_like"].to_numpy()}
        self.s_user = Stream(u, tm, lab, n_users, device)
        self.s_item = Stream(i, tm, lab, n_items, device)
        tag = np.asarray(item_tag, dtype=np.int64)[i]
        self.s_ut = Stream(u * self.n_tag + tag, tm, lab, n_users * self.n_tag, device)
        t1 = std["tab"].to_numpy() == 1
        lab1 = {k: v[t1] for k, v in lab.items()}
        self.s_user1 = Stream(u[t1], tm[t1], lab1, n_users, device)
        self.s_item1 = Stream(i[t1], tm[t1], lab1, n_items, device)
        # sequences for the attention parts: item and feedback code (0 no click, 1 click, 2 click + long view) per event
        fb = np.minimum(lab["click"].astype(np.int64) + lab["lv"].astype(np.int64) * lab["click"].astype(np.int64), 2)
        dev_t = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
        self.seq_src = {"expo": (self.s_user, dev_t(i[self.s_user.order]), dev_t(fb[self.s_user.order])),
                        "tag": (self.s_ut, dev_t(i[self.s_ut.order]), dev_t(fb[self.s_ut.order]))}
        # more about each event, for the sequence parts that ask for it: play-ratio code and the tab it was shown in
        more = lambda f: {"play": play_code(f["play_time_ms"].to_numpy(), f["duration_ms"].to_numpy()),  # noqa: E731
                          "tab": np.clip(f["tab"].to_numpy().astype(np.int64), 0, N_TAB - 1)}
        ext = more(std)
        self.seq_more = {name: {k: dev_t(v[s.order]) for k, v in ext.items()} for name, s in (("expo", self.s_user), ("tag", self.s_ut))}
        clk = std.filter(pl.col("is_click") == 1).sort(["u", "time_ms", "i"])
        self.s_hist = Stream(clk["u"].to_numpy(), clk["time_ms"].to_numpy(), {}, n_users, device)
        self.hist_item = torch.as_tensor(clk["i"].to_numpy().astype(np.int64), device=device)
        self.seq_src["click"] = (self.s_hist, self.hist_item, 1 + torch.as_tensor(clk["long_view"].to_numpy().astype(np.int64), device=device))
        self.seq_more["click"] = {k: dev_t(v[self.s_hist.order]) for k, v in more(clk).items()}

        tr = std.filter(pl.col("split") == 0)
        self.p0 = {k: float(tr[c].mean()) for k, c in (("click", "is_click"), ("lv", "long_view"), ("like", "is_like"))}
        self.cf_sim = self.cf_edges = None
        if cf:
            self._build_cf(clk, int(ev["time_ms"].max()))
            self._fit_cf_edges(tr)
        self.rows = {name: self._rows(ev, *spec) for name, spec in SETS.items()}

    def _day(self, t):
        return (t - self.anchor) // DAY_MS

    def _build_cf(self, clk: pl.DataFrame, t_max: int):
        """cf_sim[d] = ItemCF similarity (cosine with IUF) from the standard clicks strictly before day d starts."""
        from kurec.pure.recall.cf import itemcf_sim
        cu, ci = (torch.as_tensor(clk[c].to_numpy().astype(np.int64), device=self.device) for c in ("u", "i"))
        cd = self._day(torch.as_tensor(clk["time_ms"].to_numpy().astype(np.int64), device=self.device))
        self.cf_day0 = int(cd.min()) if cd.numel() else 0
        n_days = max(int(self._day(t_max)) - self.cf_day0 + 1, 1)
        # stored as uint8 of 255 * sqrt(sim / day maximum): a quarter of the float32 size
        self.cf_sim = torch.zeros(n_days, self.n_items, self.n_items, dtype=torch.uint8, device=self.device)
        self.cf_scale = torch.zeros(n_days, device=self.device)
        x = torch.zeros(self.n_users, self.n_items, device=self.device)
        for d in range(n_days):
            if d > 0 and bool((cd == self.cf_day0 + d - 1).any()):
                sim = itemcf_sim(x)
                self.cf_scale[d] = sim.max().clamp(min=1e-12)
                self.cf_sim[d] = (sim / self.cf_scale[d]).sqrt().mul_(255).round_().to(torch.uint8)
                del sim
            elif d > 0:
                self.cf_sim[d], self.cf_scale[d] = self.cf_sim[d - 1], self.cf_scale[d - 1]
            m = cd == self.cf_day0 + d
            x[cu[m], ci[m]] = 1.0
        del x
        if self.device != "cpu":
            torch.cuda.empty_cache()

    def cf_raw(self, u, i, t) -> torch.Tensor:
        """[B, 3]: sum, max and mean over the user's last CF_HIST clicks before t of sim(clicked item -> i)."""
        if self.cf_sim is None:
            return torch.zeros(u.numel(), 3, device=self.device)
        d = (self._day(t) - self.cf_day0).clamp(0, self.cf_sim.shape[0] - 1)
        items, mask = self.history(*self.s_hist.window(u, t), CF_HIST)
        v = (self.cf_sim[d[:, None], items, i[:, None]].float() / 255).square() * self.cf_scale[d][:, None] * mask
        return torch.stack([v.sum(1), v.max(1).values, v.sum(1) / mask.sum(1).clamp(min=1)], 1)

    def _fit_cf_edges(self, tr: pl.DataFrame, n: int = 200_000):
        """Quantile edges of the positive values, from train rows and from uniformly drawn items at the same times."""
        g = torch.Generator(device="cpu").manual_seed(0)
        pick = torch.randperm(tr.height, generator=g)[:n].numpy()
        u, i, t = (torch.as_tensor(tr[c].to_numpy().astype(np.int64)[pick], device=self.device) for c in ("u", "i", "time_ms"))
        rnd = torch.randint(0, self.n_items, (u.numel(),), generator=g).to(self.device)
        v = torch.cat([self.cf_raw(u, i, t), self.cf_raw(u, rnd, t)])
        q = torch.linspace(0, 1, CF_BINS + 1, device=self.device)[1:-1]
        self.cf_edges = [torch.quantile(c[c > 0], q) if bool((c > 0).any()) else torch.zeros(CF_BINS - 1, device=self.device)
                         for c in v.T]

    def set_candidates(self, times, lists) -> None:
        """Out-of-fold retrieval candidates for sampling negatives (train.negatives): times [K] ascending, the cuts
        inside the train window; lists [K, n_users, M] item ids, each user's first M items of the tower fitted on the
        events before that cut (kurec/pure/rank/cascade.py)."""
        self.neg_times = torch.as_tensor(np.asarray(times, dtype=np.int64), device=self.device)
        self.neg_cands = torch.as_tensor(lists).to(self.device)
        k, n, m = self.neg_cands.shape
        self.neg_member = torch.zeros(k, n, self.n_items, dtype=torch.bool, device=self.device)
        for c in range(k):  # one cut at a time: scatter wants int64 indices
            self.neg_member[c].scatter_(1, self.neg_cands[c].long(), True)

    def cand_offset(self, u, i, t, share: float) -> torch.Tensor:
        """[B] log of (density of drawing item i as a negative for (u, t)) / (uniform density), when a share `share`
        of the negatives comes from the user's candidate list of the latest cut at or before t and the rest is
        uniform: log((1 - share) + share * n_items / M * [i in the list]); 0 for rows before the first cut.
        Subtracted from the exposure logit in training, it keeps that logit an estimate of the log ratio to the
        uniform density (the logQ correction of sampled softmax), so only where the negatives fall changes."""
        cut = torch.searchsorted(self.neg_times, t, right=True) - 1
        inside = self.neg_member[cut.clamp(min=0), u, i].float()
        w = (1.0 - share) + share * self.n_items / self.neg_cands.shape[2] * inside
        return torch.where(cut >= 0, torch.log(w.clamp(min=1e-12)), torch.zeros_like(w))

    def tt_code(self, u, i, t) -> torch.Tensor:
        """[B, 1]: the candidate's rank code at the latest snapshot at or before t (N_RANK when there is none)."""
        from kurec.pure.rank.cascade import N_RANK
        if self.tt_codes is None:
            return torch.full((u.numel(), 1), N_RANK, dtype=torch.long, device=self.device)
        k = torch.searchsorted(self.tt_times, t, right=True) - 1
        code = self.tt_codes[k.clamp(min=0), u, i].long()
        return torch.where(k >= 0, code, torch.full_like(code, N_RANK))[:, None]

    def cf_codes(self, u, i, t) -> torch.Tensor:
        """[B, 3] codes: 0 = no similarity, 1..CF_BINS = quantile bin of the positive value."""
        v = self.cf_raw(u, i, t)
        if self.cf_edges is None:
            return torch.zeros_like(v, dtype=torch.long)
        cols = [torch.where(v[:, k] > 0, 1 + torch.bucketize(v[:, k].contiguous(), self.cf_edges[k]), 0) for k in range(3)]
        return torch.stack(cols, 1)

    @classmethod
    def from_pure(cls, data, device: str = "cuda", cf: bool = False, tt_dir=None) -> "RankData":
        """From kurec.pure.evaluate.PureData: attribute tables coded as in the two-tower (numeric columns in 16 quantile bins)."""
        from kurec.pure.recall.two_tower import ITEM_NUM, USER_NUM, _codes, _table
        d = data.dir
        vindex = pl.read_parquet(d / "video_index.parquet")
        video = pl.read_parquet(d / "video.parquet").with_columns(pl.col("upload_dt").cast(pl.Int32))
        user_cat = _table(pl.read_parquet(d / "user.parquet"), pl.read_parquet(d / "user_index.parquet"), "user_id", "u", USER_NUM, [])
        item_cat = _table(video, vindex, "video_id", "i", ITEM_NUM, [])
        tag = _codes(vindex.join(video, on="video_id", how="left").sort("i")["tag_first"].cast(pl.Int64, strict=False))
        from kurec.pure.data import T_VALID
        return cls(data.ev, user_cat, item_cat, tag, data.n_users, data.n_items, device, anchor=T_VALID, cf=cf,
                   tt=None if tt_dir is None else (np.load(tt_dir / "times.npy"), np.load(tt_dir / "codes.npy")))

    def _rows(self, ev: pl.DataFrame, split: int, is_rand: int, tab: int | None) -> dict:
        f = ev.filter((pl.col("split") == split) & (pl.col("is_rand") == is_rand))
        if tab is not None:
            f = f.filter(pl.col("tab") == tab)
        f = f.sort(["u", "time_ms", "i"])
        dev = self.device
        r = {k: torch.as_tensor(f[c].to_numpy().astype(np.int64), device=dev) for k, c in (("u", "u"), ("i", "i"), ("t", "time_ms"))}
        r["tab"] = torch.as_tensor(f["tab"].to_numpy().astype(np.int64), device=dev).clamp(0, N_TAB - 1)
        r["y"] = torch.as_tensor(np.stack([f[c].to_numpy() for c in LABELS], 1).astype(np.float32), device=dev)
        n = r["u"].numel()
        stats = torch.empty(n, len(STAT_FIELDS), dtype=torch.int16, device=dev)
        for a in range(0, n, 1 << 18):
            sl = slice(a, a + (1 << 18))
            stats[sl] = self.stats(r["u"][sl], r["i"][sl], r["t"][sl]).to(torch.int16)
        r["stats"] = stats
        r["lo"], r["hi"] = self.s_hist.window(r["u"], r["t"]) if n else (r["u"], r["u"])
        return r

    def raw(self, u, i, t) -> dict[str, torch.Tensor]:
        """Counters over standard exposures strictly before t (gaps and ages in ms, -1 = no earlier event)."""
        out = {}
        day = t - DAY_MS
        s = self.s_user
        lo, hi = s.window(u, t)
        a = s.sums(lo, hi)
        out.update(u_n=hi - lo, u_click=a["click"], u_lv=a["lv"])
        lo1, _ = s.window(u, t, day)
        out["u_n1d"] = hi - lo1
        out["u_gap"] = s.last_gap(u, t)
        s = self.s_item
        lo, hi = s.window(i, t)
        a = s.sums(lo, hi)
        out.update(i_n=hi - lo, i_click=a["click"], i_lv=a["lv"], i_like=a["like"])
        lo1, _ = s.window(i, t, day)
        out.update(i_n1d=hi - lo1, i_click1d=s.cs["click"][hi] - s.cs["click"][lo1])
        out["i_age"] = s.first_age(i, t)
        s = self.s_ut
        lo, hi = s.window(u * self.n_tag + self.item_tag[i], t)
        a = s.sums(lo, hi)
        out.update(ut_n=hi - lo, ut_click=a["click"], ut_lv=a["lv"])
        s = self.s_user
        lo, hi = s.window(u, t)
        for k in (10, 50):  # the last k exposures
            a = s.sums(torch.maximum(lo, hi - k), hi)
            out.update({f"u_n{k}": (hi - lo).clamp(max=k), f"u_click{k}": a["click"], f"u_lv{k}": a["lv"]})
        out["u_n1h"] = hi - s.window(u, t, t - HOUR_MS)[0]
        out["u_cgap"] = self.s_hist.last_gap(u, t)
        for name, s, e in (("i1", self.s_item1, i), ("u1", self.s_user1, u)):
            lo, hi = s.window(e, t)
            a = s.sums(lo, hi)
            out.update({f"{name}_n": hi - lo, f"{name}_click": a["click"], f"{name}_lv": a["lv"]})
        out["hour"] = ((t - self.anchor) // HOUR_MS) % 24
        return out

    def stats(self, u, i, t) -> torch.Tensor:
        """[B, len(STAT_FIELDS)] codes, columns in STAT_FIELDS order."""
        r, p = self.raw(u, i, t), self.p0
        card = dict(STAT_FIELDS)
        cols = [
            count_code(r["u_n"], card["u_n"]), rate_code(r["u_click"], r["u_n"], p["click"]), rate_code(r["u_lv"], r["u_n"], p["lv"]),
            count_code(r["u_n1d"], card["u_n1d"]), gap_code(r["u_gap"], card["u_gap"] - 1),
            count_code(r["i_n"], card["i_n"]), rate_code(r["i_click"], r["i_n"], p["click"]), rate_code(r["i_lv"], r["i_n"], p["lv"]),
            rate_code(r["i_like"], r["i_n"], p["like"], top=0.1), count_code(r["i_n1d"], card["i_n1d"]),
            rate_code(r["i_click1d"], r["i_n1d"], p["click"]), gap_code(r["i_age"], card["i_age"] - 1),
            count_code(r["ut_n"], card["ut_n"]), rate_code(r["ut_click"], r["ut_n"], p["click"]), rate_code(r["ut_lv"], r["ut_n"], p["lv"]),
            rate_code(r["u_click10"], r["u_n10"], p["click"]), rate_code(r["u_click50"], r["u_n50"], p["click"]),
            rate_code(r["u_lv10"], r["u_n10"], p["lv"]), count_code(r["u_n1h"], card["u_n1h"]), gap_code(r["u_cgap"], card["u_cgap"] - 1),
            count_code(r["i1_n"], card["i1_n"]), rate_code(r["i1_click"], r["i1_n"], p["click"]), rate_code(r["i1_lv"], r["i1_n"], p["lv"]),
            count_code(r["u1_n"], card["u1_n"]), rate_code(r["u1_click"], r["u1_n"], p["click"]), rate_code(r["u1_lv"], r["u1_n"], p["lv"]),
            r["hour"],
        ]
        return torch.cat([torch.stack(cols, 1), self.cf_codes(u, i, t), self.tt_code(u, i, t)], 1)

    def history(self, lo, hi, n: int):
        """([B, n] item ids of the n most recent clicks, most recent first; validity mask). Gathered per batch."""
        idx = hi[:, None] - 1 - torch.arange(n, device=self.device)[None, :]
        mask = idx >= lo[:, None]
        if self.hist_item.numel() == 0:
            return torch.zeros_like(idx), torch.zeros_like(mask)
        return self.hist_item[idx.clamp(min=0)], mask

    def seq_events(self, name: str, b: dict, n: int) -> dict:
        """The n most recent events before b["t"] of one sequence, most recent first, each entry [B, n]: "items", "fb"
        (feedback codes), "gap" (codes of the time to the sample), "mask", and "play" / "tab" (play-ratio code and tab
        of the event). name: "click" (the user's clicks), "expo" (all the user's standard exposures), "tag" (the
        user's exposures of items sharing the candidate's tag: the hard search of SIM)."""
        s, item, fb = self.seq_src[name]
        e = b["u"] * self.n_tag + self.item_tag[b["i"]] if name == "tag" else b["u"]
        if item.numel() == 0:
            z = torch.zeros(e.numel(), n, dtype=torch.long, device=self.device)
            return {"items": z, "fb": z, "gap": z, "mask": z.bool(), "play": z, "tab": z}
        idx, mask = s.last(e, b["t"], n)
        gap = gap_code(b["t"][:, None] - s.time[idx], N_GAP - 1)
        return {"items": item[idx], "fb": fb[idx], "gap": gap, "mask": mask, **{k: v[idx] for k, v in self.seq_more[name].items()}}

    def seq(self, name: str, b: dict, n: int):
        """(items, feedback codes, gap codes, mask) of seq_events."""
        e = self.seq_events(name, b, n)
        return e["items"], e["fb"], e["gap"], e["mask"]

    def batch(self, rows: dict, idx) -> dict:
        return {"u": rows["u"][idx], "i": rows["i"][idx], "tab": rows["tab"][idx], "stats": rows["stats"][idx].long(),
                "lo": rows["lo"][idx], "hi": rows["hi"][idx], "t": rows["t"][idx], "stale": torch.zeros_like(idx)}

    def pairs(self, u, i, t, tab=1, stale=0) -> dict:
        """Features of (u, i) pairs at time t. t and tab are scalars for a snapshot (there is no request, so the tab is
        fixed) or one value per pair (sampled negatives take them from an exposure row). stale: the staleness code of
        the features (0 = t is the sample's own time), scalar or per pair."""
        tt = t if torch.is_tensor(t) else torch.full_like(u, t)
        tb = tab if torch.is_tensor(tab) else torch.full_like(u, tab)
        st = stale if torch.is_tensor(stale) else torch.full_like(u, stale)
        lo, hi = self.s_hist.window(u, tt)
        return {"u": u, "i": i, "tab": tb, "stats": self.stats(u, i, tt), "lo": lo, "hi": hi, "t": tt, "stale": st}

    def stale_pairs(self, u, i, t, tab, prob: float, days: float) -> dict:
        """pairs() with the features of a random share `prob` of the samples taken up to `days` days before t: at a
        snapshot the features are frozen at T while the labels come from the days after it."""
        old = torch.rand(u.numel(), device=self.device) < prob
        delta = (torch.rand(u.numel(), device=self.device) * days * DAY_MS).long()
        code = torch.where(old, (1 + delta // DAY_MS).clamp(max=N_STALE - 1), torch.zeros_like(delta))
        return self.pairs(u, i, torch.where(old, t - delta, t), tab, code)
