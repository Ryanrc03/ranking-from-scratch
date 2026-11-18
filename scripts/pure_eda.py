"""EDA gates G1-G7 for KuaiRand-Pure (docs/FUNNEL_PURE.zh-CN.md §11). Usage: python scripts/pure_eda.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import polars as pl

from kurec.pure.data import PURE_DIR

pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_cols(20)
ev = pl.read_parquet(PURE_DIR / "events.parquet")
video = pl.read_parquet(PURE_DIR / "video.parquet")
SP = {0: "train", 1: "valid", 2: "test"}


def q(s, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)):
    return {f"p{int(p * 100)}": float(np.quantile(s, p)) for p in qs} | {"mean": float(np.mean(s)), "max": float(np.max(s))}


print("== rows / rates by split x is_rand")
print(ev.group_by("split", "is_rand").agg(
    n=pl.len(), users=pl.col("u").n_unique(), videos=pl.col("i").n_unique(),
    click=pl.col("is_click").mean(), long_view=pl.col("long_view").mean(), like=pl.col("is_like").mean(),
    hate=pl.col("is_hate").mean(), clicks=pl.col("is_click").sum(),
).sort("split", "is_rand"))

print("== G5 date mismatch / duplicates")
print("date != bj_date rows:", int((ev["date"] != ev["bj_date"]).sum()))
print(ev.filter(pl.col("date") != pl.col("bj_date")).group_by("date", "bj_date").len().sort("len", descending=True).head(8))
print("time range bj_date:", ev["bj_date"].min(), ev["bj_date"].max())
print("(u, i, time) dup with differing labels:", ev.height - ev.select("u", "i", "time_ms").unique().height)

print("== rows per bj_date x is_rand")
print(ev.group_by("bj_date").agg(std=(pl.col("is_rand") == 0).sum(), rand=(pl.col("is_rand") == 1).sum()).sort("bj_date"))

print("== G6 tab distribution")
print(ev.group_by("is_rand", "tab").agg(n=pl.len(), click=pl.col("is_click").mean()).sort("is_rand", "n", descending=[False, True]).head(24))

tr = ev.filter(pl.col("split") == 0)
print("== G1 per-user train exposures / clicks")
pu = tr.group_by("u").agg(n=pl.len(), c=pl.col("is_click").sum())
print("users with train rows:", pu.height, "of", ev["u"].n_unique(), "| with >=1 train click:", int((pu["c"] > 0).sum()))
print("exposures:", q(pu["n"].to_numpy()))
print("clicks   :", q(pu["c"].to_numpy()))
pi = tr.group_by("i").agg(n=pl.len(), c=pl.col("is_click").sum())
print("== G7 per-video train exposures / clicks; videos with train rows:", pi.height, "| >=1 click:", int((pi["c"] > 0).sum()))
print("exposures:", q(pi["n"].to_numpy()))
print("clicks   :", q(pi["c"].to_numpy()))
c = np.sort(pi["c"].to_numpy())[::-1]
print("share of train clicks in top 1% / 10% videos:", c[: len(c) // 100].sum() / c.sum(), c[: len(c) // 10].sum() / c.sum())
print("unique (u,i) train click pairs:", tr.filter(pl.col("is_click") == 1).select("u", "i").unique().height)

print("== G2 random exposure uniformity per video")
for s in (1, 2):
    r = ev.filter((pl.col("split") == s) & (pl.col("is_rand") == 1)).group_by("i").len()
    x = np.zeros(ev["i"].max() + 1)
    x[r["i"].to_numpy()] = r["len"].to_numpy()
    print(SP[s], "videos hit:", int((x > 0).sum()), q(x), "cv:", float(x.std() / x.mean()))
rd = ev.filter(pl.col("is_rand") == 1).group_by("bj_date").agg(videos=pl.col("i").n_unique(), n=pl.len()).sort("bj_date")
print(rd)
ru = ev.filter(pl.col("is_rand") == 1).group_by("split", "u").len()
for s in (1, 2):
    print(SP[s], "random exposures per user:", q(ru.filter(pl.col("split") == s)["len"].to_numpy()))

print("== G3 repeat exposure: positives in window whose (u,i) was exposed before the snapshot")
for s in (1, 2):
    before = ev.filter(pl.col("split") < s).select("u", "i").unique().with_columns(seen=pl.lit(1))
    before_click = ev.filter((pl.col("split") < s) & (pl.col("is_click") == 1)).select("u", "i").unique().with_columns(clicked=pl.lit(1))
    for r in (0, 1):
        w = ev.filter((pl.col("split") == s) & (pl.col("is_rand") == r)).select("u", "i", "is_click").unique()
        w = w.join(before, on=["u", "i"], how="left").join(before_click, on=["u", "i"], how="left")
        pos = w.filter(pl.col("is_click") == 1)
        print(SP[s], "rand" if r else "std ", "exposures seen-before:", round(w["seen"].fill_null(0).mean(), 4),
              "| positives seen-before:", round(pos["seen"].fill_null(0).mean(), 4),
              "| positives clicked-before:", round(pos["clicked"].fill_null(0).mean(), 4), "| n_pos:", pos.height)

print("== CF ceiling: window positives whose video has >=k train clicks; users with train clicks")
vc = pi.select("i", "c")
uc = pu.select("u", pl.col("c").alias("uc"))
for s in (1, 2):
    for r in (0, 1):
        pos = ev.filter((pl.col("split") == s) & (pl.col("is_rand") == r) & (pl.col("is_click") == 1)).select("u", "i").unique()
        pos = pos.join(vc, on="i", how="left").join(uc, on="u", how="left").fill_null(0)
        print(SP[s], "rand" if r else "std ", "n_pos:", pos.height, "users:", pos["u"].n_unique(),
              "| video c>=1:", round((pos["c"] >= 1).mean(), 4), "c>=5:", round((pos["c"] >= 5).mean(), 4),
              "c>=20:", round((pos["c"] >= 20).mean(), 4), "| user c>=1:", round((pos["uc"] >= 1).mean(), 4),
              "user c>=5:", round((pos["uc"] >= 5).mean(), 4))

print("== non-click play time (train): share under 3s / 3-7s")
nc = tr.filter(pl.col("is_click") == 0)
print("n:", nc.height, "<3s:", round((nc["play_time_ms"] < 3000).mean(), 4), "==0:", round((nc["play_time_ms"] == 0).mean(), 4),
      "3-7s:", round(((nc["play_time_ms"] >= 3000) & (nc["play_time_ms"] < 7000)).mean(), 4))
print("train click rows:", int(tr["is_click"].sum()), "hate among clicks:", int(tr.filter(pl.col("is_click") == 1)["is_hate"].sum()))

print("== video table")
print("videos:", video.height, "authors:", video["author_id"].n_unique(), "tag_first:", video["tag_first"].n_unique(),
      "upload_type:", video["upload_type"].n_unique(), "music_type:", video["music_type"].n_unique())
print(video.select(pl.col("video_duration").quantile(0.1).alias("d10"), pl.col("video_duration").median().alias("d50"),
                   pl.col("video_duration").quantile(0.9).alias("d90"), pl.col("upload_dt").min().alias("up_min"),
                   pl.col("upload_dt").max().alias("up_max"), pl.col("n_tags").mean().alias("n_tags")))
