"""EDA for KuaiRand-1K raw CSVs. Prints markdown tables (PLAN §5 Day 1).

Usage: python scripts/eda.py [--raw data/raw/data] > docs/eda_output.md
Memory: logs are read with compact dtypes (~0.8 GB for 11.7M rows).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import polars as pl

LOG_SCHEMA = {
    "user_id": pl.UInt32, "video_id": pl.UInt32, "date": pl.Int32, "hourmin": pl.Int16,
    "time_ms": pl.Int64, "is_click": pl.Int8, "is_like": pl.Int8, "is_follow": pl.Int8,
    "is_comment": pl.Int8, "is_forward": pl.Int8, "is_hate": pl.Int8, "long_view": pl.Int8,
    "play_time_ms": pl.Int64, "duration_ms": pl.Int64, "profile_stay_time": pl.Int64,
    "comment_stay_time": pl.Int64, "is_profile_enter": pl.Int8, "is_rand": pl.Int8, "tab": pl.Int8,
}
LABELS = ["is_click", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate", "is_profile_enter"]
SPLITS = ["train", "valid", "test"]


def h(title: str) -> None:
    print(f"\n## {title}\n")


def show(df: pl.DataFrame, note: str | None = None) -> None:
    if note:
        print(note + "\n")
    print(df)
    print()


def split_expr() -> pl.Expr:
    e = pl.when(pl.col("date") <= 20220421).then(pl.lit("train"))
    e = e.when(pl.col("date") <= 20220428).then(pl.lit("valid")).otherwise(pl.lit("test"))
    return e.alias("split")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/data")
    args = ap.parse_args()
    raw = Path(args.raw)
    t0 = time.time()

    pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
    pl.Config.set_tbl_hide_column_data_types(True)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(40)
    pl.Config.set_fmt_str_lengths(60)
    pl.Config.set_float_precision(4)

    std = pl.concat([
        pl.read_csv(raw / "log_standard_4_08_to_4_21_1k.csv", schema_overrides=LOG_SCHEMA),
        pl.read_csv(raw / "log_standard_4_22_to_5_08_1k.csv", schema_overrides=LOG_SCHEMA),
    ]).with_columns(split_expr())
    rnd = pl.read_csv(raw / "log_random_4_22_to_5_08_1k.csv", schema_overrides=LOG_SCHEMA).with_columns(split_expr())
    print(f"loaded logs in {time.time()-t0:.1f}s; std={std.height:,} rows ({std.estimated_size('mb'):.0f} MB), rand={rnd.height:,}", file=sys.stderr)

    # ---------------------------------------------------------------- 1 basic
    h("1. 基本规模")
    rows = []
    for name, df in [("standard", std), ("random", rnd)]:
        rows.append({
            "log": name, "rows": df.height, "users": df["user_id"].n_unique(), "videos": df["video_id"].n_unique(),
            "date_min": df["date"].min(), "date_max": df["date"].max(),
            "dup_(user,video,time_ms)": df.height - df.select(["user_id", "video_id", "time_ms"]).n_unique(),
            "dup_(user,time_ms)": df.height - df.select(["user_id", "time_ms"]).n_unique(),
            "is_rand=1": int(df["is_rand"].sum()),
        })
    show(pl.DataFrame(rows))

    h("2. 按时间切分的规模（PLAN §4）")
    show(std.group_by("split").agg(
        rows=pl.len(), users=pl.col("user_id").n_unique(), videos=pl.col("video_id").n_unique(),
        click_rate=pl.col("is_click").mean(), long_view_rate=pl.col("long_view").mean(),
    ).sort("split"))
    show(rnd.group_by("split").agg(rows=pl.len(), users=pl.col("user_id").n_unique(), videos=pl.col("video_id").n_unique(),
                                   click_rate=pl.col("is_click").mean(), long_view_rate=pl.col("long_view").mean()).sort("split"),
         "random 日志按同样日期切分：")

    h("3. 每日曝光量与反馈率（standard）")
    show(std.group_by("date").agg(rows=pl.len(), users=pl.col("user_id").n_unique(), click=pl.col("is_click").mean(),
                                  long_view=pl.col("long_view").mean(), like=pl.col("is_like").mean()).sort("date"))
    show(rnd.group_by("date").agg(rows=pl.len(), users=pl.col("user_id").n_unique(), click=pl.col("is_click").mean(),
                                  long_view=pl.col("long_view").mean()).sort("date"), "random 每日：")

    # ---------------------------------------------------------------- 4 label rates
    h("4. 各反馈信号正率：standard vs random（曝光偏差证据）")
    std_late = std.filter(pl.col("date") >= 20220422)
    rate_rows = []
    for lab in LABELS:
        s_all = std[lab].mean()
        s_late = std_late[lab].mean()
        r = rnd[lab].mean()
        rate_rows.append({"label": lab, "standard_all": s_all, "standard_4/22-5/08": s_late, "random_4/22-5/08": r,
                          "ratio_rand/std_sameperiod": (r / s_late) if s_late else None,
                          "positives_std": int(std[lab].sum()), "positives_rand": int(rnd[lab].sum())})
    show(pl.DataFrame(rate_rows))

    h("4b. 同一 tab 内比较（random 集只出现在哪些 tab？）")
    tab_r = rnd.group_by("tab").agg(rand_rows=pl.len(), rand_click=pl.col("is_click").mean(), rand_long_view=pl.col("long_view").mean())
    tab_s = std_late.group_by("tab").agg(std_rows=pl.len(), std_click=pl.col("is_click").mean(), std_long_view=pl.col("long_view").mean())
    show(tab_s.join(tab_r, on="tab", how="full", coalesce=True).sort("tab"), "4/22–5/08 同期，按 tab：")

    h("4c. 同一用户内比较：random 与 standard 同期点击率之差的分布（按用户）")
    u_s = std_late.group_by("user_id").agg(std_n=pl.len(), std_click=pl.col("is_click").mean(), std_lv=pl.col("long_view").mean())
    u_r = rnd.group_by("user_id").agg(rand_n=pl.len(), rand_click=pl.col("is_click").mean(), rand_lv=pl.col("long_view").mean())
    u = u_s.join(u_r, on="user_id", how="inner").with_columns(
        d_click=pl.col("rand_click") - pl.col("std_click"), d_lv=pl.col("rand_lv") - pl.col("std_lv"))
    show(u.select(
        users=pl.len(), rand_n_median=pl.col("rand_n").median(), rand_n_min=pl.col("rand_n").min(), rand_n_max=pl.col("rand_n").max(),
        d_click_mean=pl.col("d_click").mean(), d_click_p25=pl.col("d_click").quantile(0.25), d_click_p75=pl.col("d_click").quantile(0.75),
        frac_users_rand_lower_click=(pl.col("d_click") < 0).mean(),
        d_lv_mean=pl.col("d_lv").mean(), frac_users_rand_lower_lv=(pl.col("d_lv") < 0).mean(),
    ))

    # ---------------------------------------------------------------- 5 tab
    h("5. tab（场景）分布与反馈率（standard 全量）")
    show(std.group_by("tab").agg(rows=pl.len(), share=pl.len() / std.height, users=pl.col("user_id").n_unique(),
                                 click=pl.col("is_click").mean(), long_view=pl.col("long_view").mean(), like=pl.col("is_like").mean(),
                                 play_time_median_s=pl.col("play_time_ms").median() / 1000,
                                 duration_median_s=pl.col("duration_ms").median() / 1000).sort("rows", descending=True))

    h("6. 小时分布（standard）")
    show(std.with_columns(hour=(pl.col("hourmin") // 100).cast(pl.Int8)).group_by("hour").agg(rows=pl.len(), click=pl.col("is_click").mean()).sort("hour"))

    # ---------------------------------------------------------------- 7 users
    h("7. 用户活跃度：每用户曝光/点击数分位（standard 全量）")
    per_user = std.group_by("user_id").agg(n=pl.len(), clicks=pl.col("is_click").sum(), lv=pl.col("long_view").sum(),
                                           days=pl.col("date").n_unique(), click_rate=pl.col("is_click").mean())
    qs = [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]
    show(pl.DataFrame({"quantile": qs,
                       "exposures": [per_user["n"].quantile(q) for q in qs],
                       "clicks": [per_user["clicks"].quantile(q) for q in qs],
                       "long_views": [per_user["lv"].quantile(q) for q in qs],
                       "active_days": [per_user["days"].quantile(q) for q in qs],
                       "click_rate": [per_user["click_rate"].quantile(q) for q in qs]}))
    for sp in SPLITS:
        pu = std.filter(pl.col("split") == sp).group_by("user_id").agg(n=pl.len(), pos=pl.col("is_click").sum(), lv=pl.col("long_view").sum())
        both = pu.filter((pl.col("pos") > 0) & (pl.col("pos") < pl.col("n")))
        both_lv = pu.filter((pl.col("lv") > 0) & (pl.col("lv") < pl.col("n")))
        print(f"- {sp}: users={pu.height}, users with both pos&neg click={both.height} (covering {both['n'].sum()/pu['n'].sum():.3%} rows), "
              f"long_view={both_lv.height}")
    pu = rnd.group_by("user_id").agg(n=pl.len(), pos=pl.col("is_click").sum(), lv=pl.col("long_view").sum())
    both = pu.filter((pl.col("pos") > 0) & (pl.col("pos") < pl.col("n")))
    both_lv = pu.filter((pl.col("lv") > 0) & (pl.col("lv") < pl.col("n")))
    print(f"- random: users={pu.height}, users with both pos&neg click={both.height} (covering {both['n'].sum()/pu['n'].sum():.3%} rows), long_view={both_lv.height}")
    print(f"- random: per-user rows median={pu['n'].median()}, p5={pu['n'].quantile(0.05)}, p95={pu['n'].quantile(0.95)}\n")

    # ---------------------------------------------------------------- 8 videos
    h("8. 视频长尾：每视频曝光次数分布（standard 全量）")
    per_video = std.group_by("video_id").agg(n=pl.len())
    buckets = per_video.with_columns(
        bucket=pl.when(pl.col("n") == 1).then(pl.lit("1")).when(pl.col("n") <= 2).then(pl.lit("2"))
        .when(pl.col("n") <= 5).then(pl.lit("3-5")).when(pl.col("n") <= 10).then(pl.lit("6-10"))
        .when(pl.col("n") <= 50).then(pl.lit("11-50")).when(pl.col("n") <= 200).then(pl.lit("51-200")).otherwise(pl.lit("200+")))
    show(buckets.group_by("bucket").agg(videos=pl.len(), video_share=pl.len() / per_video.height,
                                        exposures=pl.col("n").sum(), exposure_share=pl.col("n").sum() / std.height)
         .sort("exposures", descending=True))
    train_videos = std.filter(pl.col("split") == "train")["video_id"].unique().implode()
    for sp in ["valid", "test"]:
        d = std.filter(pl.col("split") == sp)
        seen = d["video_id"].is_in(train_videos)
        print(f"- {sp}: rows whose video_id appeared in train = {seen.mean():.3%}; unique videos seen in train = {d['video_id'].unique().is_in(train_videos).mean():.3%}")
    seen = rnd["video_id"].is_in(train_videos)
    seen_any = rnd["video_id"].is_in(std["video_id"].unique().implode())
    print(f"- random: rows whose video_id appeared in train = {seen.mean():.3%}; in any standard log = {seen_any.mean():.3%}; "
          f"unique random videos = {rnd['video_id'].n_unique()}\n")

    # ---------------------------------------------------------------- 9 labels structure
    h("9. 标签之间的关系（standard 全量）")
    show(std.group_by("is_click").agg(rows=pl.len(), long_view=pl.col("long_view").mean(), like=pl.col("is_like").mean(),
                                      follow=pl.col("is_follow").mean(), comment=pl.col("is_comment").mean(), hate=pl.col("is_hate").mean(),
                                      play_time_median_s=pl.col("play_time_ms").median() / 1000).sort("is_click"),
         "按 is_click 分组看其它信号：")
    show(std.group_by(["is_click", "long_view"]).agg(rows=pl.len(), share=pl.len() / std.height).sort(["is_click", "long_view"]),
         "is_click × long_view 联合分布：")

    h("10. 播放时长与视频时长（standard 全量）")
    dur = std.with_columns(
        dur_bucket=pl.when(pl.col("duration_ms") <= 7000).then(pl.lit("a <=7s")).when(pl.col("duration_ms") <= 18000).then(pl.lit("b 7-18s"))
        .when(pl.col("duration_ms") <= 60000).then(pl.lit("c 18-60s")).when(pl.col("duration_ms") <= 180000).then(pl.lit("d 1-3min"))
        .otherwise(pl.lit("e >3min")),
        ratio=(pl.col("play_time_ms") / pl.col("duration_ms").clip(lower_bound=1)).clip(upper_bound=5.0))
    show(dur.group_by("dur_bucket").agg(rows=pl.len(), share=pl.len() / std.height, click=pl.col("is_click").mean(),
                                        long_view=pl.col("long_view").mean(), play_median_s=pl.col("play_time_ms").median() / 1000,
                                        play_ratio_median=pl.col("ratio").median(), zero_play=(pl.col("play_time_ms") == 0).mean()).sort("dur_bucket"))
    print(f"- play_time_ms: zero share={(std['play_time_ms']==0).mean():.3%}, negative={int((std['play_time_ms']<0).sum())}, "
          f"max={std['play_time_ms'].max()/1000:.0f}s; duration_ms: zero/neg={int((std['duration_ms']<=0).sum())}, max={std['duration_ms'].max()/1000:.0f}s\n")

    # ---------------------------------------------------------------- 11 user features
    h("11. 用户特征")
    uf = pl.read_csv(raw / "user_features_1k.csv")
    show(uf.group_by("user_active_degree").agg(users=pl.len()).sort("users", descending=True))
    num_cols = ["is_lowactive_period", "is_live_streamer", "is_video_author", "follow_user_num", "fans_user_num", "friend_user_num", "register_days"]
    show(pl.DataFrame({"col": num_cols, "min": [uf[c].min() for c in num_cols], "max": [uf[c].max() for c in num_cols],
                       "n_unique": [uf[c].n_unique() for c in num_cols], "negatives": [int((uf[c] < 0).sum()) for c in num_cols]}),
         "数值列范围（注意 -124 之类的哨兵值）：")
    oh = [c for c in uf.columns if c.startswith("onehot_feat")]
    show(pl.DataFrame({"feat": oh, "n_unique": [uf[c].n_unique() for c in oh], "nulls": [uf[c].null_count() for c in oh],
                       "dtype": [str(uf[c].dtype) for c in oh]}))

    # ---------------------------------------------------------------- 12 video features
    h("12. 视频基础特征")
    vf = pl.read_csv(raw / "video_features_basic_1k.csv",
                     columns=["video_id", "author_id", "video_type", "upload_dt", "upload_type", "visible_status", "video_duration", "tag"],
                     schema_overrides={"video_id": pl.UInt32, "author_id": pl.UInt32, "visible_status": pl.Float32, "video_duration": pl.Float32, "tag": pl.Utf8})
    print(f"- videos={vf.height:,}, authors={vf['author_id'].n_unique():,}, null author={vf['author_id'].null_count()}, "
          f"null duration={vf['video_duration'].null_count()}, null tag={vf['tag'].null_count()}, null upload_dt={vf['upload_dt'].null_count()}")
    vids_in_log = pl.concat([std["video_id"], rnd["video_id"]]).unique()
    print(f"- log videos covered by video_features_basic: {vids_in_log.is_in(vf['video_id'].implode()).mean():.4%}\n")
    show(vf.group_by("video_type").agg(videos=pl.len()).sort("videos", descending=True))
    show(vf.group_by("upload_type").agg(videos=pl.len(), share=pl.len() / vf.height).sort("videos", descending=True).head(15))
    show(vf.group_by("visible_status").agg(videos=pl.len()).sort("videos", descending=True))
    tags = vf.select(n_tags=pl.col("tag").str.split(",").list.len().fill_null(0))
    show(tags.group_by("n_tags").agg(videos=pl.len()).sort("n_tags").head(10), "每视频 tag 数：")
    first_tag = vf.select(first_tag=pl.col("tag").str.split(",").list.first())
    print(f"- distinct first tag values: {first_tag['first_tag'].n_unique()}\n")

    h("13. 作者维度与冷启动（视频/作者在 train 中是否出现）")
    a = std.join(vf.select("video_id", "author_id", "upload_dt"), on="video_id", how="left")
    print(f"- standard rows with author_id: {(1 - a['author_id'].null_count()/a.height):.4%}; authors in standard: {a['author_id'].n_unique():,}")
    per_author = a.group_by("author_id").agg(n=pl.len())
    print(f"- exposures per author: median={per_author['n'].median()}, p90={per_author['n'].quantile(0.9)}, max={per_author['n'].max()}; "
          f"authors with 1 exposure share={(per_author['n']==1).mean():.3%}")
    train_authors = a.filter(pl.col("split") == "train")["author_id"].unique().implode()
    for sp in ["valid", "test"]:
        d = a.filter(pl.col("split") == sp)
        print(f"- {sp}: rows whose author appeared in train = {d['author_id'].is_in(train_authors).mean():.3%}")
    ra = rnd.join(vf.select("video_id", "author_id", "upload_dt"), on="video_id", how="left")
    print(f"- random: rows whose author appeared in train = {ra['author_id'].is_in(train_authors).mean():.3%}")
    age = (pl.col("date").cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d") - pl.col("upload_dt").str.strptime(pl.Date, "%Y-%m-%d", strict=False)).dt.total_days()
    fresh = a.with_columns(age_days=age)
    show(fresh.with_columns(age_bucket=pl.when(pl.col("age_days").is_null()).then(pl.lit("null")).when(pl.col("age_days") < 0).then(pl.lit("<0 (bad)"))
                           .when(pl.col("age_days") <= 1).then(pl.lit("0-1d")).when(pl.col("age_days") <= 7).then(pl.lit("2-7d"))
                           .when(pl.col("age_days") <= 30).then(pl.lit("8-30d")).when(pl.col("age_days") <= 365).then(pl.lit("31-365d")).otherwise(pl.lit(">1y")))
         .group_by("age_bucket").agg(rows=pl.len(), share=pl.len() / a.height, click=pl.col("is_click").mean(), long_view=pl.col("long_view").mean()).sort("age_bucket"),
         "曝光时视频年龄（date − upload_dt）：")
    rfresh = ra.with_columns(age_days=age)
    print(f"- random set video age: median={rfresh['age_days'].median()} days, p90={rfresh['age_days'].quantile(0.9)}; "
          f"standard (4/22+) median={fresh.filter(pl.col('date')>=20220422)['age_days'].median()} days\n")

    h("14. 随机集视频的流行度（在 standard 日志中的曝光次数）")
    pop = per_video.rename({"n": "std_exposures"})
    rp = rnd.join(pop, on="video_id", how="left").with_columns(pl.col("std_exposures").fill_null(0))
    show(rp.with_columns(pop_bucket=pl.when(pl.col("std_exposures") == 0).then(pl.lit("0")).when(pl.col("std_exposures") <= 5).then(pl.lit("1-5"))
                         .when(pl.col("std_exposures") <= 50).then(pl.lit("6-50")).when(pl.col("std_exposures") <= 500).then(pl.lit("51-500")).otherwise(pl.lit("500+")))
         .group_by("pop_bucket").agg(rand_rows=pl.len(), share=pl.len() / rnd.height, click=pl.col("is_click").mean(), long_view=pl.col("long_view").mean()).sort("pop_bucket"))

    print(f"\n_done in {time.time()-t0:.0f}s_", file=sys.stderr)


if __name__ == "__main__":
    main()
