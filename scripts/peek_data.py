"""Show what the data looks like: shapes, dtypes, sample rows, and one full feature vector.

Usage: python -X utf8 scripts/peek_data.py            (processed parquet + one F1 feature vector)
       python -X utf8 scripts/peek_data.py --raw      (also the raw CSV headers)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import argparse

import polars as pl

from kurec.config import PROCESSED_DIR, RAW_DIR
from kurec.features import CONTEXT, F1_CATEGORICAL, F1_FEATURES, ROLLING, USER_STATIC, VIDEO_STATIC, load_split
from kurec.split import SPLIT_CODES, SPLIT_NAMES

pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_tbl_rows(12)
pl.Config.set_tbl_cols(30)
pl.Config.set_tbl_width_chars(220)
pl.Config.set_fmt_str_lengths(40)


def section(title: str) -> None:
    print(f"\n## {title}\n")


def describe_parquet(path: Path, n: int = 4, cols: list[str] | None = None) -> None:
    lf = pl.scan_parquet(path)
    schema = lf.collect_schema()
    n_rows = lf.select(pl.len()).collect().item()
    print(f"`{path.name}`: {n_rows:,} rows x {len(schema)} cols, {path.stat().st_size / 1e6:.0f} MB on disk\n")
    print(pl.DataFrame({"column": list(schema.keys()), "dtype": [str(t) for t in schema.values()]}).transpose(
        include_header=True, header_name="column", column_names=[f"c{i}" for i in range(len(schema))]))
    print()
    print(lf.select(cols or list(schema.keys())).head(n).collect())
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true")
    args = ap.parse_args()

    if args.raw:
        section("原始 CSV（data/raw/data）")
        for f in sorted(RAW_DIR.glob("*.csv")):
            with f.open(encoding="utf-8") as fh:
                header = fh.readline().strip().split(",")
                first = fh.readline().strip()
            print(f"- `{f.name}` {f.stat().st_size / 1e6:,.0f} MB, {len(header)} cols: {', '.join(header)}\n  first row: {first[:160]}")

    section("1. log.parquet：一行 = 一次曝光（standard + random 合并、去重、按时间排序）")
    describe_parquet(PROCESSED_DIR / "log.parquet",
                     cols=["row_id", "user_id", "video_id", "ts", "tab", "split", "is_click", "long_view", "is_like", "play_time_ms", "duration_ms", "is_rand"])
    counts = pl.scan_parquet(PROCESSED_DIR / "log.parquet").group_by("split").len().sort("split").collect()
    print("split 编码与行数：" + ", ".join(f"{SPLIT_NAMES[int(s)]}={s} ({n:,} 行)" for s, n in counts.iter_rows()))
    print()

    section("2. user.parquet：1,000 个用户的静态属性（类别已编码成整数，-1 = 缺失，is_live_streamer 2 = 未知）")
    describe_parquet(PROCESSED_DIR / "user.parquet", n=3)

    section("3. video.parquet：437 万视频的基础属性（upload_type 编码表在 video_vocab.json）")
    describe_parquet(PROCESSED_DIR / "video.parquet", n=3)

    section("4. feat_*.parquet：滚动统计，每张表与 log.parquet 按 row_id 一一对齐")
    for prefix in ["video", "author", "user", "utab", "ua", "utag", "uv"]:
        describe_parquet(PROCESSED_DIR / f"feat_{prefix}.parquet", n=3)

    section("5. 一条完整的 F1 特征向量（random 集第一行，模型实际看到的 84 个数）")
    X, meta = load_split(PROCESSED_DIR, [SPLIT_CODES["random"]], F1_FEATURES)
    print(f"矩阵形状 {X.shape}，dtype {X.dtype}；meta 列：{meta.columns}\n")
    print("meta:", meta.row(0, named=True), "\n")
    group = {**{c: "上下文" for c in CONTEXT}, **{c: "用户静态" for c in USER_STATIC}, **{c: "视频静态" for c in VIDEO_STATIC}, **{c: "滚动统计" for c in ROLLING}}
    rows = pl.DataFrame({
        "idx": list(range(len(F1_FEATURES))),
        "feature": F1_FEATURES,
        "group": [group[c] for c in F1_FEATURES],
        "categorical": ["yes" if c in F1_CATEGORICAL else "" for c in F1_FEATURES],
        "value": [float(v) for v in X[0]],
        "nan_share_in_random": [float(s) for s in (X != X).mean(axis=0)],
    })
    with pl.Config(tbl_rows=100, float_precision=4):
        print(rows)
    print(f"\n特征分组数量：上下文 {len(CONTEXT)}，用户静态 {len(USER_STATIC)}，视频静态 {len(VIDEO_STATIC)}，滚动统计 {len(ROLLING)}，合计 {len(F1_FEATURES)}；类别特征 {len(F1_CATEGORICAL)} 个")


if __name__ == "__main__":
    main()
