"""Sequence profile for docs/DIN_SEQ.zh-CN.md §1: history length, time span of the last N events, item-id coverage,
and how often the target's author / tag already appears in the recent history (what target attention can match on).

Usage: python scripts/seq_stats.py   (after scripts/build_sequences.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import numpy as np

from kurec.config import PROCESSED_DIR
from kurec.seq import history_index, load_sequences
from kurec.tensors import load_encoder, load_tensors

NS = (10, 50, 200, 1000)


def pct(x):
    return f"{100 * np.mean(x):.1f}%"


if __name__ == "__main__":
    ev = load_sequences(PROCESSED_DIR)
    enc = load_encoder(PROCESSED_DIR, "F1")
    col = {f: enc["cat_fields"].index(f) for f in ("video_id", "author_id", "tag_first")}
    rng = np.random.default_rng(0)
    for name in ("train", "valid", "test_tab1", "random"):
        t = load_tensors(PROCESSED_DIR, "F1", name.split("_")[0])
        keep = np.ones(t["meta"].height, bool) if name != "test_tab1" else (t["meta"]["tab"] == 1).to_numpy()
        rows = np.flatnonzero(keep)
        rows = np.sort(rng.choice(rows, min(rows.size, 100_000), replace=False))
        ptr = np.load(PROCESSED_DIR / "tensors" / "F1" / f"{name.split('_')[0]}_seq.npy")[rows].astype(np.int64)
        cat = np.asarray(t["cat"])[rows]
        y = np.asarray(t["y"])[rows, 0]
        own_t = None
        n_all, n_pos = ptr[:, 1] - ptr[:, 0], ptr[:, 3] - ptr[:, 2]
        print(f"\n== {name}: {rows.size} sampled rows")
        print(f"history length all: p10={np.percentile(n_all, 10):.0f} median={np.median(n_all):.0f} p90={np.percentile(n_all, 90):.0f}; "
              f"<10 {pct(n_all < 10)} <50 {pct(n_all < 50)} <200 {pct(n_all < 200)} <1000 {pct(n_all < 1000)}")
        print(f"history length clicked: median={np.median(n_pos):.0f}; <10 {pct(n_pos < 10)} <50 {pct(n_pos < 50)} <200 {pct(n_pos < 200)}")
        # time span: from the oldest of the last N events to the request (only samples with >= N history)
        req_t = ev["time_ms"][np.maximum(ptr[:, 1] - 1, 0)]  # last history event ~ request time
        for stream in ("all", "clicked"):
            spans = []
            for n in NS:
                lo, hi = (ptr[:, 0], ptr[:, 1]) if stream == "all" else (ptr[:, 2], ptr[:, 3])
                ok = hi - lo >= n
                first = hi[ok] - n
                first_ev = first if stream == "all" else ev["pos_index"][first]
                span_h = (req_t[ok] - ev["time_ms"][first_ev]) / 3.6e6
                spans.append(f"N={n}: {np.median(span_h):.1f}h")
            print(f"span of last N ({stream}, median): " + "  ".join(spans))
        for n in (50, 200):
            idx, mask = history_index(ptr[:, 0], ptr[:, 1], n)
            idx, mask = idx.numpy(), mask.numpy()
            m = mask.sum()
            vid, aid, tag = ev["vid"][idx], ev["aid"][idx], ev["tag"][idx]
            clicked = (ev["fb"][idx] % 2 == 0) & mask
            print(f"last {n} (all): vid in vocab {100 * (vid > 0)[mask].sum() / m:.1f}%, aid in vocab {100 * (aid > 0)[mask].sum() / m:.1f}%, "
                  f"clicked {100 * clicked.sum() / m:.1f}%")
            ta, tt, tv = cat[:, [col["author_id"]]], cat[:, [col["tag_first"]]], cat[:, [col["video_id"]]]
            a_hit = ((aid == ta) & mask & (ta > 0)).any(1)
            a_hit_click = ((aid == ta) & clicked & (ta > 0)).any(1)
            v_hit = ((vid == tv) & mask & (tv > 0)).any(1)
            t_share = ((tag == tt) & mask).sum(1) / np.maximum(mask.sum(1), 1)
            print(f"  target author in last {n}: {pct(a_hit)} (ctr {y[a_hit].mean():.3f} vs {y[~a_hit].mean():.3f}); "
                  f"clicked author in last {n}: {pct(a_hit_click)} (ctr {y[a_hit_click].mean():.3f}); "
                  f"same video re-exposed: {pct(v_hit)}")
            q = np.quantile(t_share, [0.25, 0.5, 0.75])
            hi_s, lo_s = t_share >= q[2], t_share <= q[0]
            print(f"  share of last {n} with the target's tag: median {q[1]:.2f}; ctr top quartile {y[hi_s].mean():.3f} vs bottom {y[lo_s].mean():.3f}")
