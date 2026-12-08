"""Fetch the caption and category rows of the KuaiRand-Pure videos from the official supplement (Zenodo 18159199).

The two CSVs cover every KuaiRand video (3.2 GB and 3.7 GB). They are streamed, never stored: only the rows whose
final_video_id is a Pure video are written, to data/raw/pure/text/{captions,categories}.csv plus fetch_stats.json.

    python scripts/pure/genrec/fetch_text.py --probe      # first MBs of each file: are the ids ordered?
    python scripts/pure/genrec/fetch_text.py              # reads the head of each file while the ids ascend; --full reads
                                                          # the whole file and checks its md5
"""
import argparse
import csv
import hashlib
import io
import json
import ssl
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import certifi
import polars as pl

from kurec.pure.data import PURE_DIR, PURE_RAW_DIR

URL = "https://zenodo.org/api/records/18159199/files/{}/content"
FILES = {
    "captions": ("kuairand_video_captions.csv", "9fd4e7587ffd0c8dc289d013858fb229"),
    "categories": ("kuairand_video_categories.csv", "8a4c772d3d8f8cf65fa1e1eb896f4177"),
}
OUT_DIR = PURE_RAW_DIR.parent.parent / "text"  # data/raw/pure/text
AGENT = "python-urllib (dataset download)"


class Hashing(io.RawIOBase):
    """Read-through wrapper that keeps the md5 and the byte count of what was read."""

    def __init__(self, raw):
        self.raw, self.md5, self.n = raw, hashlib.md5(), 0

    def readable(self):
        return True

    def readinto(self, b):
        chunk = self.raw.read(len(b))
        b[:len(chunk)] = chunk
        self.md5.update(chunk)
        self.n += len(chunk)
        return len(chunk)


def open_stream(name: str, first_bytes: int | None = None):
    req = urllib.request.Request(URL.format(name), headers={"User-Agent": AGENT})
    if first_bytes:
        req.add_header("Range", f"bytes=0-{first_bytes - 1}")
    return urllib.request.urlopen(req, context=ssl.create_default_context(cafile=certifi.where()), timeout=120)


def rows_of(resp):
    h = Hashing(resp)
    text = io.TextIOWrapper(io.BufferedReader(h, 1 << 20), encoding="utf-8", errors="replace", newline="")
    return h, csv.reader(text)


def probe(mb: int):
    for key, (name, _) in FILES.items():
        resp = open_stream(name, mb << 20)
        _, reader = rows_of(resp)
        header = next(reader)
        ids = []
        try:
            for row in reader:
                ids.append(int(float(row[0])))
        except (ValueError, IndexError, csv.Error):
            pass  # the range ends inside a row
        asc = all(b >= a for a, b in zip(ids, ids[1:]))
        print(f"{key}: status {resp.status}, total {resp.headers.get('Content-Range')}, header {header}")
        print(f"  {len(ids)} rows in the first {mb} MB, ids {ids[:5]} .. {ids[-3:]}, ascending {asc}, distinct {len(set(ids))}")


def fetch(key: str, wanted: set[int], full: bool, slack: int):
    """Write the wanted rows. Without `full`, stop once `slack` consecutive rows had an id above every wanted id and the
    ids have been ascending so far (the files are sorted by id); with it, read to the end and check the md5."""
    name, md5 = FILES[key]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    resp = open_stream(name)
    h, reader = rows_of(resp)
    header = next(reader)
    top, kept, seen, prev, ascending, beyond, t0 = max(wanted), 0, 0, -1, True, 0, time.time()
    with open(OUT_DIR / f"{key}.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(header)
        for row in reader:
            seen += 1
            try:
                vid = int(float(row[0]))
            except (ValueError, IndexError):
                continue
            ascending &= vid >= prev
            prev = vid
            if vid in wanted:
                out.writerow(row)
                kept += 1
            beyond = beyond + 1 if vid > top else 0
            if not full and ascending and beyond >= slack:
                break
            if seen % 2_000_000 == 0:
                print(f"  {key}: {seen:,} rows, {h.n / 2**20:,.0f} MB, kept {kept:,}, {time.time() - t0:.0f}s", flush=True)
    done = {"file": name, "rows_read": seen, "rows_kept": kept, "bytes_read": h.n, "ascending_so_far": ascending,
            "read_to_end": bool(full or not ascending or beyond < slack)}
    if done["read_to_end"]:
        done["md5"], done["md5_ok"] = h.md5.hexdigest(), h.md5.hexdigest() == md5
    resp.close()
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--slack", type=int, default=200_000)
    args = ap.parse_args()
    if args.probe:
        return probe(args.mb)
    wanted = set(pl.read_parquet(PURE_DIR / "video.parquet")["video_id"].to_list())
    stats = {"wanted": len(wanted)}
    for key in FILES:
        stats[key] = fetch(key, wanted, args.full, args.slack)
        print(key, stats[key], flush=True)
    (OUT_DIR / "fetch_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
