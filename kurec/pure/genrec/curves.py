"""Matched-epoch read of retrained finals.

A final run evaluates on the test row every few epochs and writes the line to its `log.txt`; only the last epoch is the
reported number. Variants whose `final_epochs` differ are not comparable at their last epoch while the curves still
rise, so the comparison has to be read at the same epoch (or the same window of logged epochs) for every variant.
These are the logged aggregates of each seed, not per-user ranks: a seed-paired t, no bootstrap interval.
"""
import re

import numpy as np


def log_curve(text, metric="ndcg@10"):
    """{epoch: value} of one metric from the epoch lines of a run's log.txt."""
    pat = re.compile(r"epoch\s+(\d+) loss [\d.]+ \|.*?" + re.escape(metric) + r" ([\d.]+)")
    return {int(m.group(1)): float(m.group(2)) for m in map(pat.search, text.splitlines()) if m}


def window_values(curves, spec):
    """One value per seed: at an epoch ('88'), or the mean over the logged epochs inside a window ('64-76').

    None when the window holds no logged epoch or some seed did not log every epoch of it."""
    if not curves:
        return None
    lo, _, hi = spec.partition("-")
    es = [e for e in sorted(curves[0]) if int(lo) <= e <= int(hi or lo)]
    if not es or not all(e in c for c in curves for e in es):
        return None
    return np.array([np.mean([c[e] for e in es]) for c in curves])


def paired_diff(a, b):
    """(mean, per-seed differences, t) of a - b with the seeds paired."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return d.mean(), d, d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
