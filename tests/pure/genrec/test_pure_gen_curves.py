"""Matched-epoch read of the retrained finals (kurec/pure/genrec/curves.py): the test row a final logs every few epochs,
a value per seed at one epoch or over a window of logged epochs, and the seed-paired difference of two variants."""
import numpy as np
import pytest

from kurec.pure.genrec.curves import log_curve, paired_diff, window_values

LOG = """config: {"name": "f4_a_id_e92", "final_epochs": 92}
[   42.2s] epoch   8 loss 6.4464 | hr@10 0.1193 ndcg@10 0.0613 hr@50 0.3301 ndcg@50 0.1071 mrr 0.0561 | 42s
[  124.8s] epoch  24 loss 6.1870 | hr@10 0.1364 ndcg@10 0.0701 hr@50 0.3609 ndcg@50 0.1187 mrr 0.0638 | 124s
final test: hr@10 0.1501 ndcg@10 0.0782
"""


def test_log_curve_reads_the_metric_at_every_logged_epoch():
    assert log_curve(LOG) == {8: 0.0613, 24: 0.0701}
    assert log_curve(LOG, "hr@10") == {8: 0.1193, 24: 0.1364}
    assert log_curve(LOG, "hr@50") == {8: 0.3301, 24: 0.3609}          # not the hr@10 column
    assert log_curve("no epoch lines here") == {}


def test_window_values_is_one_epoch_or_the_mean_over_the_logged_epochs_of_a_range():
    cs = [{64: 0.1, 68: 0.2, 72: 0.3}, {64: 0.2, 68: 0.2, 72: 0.5}]
    assert window_values(cs, "68") == pytest.approx([0.2, 0.2])
    assert window_values(cs, "64-68") == pytest.approx([0.15, 0.2])
    assert window_values(cs, "62-70") == pytest.approx([0.15, 0.2])      # only the epochs that were logged


def test_window_values_refuses_a_window_some_seed_did_not_reach():
    assert window_values([{64: 0.1, 68: 0.2}], "80-88") is None          # nothing logged in the window
    assert window_values([{64: 0.1, 68: 0.2}, {64: 0.2}], "64-68") is None   # the second seed stopped at 64
    assert window_values([], "64") is None


def test_paired_diff_is_per_seed_with_the_t_of_the_differences():
    mean, d, t = paired_diff(np.array([1.0, 2.0, 4.0]), np.array([0.0, 0.0, 0.0]))
    assert d == pytest.approx([1.0, 2.0, 4.0])
    assert mean == pytest.approx(7 / 3)
    assert t == pytest.approx(2.6458, abs=1e-3)                          # mean / (sd / sqrt(3)), sd with ddof 1
