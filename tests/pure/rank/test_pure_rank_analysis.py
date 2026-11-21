import json

import numpy as np
import pytest

from kurec.pure.rank.analysis import collect, paired_seed_diff, seed_mean_auc, seed_stats


def _run(tmp_path, name, metrics):
    d = tmp_path / name
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps(metrics))
    return d


def test_collect_groups_seeds_and_keeps_the_latest_finished_run(tmp_path):
    _run(tmp_path, "20261120_100000_pure_rank_x_base_s0", {"valid": {"sel": 0.1}})
    _run(tmp_path, "20261120_110000_pure_rank_x_base_s0", {"valid": {"sel": 0.2}})
    _run(tmp_path, "20261120_100500_pure_rank_x_base_s1", {"valid": {"sel": 0.4}})
    _run(tmp_path, "20261120_100900_pure_rank_x_dim8_s0", {"valid": {"sel": 0.3}, "n_params": 5})
    (tmp_path / "20261120_101000_pure_rank_x_dim8_s1").mkdir()  # crashed: no metrics.json
    _run(tmp_path, "20261120_101100_pure_rank_baselines", {})
    runs = collect(tmp_path)
    assert sorted(runs) == ["x_base", "x_dim8"] and sorted(runs["x_base"]) == [0, 1] and sorted(runs["x_dim8"]) == [0]
    assert runs["x_base"][0].name.startswith("20261120_110000")
    s = seed_stats(list(runs["x_base"].values()), "valid", ["sel", "missing"])
    assert s["sel"] == pytest.approx((0.3, 0.1)) and "missing" not in s
    assert seed_stats(list(runs["x_dim8"].values()), "valid", ["n_params"])["n_params"][0] == 5


def test_paired_seed_diff_averages_equal_seed_counts():
    n = np.array([10.0, 30.0, 5.0])
    a = [{"k": np.array([0.8, 0.6, np.nan]), "k_n": n}, {"k": np.array([0.6, 0.6, np.nan]), "k_n": n}, {"k": np.array([9.0, 9.0, 9.0]), "k_n": n}]
    b = [{"k": np.array([0.5, 0.5, np.nan]), "k_n": n}, {"k": np.array([0.5, 0.5, np.nan]), "k_n": n}]
    mean, cnt = seed_mean_auc(a[:2], "k")
    assert mean[:2].tolist() == pytest.approx([0.7, 0.6]) and cnt is n
    d, lo, hi = paired_seed_diff(a, b, "k", n_boot=200)  # third seed of a is not used; NaN user dropped
    assert d == pytest.approx((0.2 * 10 + 0.1 * 30) / 40) and lo <= d <= hi
