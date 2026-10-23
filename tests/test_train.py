import json

import numpy as np
import polars as pl
import pytest

from kurec.config import LOG_FILES, USER_FILE, VIDEO_FILE
from kurec.data import build_all
from kurec.features import build_rolling_features
from kurec.train import run_experiment


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """20 users, 60 videos, 3,000 exposures over 4/08-5/08; click prob depends on a hidden video quality + hour."""
    root = tmp_path_factory.mktemp("syn")
    raw = root / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    n = 3000
    days = np.sort(rng.integers(0, 31, n))  # 0 = 4/08 ... 30 = 5/08
    dates = np.where(days <= 22, 20220408 + days, 20220501 + (days - 23))
    user = rng.integers(1, 21, n)
    video = rng.integers(0, 60, n)
    quality = rng.random(60)
    hour = rng.integers(0, 24, n)
    time_ms = (np.arange(n) * 60_000 + 1_649_000_000_000).astype(np.int64)
    pclick = 1 / (1 + np.exp(-(3 * (quality[video] - 0.5) + (hour > 18) * 0.5)))
    click = (rng.random(n) < pclick).astype(int)
    lv = (click & (rng.random(n) < 0.7)).astype(int)
    is_rand = ((dates >= 20220422) & (rng.random(n) < 0.05)).astype(int)
    log = pl.DataFrame({
        "user_id": user, "video_id": video, "date": dates, "hourmin": hour * 100, "time_ms": time_ms,
        "is_click": click, "is_like": (click & (rng.random(n) < 0.05)).astype(int), "is_follow": np.zeros(n, int),
        "is_comment": np.zeros(n, int), "is_forward": np.zeros(n, int), "is_hate": np.zeros(n, int), "long_view": lv,
        "is_profile_enter": np.zeros(n, int), "play_time_ms": click * 9000, "duration_ms": rng.integers(5000, 60000, n),
        "profile_stay_time": np.zeros(n, int), "comment_stay_time": np.zeros(n, int), "is_rand": is_rand, "tab": rng.integers(0, 2, n),
    })
    std = log.filter(pl.col("is_rand") == 0)
    std.filter(pl.col("date") <= 20220421).write_csv(raw / LOG_FILES["standard"][0])
    std.filter(pl.col("date") > 20220421).write_csv(raw / LOG_FILES["standard"][1])
    log.filter(pl.col("is_rand") == 1).write_csv(raw / LOG_FILES["random"][0])
    onehot = {f"onehot_feat{i}": rng.integers(0, 3, 20) for i in range(18)}
    pl.DataFrame({
        "user_id": np.arange(1, 21), "user_active_degree": ["full_active"] * 20, "is_lowactive_period": [0] * 20,
        "is_live_streamer": [-124] * 20, "is_video_author": [1] * 20, "follow_user_num": [5] * 20, "follow_user_num_range": ["(0,10]"] * 20,
        "fans_user_num": [0] * 20, "fans_user_num_range": ["0"] * 20, "friend_user_num": [0] * 20, "friend_user_num_range": ["0"] * 20,
        "register_days": [100] * 20, "register_days_range": ["91-180"] * 20, **onehot,
    }).write_csv(raw / USER_FILE)
    pl.DataFrame({
        "video_id": np.arange(60), "author_id": rng.integers(0, 10, 60), "video_type": ["NORMAL"] * 60, "upload_dt": ["2022-04-01"] * 60,
        "upload_type": ["LongImport"] * 60, "visible_status": [0.0] * 60, "video_duration": [10000.0] * 60, "server_width": [720.0] * 60,
        "server_height": [1280.0] * 60, "music_id": np.arange(60), "music_type": [4.0] * 60, "tag": [str(i % 7) for i in range(60)],
    }).write_csv(raw / VIDEO_FILE)
    proc = root / "processed"
    build_all(raw, proc)
    build_rolling_features(proc)
    return root, proc


def test_column_model_run(synthetic):
    root, proc = synthetic
    config = {"name": "b0_video_ctr", "label": "is_click", "feature_set": "F1",
              "model": {"type": "column", "column": "video_ctr_all"}, "eval": {"bootstrap": 20}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    m = json.loads((run_dir / "metrics.json").read_text())
    for name in ["test", "test_tab1", "random"]:
        assert set(m["results"][name]) == {"is_click", "long_view", "is_like", "is_follow"}
    assert m["results"]["test"]["is_click"]["gauc"] > 0.55  # quality signal is learnable from history
    assert m["results"]["random"]["is_click"]["gauc_lo"] is not None
    assert (run_dir / "config.json").exists() and (run_dir / "log.txt").exists() and (run_dir / "log_row.md").exists()


def test_lgbm_model_run(synthetic):
    root, proc = synthetic
    config = {"name": "b1_lgbm", "label": "is_click", "feature_set": "F1",
              "model": {"type": "lgbm", "params": {"min_data_in_leaf": 10, "num_leaves": 15}, "num_rounds": 100, "early_stopping": 20},
              "eval": {"bootstrap": 20}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["model"]["best_iteration"] > 0
    assert m["results"]["test"]["is_click"]["auc"] > 0.6
    assert (run_dir / "model.txt").exists() and (run_dir / "importance.csv").exists()
    assert "video_ctr_all" in [row.split(",")[0] for row in (run_dir / "importance.csv").read_text().splitlines()[1:]]


def test_deep_model_run(synthetic):
    root, proc = synthetic
    config = {"name": "d2_dcn", "stage": "Day 2", "label": "is_click", "feature_set": "F1",
              "model": {"type": "deep", "arch": "dcnv2", "dim": 4, "hidden": [16], "dropout": 0.0, "lr": 1e-2,
                        "batch_size": 64, "epochs": 2, "evals_per_epoch": 2, "patience": 4, "device": "cpu",
                        "id_fields": ["user_id", "video_id"]},
              "eval": {"bootstrap": 20}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["feature_set"] == "F1+uid+vid"
    assert len(m["model"]["history"]) == 4 and m["model"]["best_valid_auc"] > 0.5
    for name in ["test", "test_tab1", "random"]:
        assert set(m["results"][name]) == {"is_click", "long_view", "is_like", "is_follow"}
    assert m["results"]["test"]["is_click"]["auc"] > 0.6
    assert (run_dir / "model.pt").exists()
    row = (run_dir / "log_row.md").read_text()
    assert "| Day 2 |" in row and "dcnv2(label=is_click, d=4)" in row and "| F1+uid+vid |" in row


def test_build_sequences_pointers_are_strictly_before_and_aligned_with_tensors(synthetic):
    from kurec.seq import build_sequences, load_sequences
    from kurec.tensors import build_tensors, load_encoder, load_tensors

    _, proc = synthetic
    build_tensors(proc, "F1")
    build_sequences(proc, "F1")
    ev = load_sequences(proc, "F1")
    enc = load_encoder(proc, "F1")
    log = pl.read_parquet(proc / "log.parquet", columns=["row_id", "user_id", "video_id", "time_ms"])
    assert ev["vid"].shape == ev["fb"].shape == (log.height,)
    assert (ev["fb"] >= 1).all() and (ev["tag"] > 0).all()
    assert set(ev["fb"][ev["pos_index"]].tolist()) <= {2, 4, 6, 8}  # positive stream = clicked events only
    for split in ("train", "random"):
        t = load_tensors(proc, "F1", split)
        ptr = np.load(proc / "tensors" / "F1" / f"{split}_seq.npy")
        assert ptr.shape == (t["meta"].height, 4)
        rows = t["meta"].join(log, on="row_id", how="left")
        vcol = enc["cat_fields"].index("video_id")
        for k in range(0, rows.height, 7):
            u, ts = rows["user_id"][k], rows["time_ms"][k]
            lo, hi, plo, phi = ptr[k]
            assert (ev["user"][lo:hi] == u).all() and (ev["time_ms"][lo:hi] < ts).all()
            assert lo == 0 or ev["user"][lo - 1] != u
            assert hi == ev["user"].size or ev["user"][hi] != u or ev["time_ms"][hi] >= ts
            pos = ev["pos_index"][plo:phi]
            assert (ev["user"][pos] == u).all() and (ev["time_ms"][pos] < ts).all()
            assert phi - plo == int(((ev["fb"][lo:hi] % 2) == 0).sum())  # every clicked event before the request
        # history items are encoded with the same vocabulary as the target's video_id column
        where = {r: i for i, r in enumerate(ev["row_id"].tolist())}
        own = np.array([where[r] for r in t["meta"]["row_id"].to_list()])
        assert (own >= ptr[:, 1]).all()
        np.testing.assert_array_equal(ev["vid"][own], np.asarray(t["cat"][:, vcol]))


@pytest.mark.parametrize("pooling,stream,expected_fs", [
    ("din", "clicked", "F2[clicked,N=8,aid+tag]"),
    ("none", "all", "F1+aid+tag"),
])
def test_seq_model_run_and_rebuild(synthetic, pooling, stream, expected_fs):
    from kurec.compare import random_predictions

    root, proc = synthetic
    config = {"name": f"d3_{pooling}", "stage": "Day 3", "label": "is_click", "feature_set": "F1",
              "model": {"type": "seq", "pooling": pooling, "stream": stream, "seq_len": 8, "item_fields": ["author_id", "tag_first"],
                        "dim": 4, "hidden": [16], "dropout": 0.0, "lr": 1e-2, "batch_size": 64, "epochs": 1,
                        "evals_per_epoch": 2, "patience": 4, "device": "cpu"},
              "eval": {"bootstrap": 20}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["feature_set"] == expected_fs
    assert len(m["model"]["history"]) == 2
    assert m["results"]["test"]["is_click"]["auc"] > 0.6
    row = (run_dir / "log_row.md").read_text()
    assert "| Day 3 |" in row and f"{pooling}(label=is_click, d=4)" in row
    saved = pl.read_parquet(run_dir / "pred_random.parquet")
    (run_dir / "pred_random.parquet").unlink()
    np.testing.assert_allclose(random_predictions(run_dir, proc)["p"].to_numpy(), saved["p"].to_numpy(), rtol=1e-5)


def test_mtl_run_scores_each_label_with_its_own_head(synthetic):
    from kurec.compare import compare_runs, random_predictions

    root, proc = synthetic
    config = {"name": "d4_mmoe", "stage": "Day 4", "label": "is_click", "labels": ["is_click", "long_view", "is_like"],
              "feature_set": "F1",
              "model": {"type": "mtl", "arch": "mmoe", "esmm": {"long_view": "is_click"}, "pooling": "mean", "stream": "all",
                        "seq_len": 8, "item_fields": ["tag_first"], "dim": 4, "expert_hidden": [16], "tower_hidden": [8],
                        "n_experts": 2, "dropout": 0.0, "lr": 1e-2, "batch_size": 64, "epochs": 1, "evals_per_epoch": 2,
                        "patience": 4, "device": "cpu"},
              "eval": {"bootstrap": 20}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["feature_set"] == "F2[all,N=8,tag]"
    assert {"valid_auc_0", "valid_auc_1", "valid_auc_2"} <= set(m["model"]["history"][0])
    pr = pl.read_parquet(run_dir / "pred_random.parquet")
    assert {"p", "p_is_click", "p_long_view", "p_is_like"} <= set(pr.columns)
    assert (pr["p_long_view"] <= pr["p_is_click"] + 1e-9).all()  # ESMM
    np.testing.assert_allclose(pr["p"].to_numpy(), pr["p_is_click"].to_numpy())
    from kurec.metrics import gauc
    for lab in ("is_click", "long_view", "is_like"):
        expected = gauc(pr[lab].to_numpy(), pr[f"p_{lab}"].to_numpy(), pr["user_id"].to_numpy())
        assert m["results"]["random"][lab]["gauc"] == pytest.approx(expected, nan_ok=True)
    row = (run_dir / "log_row.md").read_text()
    assert "| Day 4 |" in row and "mmoe(tasks=3, d=4)" in row
    (run_dir / "pred_random.parquet").unlink()
    np.testing.assert_allclose(random_predictions(run_dir, proc)["p_long_view"].to_numpy(), pr["p_long_view"].to_numpy(), rtol=1e-5)
    # paired comparison against a single-task run uses the multi-task run's long_view head
    single = sorted((root / "runs").glob("*_d3_din"))[-1]
    out = compare_runs(run_dir, single, proc, n_boot=20)
    s = pl.read_parquet(single / "pred_random.parquet")
    expected = (gauc(pr["long_view"].to_numpy(), pr["p_long_view"].to_numpy(), pr["user_id"].to_numpy())
                - gauc(s["long_view"].to_numpy(), s["p"].to_numpy(), s["user_id"].to_numpy()))
    assert out["long_view"]["diff"] == pytest.approx(expected)


def test_ips_run_weights_training_rows_by_inverse_video_popularity(synthetic):
    root, proc = synthetic
    config = {"name": "d5_ips", "stage": "Day 5", "label": "is_click", "feature_set": "F1",
              "model": {"type": "seq", "pooling": "mean", "stream": "all", "seq_len": 4, "item_fields": ["tag_first"],
                        "ips": {"alpha": 1.0, "clip": 3.0}, "dim": 4, "hidden": [16], "dropout": 0.0, "lr": 1e-2,
                        "batch_size": 64, "epochs": 1, "evals_per_epoch": 1, "patience": 4, "device": "cpu"},
              "eval": {"bootstrap": 0}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    m = json.loads((run_dir / "metrics.json").read_text())
    ips = m["model"]["ips"]
    assert ips["mean"] == pytest.approx(1.0, abs=1e-4) and ips["max"] <= 3.0 + 1e-6 and ips["min"] < 1.0
    assert m["feature_set"] == "F2[all,N=4,tag]"
    assert "| Day 5 |" in (run_dir / "log_row.md").read_text() and "ips" in (run_dir / "log_row.md").read_text()


def test_compare_runs_pairs_random_predictions_and_rebuilds_missing_ones(synthetic):
    from kurec.compare import compare_runs, random_predictions

    root, proc = synthetic
    base = {"label": "is_click", "feature_set": "F1", "eval": {"bootstrap": 0}}
    a = run_experiment({**base, "name": "lg", "model": {"type": "lgbm", "params": {"min_data_in_leaf": 10, "num_leaves": 15},
                                                         "num_rounds": 50, "early_stopping": 10}}, processed_dir=proc, runs_dir=root / "runs")
    b = run_experiment({**base, "name": "col", "model": {"type": "column", "column": "video_ctr_all"}}, processed_dir=proc, runs_dir=root / "runs")
    saved = pl.read_parquet(a / "pred_random.parquet")
    (a / "pred_random.parquet").unlink()
    rebuilt = random_predictions(a, proc)  # Day 1 runs have no saved predictions: rebuilt from model.txt
    np.testing.assert_allclose(rebuilt["p"].to_numpy(), saved["p"].to_numpy())
    out = compare_runs(a, b, proc, n_boot=50)
    for lab in ("is_click", "long_view"):
        m_a = json.loads((a / "metrics.json").read_text())["results"]["random"][lab]["gauc"]
        m_b = json.loads((b / "metrics.json").read_text())["results"]["random"][lab]["gauc"]
        assert out[lab]["diff"] == pytest.approx(m_a - m_b)
        assert out[lab]["lo"] <= out[lab]["diff"] <= out[lab]["hi"]
    tab1 = compare_runs(a, b, proc, n_boot=50, labels=("is_click",), set_name="test_tab1")
    m_a = json.loads((a / "metrics.json").read_text())["results"]["test_tab1"]["is_click"]["gauc"]
    m_b = json.loads((b / "metrics.json").read_text())["results"]["test_tab1"]["is_click"]["gauc"]
    assert tab1["is_click"]["diff"] == pytest.approx(m_a - m_b)


def test_deep_run_predictions_rebuild_from_model_pt(synthetic):
    from kurec.compare import random_predictions

    root, proc = synthetic
    run_dir = sorted((root / "runs").glob("*_d2_dcn"))[-1]
    saved = pl.read_parquet(run_dir / "pred_random.parquet")
    (run_dir / "pred_random.parquet").unlink()
    np.testing.assert_allclose(random_predictions(run_dir, proc)["p"].to_numpy(), saved["p"].to_numpy(), rtol=1e-5)


def test_rank_run_trains_modules_from_config_caches_tab1_and_reports_request_gauc(synthetic):
    from kurec.compare import predictions

    root, proc = synthetic
    config = {"name": "r_ple", "stage": "Module study", "label": "is_click", "labels": ["is_click", "long_view"], "feature_set": "F1",
              "model": {"type": "rank", "item_fields": ["author_id", "tag_first"], "dim": 4, "dropout": 0.0, "lr": 1e-2,
                        "batch_size": 64, "epochs": 1, "evals_per_epoch": 2, "patience": 4, "device": "cpu", "seed": 1,
                        "seq": [{"type": "din", "stream": "all", "len": 8}, {"type": "state", "ks": [4, 8]},
                                {"type": "mean", "stream": "clicked", "len": 4}],
                        "backbone": {"type": "dcn", "layers": 2},
                        "mtl": {"type": "ple", "n_experts": 2, "n_specific": 1, "expert_hidden": [16], "tower_hidden": [8]}},
              "eval": {"bootstrap": 20}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["feature_set"] == "F1+aid+tag+seq[din(all,8) state(4,8) mean(clicked,4)]"
    assert m["results"]["test"]["is_click"]["auc"] > 0.6
    tab1 = m["results"]["test_tab1"]["is_click"]
    assert "gauc_request" in tab1 and "n_requests" in tab1  # synthetic requests are single rows: value nan
    assert "gauc_request" not in m["results"]["random"]["is_click"]
    cached = pl.read_parquet(run_dir / "pred_test_tab1.parquet")
    assert {"p_is_click", "p_long_view"} <= set(cached.columns) and cached["p_is_click"].dtype == pl.Float32
    assert cached.height == m["results"]["test_tab1"]["is_click"]["n"]
    assert "rank(bb=dcn2, mtl=ple, gate=None, tasks=2, seed=1)" in (run_dir / "log_row.md").read_text()
    # rebuilt from model.pt: same scores as the cache
    (run_dir / "pred_test_tab1.parquet").unlink()
    np.testing.assert_allclose(predictions(run_dir, "test_tab1", proc)["p_long_view"].to_numpy(), cached["p_long_view"].to_numpy(), rtol=1e-5)


def test_request_ids_group_rows_by_user_and_timestamp(tmp_path):
    from kurec.train import request_ids

    pl.DataFrame({"row_id": [0, 1, 2, 3, 4], "time_ms": [5, 5, 5, 9, 9]}).write_parquet(tmp_path / "log.parquet")
    meta = pl.DataFrame({"row_id": [4, 0, 1, 2, 3], "user_id": [1, 1, 1, 2, 1]})
    r = request_ids(meta, tmp_path)
    assert r[1] == r[2] and r[0] == r[4] and len({r[0], r[1], r[3]}) == 3


def test_rank_run_with_search_based_history_and_a_user_gate(synthetic):
    from kurec.compare import predictions

    root, proc = synthetic
    config = {"name": "r_sim_gate", "stage": "Module study", "label": "is_click", "feature_set": "F1",
              "model": {"type": "rank", "item_fields": ["author_id", "tag_first"], "dim": 4, "dropout": 0.0, "lr": 1e-2,
                        "batch_size": 64, "epochs": 1, "evals_per_epoch": 1, "patience": 4, "device": "cpu",
                        "seq": [{"type": "din", "len": 4}, {"type": "din", "stream": "author", "len": 4},
                                {"type": "mean", "stream": "tag", "len": 4}],
                        "gate": {"type": "pepnet", "inputs": ["user", "dense:user_gap_s", "id:user_id"], "hidden": 8},
                        "mtl": {"type": "single", "hidden": [8]}},
              "eval": {"bootstrap": 10}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    t = proc / "tensors" / "F1"
    assert (t / "ret_events.npz").exists() and np.load(t / "train_ret.npy").shape[1] == 4
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["feature_set"] == "F1+aid+tag+seq[din(all,4) din(author,4) mean(tag,4)]"
    assert m["results"]["test"]["is_click"]["auc"] > 0.55
    assert "gate=pepnet" in (run_dir / "log_row.md").read_text()
    saved = pl.read_parquet(run_dir / "pred_random.parquet")
    (run_dir / "pred_random.parquet").unlink()
    np.testing.assert_allclose(predictions(run_dir, "random", proc)["p"].to_numpy(), saved["p"].to_numpy(), rtol=1e-5)


def test_rank_run_with_listwise_loss_and_extended_ple(synthetic):
    root, proc = synthetic
    config = {"name": "r_lw", "stage": "Module study", "label": "is_click", "labels": ["is_click", "long_view", "is_like"],
              "feature_set": "F1",
              "model": {"type": "rank", "item_fields": ["tag_first"], "dim": 4, "dropout": 0.0, "lr": 1e-2, "batch_size": 64,
                        "epochs": 1, "evals_per_epoch": 1, "patience": 4, "device": "cpu",
                        "seq": [{"type": "din", "len": 4}],
                        "mtl": {"type": "ple", "levels": 2, "groups": [[0, 1], [2]], "task_emb": [2], "n_experts": 1,
                                "expert_hidden": [8], "tower_hidden": [4]},
                        "loss": {"task_weights": [1, 1, 2], "listwise": {"weight": 0.5, "task": "is_click"}}},
              "eval": {"bootstrap": 10}}
    run_dir = run_experiment(config, processed_dir=proc, runs_dir=root / "runs")
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["results"]["test"]["is_click"]["auc"] > 0.55
    assert "+loss(listwise,task_weights)" in (run_dir / "log_row.md").read_text()
