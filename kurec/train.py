"""config -> train -> evaluate -> runs/<timestamp>_<name>/{config.json, metrics.json, log.txt, log_row.md, model.txt|model.pt, ...}."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch

from kurec.config import PROCESSED_DIR, RUNS_DIR
from kurec.features import FEATURE_SETS, LABELS_EVAL, load_split
from kurec.metrics import evaluate
from kurec.models import deep, din, lgbm, mtl, rank
from kurec.seq import RETRIEVAL_KEYS, build_retrieval, build_sequences, load_retrieval, load_sequences
from kurec.split import SPLIT_CODES, SPLIT_NAMES
from kurec.tensors import ID_FIELDS, ChunkStream, build_tensors, load_encoder, load_tensors, tensor_dir

EVAL_SETS = {  # name: (split codes, tab filter)
    "test": ([SPLIT_CODES["test"]], None),
    "test_tab1": ([SPLIT_CODES["test"]], 1),
    "random": ([SPLIT_CODES["random"]], None),
}
ID_SHORT = {"user_id": "uid", "author_id": "aid", "video_id": "vid", "tag_first": "tag"}
ITEM_FIELDS = ["video_id", "author_id", "tag_first"]  # sequence item fields, in this order
EVENT_ARRAY = {"video_id": "vid", "author_id": "aid", "tag_first": "tag"}  # kurec.seq event-store names
SEQ_PTR_COLS = {"all": [0, 1], "clicked": [2, 3]}  # columns of <split>_seq.npy
# a rank model gets every pointer column and each sequence module picks its stream: <split>_seq.npy (all, clicked)
# then, if a module reads a search-based stream, <split>_ret.npy (author, tag; kurec.seq.build_retrieval)
RANK_PTR_COLS = {"all": (0, 1), "clicked": (2, 3), "author": (4, 5), "tag": (6, 7)}
DEEP_TYPES = ("deep", "seq", "mtl", "rank")


class Logger:
    def __init__(self, path: Path):
        self.path = path
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        line = f"[{time.time() - self.t0:7.1f}s] {msg}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _column_scorer(column: str):
    def score(X, names):
        return X[:, names.index(column)].astype(np.float64)
    return score


def feature_set_label(config: dict) -> str:
    """Feature set as logged: the base set plus any id embeddings the deep model adds (F1+uid+aid+vid);
    sequence runs are F2[stream,N=seq_len,items], or F1+items for the target-only control (pooling none)."""
    m, fs = config["model"], config.get("feature_set", "F1")
    if m["type"] == "rank":
        items = "+".join(ID_SHORT[f] for f in ITEM_FIELDS if f in m.get("item_fields", ITEM_FIELDS))
        mods = [s["type"] + (f"({s.get('stream', 'all')},{s.get('len', 10)})" if "len" in s else
                             f"({','.join(map(str, s.get('ks', [])))})" if s["type"] == "state" else "") for s in m.get("seq", [])]
        return f"{fs}+{items}" + (f"+seq[{' '.join(mods)}]" if mods else "")
    if m["type"] in ("seq", "mtl"):
        items = [f for f in ITEM_FIELDS if f in m.get("item_fields", ITEM_FIELDS)]
        if m.get("pooling", "din") == "none":
            return fs + "".join(f"+{ID_SHORT[f]}" for f in items)
        return f"F2[{m.get('stream', 'all')},N={m.get('seq_len', 50)},{'+'.join(ID_SHORT[f] for f in items)}]"
    ids = m.get("id_fields", []) if m["type"] == "deep" else []
    return fs + "".join(f"+{ID_SHORT[i]}" for i in ID_FIELDS if i in ids)


def _matrix_predictor(processed_dir: Path, names: list[str], scorer):
    def predict_set(splits, tab):
        X, meta = load_split(processed_dir, splits, names)
        if tab is not None:
            keep = (meta["tab"] == tab).to_numpy()
            X, meta = X[keep], meta.filter(pl.Series(keep))
        return scorer(X, names), meta
    return predict_set


def _deep_setup(config: dict, processed_dir: Path, log=print):
    """Encoder, the categorical columns this run uses, the sequence-pointer columns (None for plain deep models)
    and a freshly built model. deep: base fields + chosen id fields. seq: base fields (no ids) + target item fields."""
    fs, m = config.get("feature_set", "F1"), config["model"]
    if not (tensor_dir(processed_dir, fs) / "encoder.json").exists():
        log(f"building tensors for {fs}")
        build_tensors(processed_dir, fs)
    enc = load_encoder(processed_dir, fs)
    kw = dict(seed=m.get("seed", 0), dim=m.get("dim", 16), hidden=m.get("hidden", [512, 256, 128]),
              dropout=m.get("dropout", 0.1), n_cross=m.get("n_cross", 3))
    if m["type"] == "deep":
        ids = m.get("id_fields", [])
        cols = [i for i, f in enumerate(enc["cat_fields"]) if f not in ID_FIELDS or f in ids]
        model = deep.build_model(m["arch"], [enc["cardinalities"][i] for i in cols], len(enc["dense"]), **kw)
        return enc, cols, None, model
    if not (tensor_dir(processed_dir, fs) / "seq_events.npz").exists():
        log(f"building sequences for {fs}")
        build_sequences(processed_dir, fs)
    items = [f for f in ITEM_FIELDS if f in m.get("item_fields", ITEM_FIELDS)]
    base = [i for i, f in enumerate(enc["cat_fields"]) if f not in ID_FIELDS]
    item_cols = [enc["cat_fields"].index(f) for f in items]
    if m["type"] == "rank":
        gate_cols = [enc["cat_fields"].index(f) for f in rank.gate_id_fields(m)]
        ptr = "rank+ret" if _uses_retrieval(m) else "rank"
        return enc, base + item_cols + gate_cols, ptr, _rank_model(config, enc, base, item_cols, gate_cols, items, processed_dir)
    stream = m.get("stream", "all")
    ev = load_sequences(processed_dir, fs)
    hist_items = np.stack([ev[EVENT_ARRAY[f]] for f in items], axis=1)
    hist_fb = ev["fb"]
    if stream == "clicked":
        hist_items, hist_fb = hist_items[ev["pos_index"]], hist_fb[ev["pos_index"]]
    del ev
    seq_kw = dict(pooling=m.get("pooling", "din"), seq_len=m.get("seq_len", 50), attn_hidden=m.get("attn_hidden", [64, 32]),
                  seed=kw["seed"], dim=kw["dim"], dropout=kw["dropout"], n_cross=kw["n_cross"])
    args = ([enc["cardinalities"][i] for i in base], len(enc["dense"]), [enc["cardinalities"][i] for i in item_cols], hist_items, hist_fb)
    if m["type"] == "seq":
        model = din.build_model(*args, hidden=kw["hidden"], **seq_kw)
    else:
        tasks = config["labels"]
        esmm = {tasks.index(c): tasks.index(par) for c, par in m.get("esmm", {}).items()}
        model = mtl.build_model(*args, n_tasks=len(tasks), arch=m.get("arch", "mmoe"), esmm=esmm,
                                expert_hidden=m.get("expert_hidden", [512, 256]), tower_hidden=m.get("tower_hidden", [128]),
                                n_experts=m.get("n_experts", 4), n_specific=m.get("n_specific", 1), **seq_kw)
    return enc, base + item_cols, SEQ_PTR_COLS[stream], model


def task_labels(config: dict) -> list[str] | None:
    """Labels a multi-task model is trained on (one logit each), None for a single-task model."""
    m = config["model"]
    if m["type"] == "mtl" or (m["type"] == "rank" and (m.get("mtl") or {}).get("type", "single") != "single"):
        return config["labels"]
    return None


def _uses_retrieval(m: dict) -> bool:
    return any(s.get("stream", "all") in RETRIEVAL_KEYS for s in m.get("seq", []))


def _rank_model(config: dict, enc: dict, base: list[int], item_cols: list[int], gate_cols: list[int], items: list[str],
                processed_dir: Path):
    """kurec.models.rank: the event store holds the streams the sequence modules read (all; clicked = positives only;
    author / tag = the events reordered for search-based histories)."""
    m, fs = config["model"], config.get("feature_set", "F1")
    ev = load_sequences(processed_dir, fs)
    all_items = np.stack([ev[EVENT_ARRAY[f]] for f in items], axis=1)
    events = {"all": {"items": all_items, "fb": ev["fb"], "time": ev["time_ms"]}}
    streams = {s.get("stream", "all") for s in m.get("seq", [])}
    if "clicked" in streams:
        pos = ev["pos_index"]
        events["clicked"] = {"items": all_items[pos], "fb": ev["fb"][pos], "time": ev["time_ms"][pos]}
    if _uses_retrieval(m):
        if not (tensor_dir(processed_dir, fs) / "ret_events.npz").exists():
            build_retrieval(processed_dir, fs)
        ret = load_retrieval(processed_dir, fs)
        for stream in streams & set(RETRIEVAL_KEYS):
            perm = ret[f"perm_{stream}"]
            events[stream] = {"items": all_items[perm], "fb": ev["fb"][perm], "time": ev["time_ms"][perm]}
        del ret
    del ev
    spec = {k: m[k] for k in ("dim", "dropout", "seq", "gate", "backbone", "mtl") if k in m}
    tasks = task_labels(config)
    if tasks and (spec.get("mtl") or {}).get("esmm"):
        spec["mtl"] = {**spec["mtl"], "esmm": {tasks.index(c): tasks.index(p) for c, p in spec["mtl"]["esmm"].items()}}
    return rank.build_model([enc["cat_fields"][i] for i in base], [enc["cardinalities"][i] for i in base], len(enc["dense"]),
                            [enc["cardinalities"][i] for i in item_cols], events, spec, n_tasks=len(tasks) if tasks else 1,
                            seed=m.get("seed", 0), ptr_cols=RANK_PTR_COLS, dense_names=enc["dense"],
                            gate_id_cardinalities={enc["cat_fields"][i]: enc["cardinalities"][i] for i in gate_cols})


def _seq_ptr(processed_dir: Path, fs: str, split: str, ptr_cols) -> list[np.ndarray]:
    """[] for plain deep models, else the [n, 2] (lo, hi) pointers of the chosen stream, row-aligned with the tensors."""
    if ptr_cols is None:
        return []
    d = tensor_dir(processed_dir, fs)
    if isinstance(ptr_cols, str):  # rank models: every column ("rank+ret" adds the search-based streams)
        p = np.load(d / f"{split}_seq.npy")
        if ptr_cols == "rank+ret":
            p = np.concatenate([p, np.load(d / f"{split}_ret.npy")], axis=1)
        return [np.ascontiguousarray(p)]
    return [np.ascontiguousarray(np.load(d / f"{split}_seq.npy")[:, ptr_cols])]


def _deep_predictor(model, cols: list[int], ptr_cols, config: dict, processed_dir: Path):
    fs, device = config.get("feature_set", "F1"), config["model"].get("device")

    def predict_set(splits, tab):
        split = SPLIT_NAMES[splits[0]]
        t = load_tensors(processed_dir, fs, split)
        meta = t["meta"]
        keep = np.ones(meta.height, dtype=bool) if tab is None else (meta["tab"] == tab).to_numpy()
        extra = [x[keep] for x in _seq_ptr(processed_dir, fs, split, ptr_cols)]
        p = deep.predict(model, np.asarray(t["cat"])[keep][:, cols], np.asarray(t["dense"])[keep], *extra, device=device)
        return p, meta.filter(pl.Series(keep))
    return predict_set


def _fit_deep(config: dict, processed_dir: Path, run_dir: Path, log) -> tuple[dict, callable]:
    fs, label, m = config.get("feature_set", "F1"), config["label"], config["model"]
    enc, cols, ptr_cols, model = _deep_setup(config, processed_dir, log)
    tasks = task_labels(config)
    lab = [LABELS_EVAL.index(t) for t in tasks] if tasks else LABELS_EVAL.index(label)
    seed = m.get("seed", 0)
    tr = load_tensors(processed_dir, fs, "train")
    ips = m.get("ips")  # IPS with a popularity propensity (docs/DEBIAS.zh-CN.md §3); None = unweighted
    weight = None if ips is None else deep.popularity_weights(tr["meta"]["video_id"].to_numpy(), ips.get("alpha", 0.5), ips.get("clip", 10.0))
    loss = dict(m.get("loss") or {})  # multi-task loss options and the in-request listwise term (kurec.models.deep.fit)
    groups, chunk = None, 1 << 20
    if loss.get("listwise"):
        lw = dict(loss["listwise"])
        lw["task"] = tasks.index(lw.get("task", label)) if tasks else 0
        loss["listwise"] = lw
        groups, chunk = request_ids(tr["meta"], processed_dir), tr["cat"].shape[0]  # one chunk: a request's rows are spread
    stream = ChunkStream(tr["cat"], tr["dense"], tr["y"], batch_size=m.get("batch_size", 4096), chunk_rows=chunk, seed=seed,
                         cat_cols=cols, extra=_seq_ptr(processed_dir, fs, "train", ptr_cols), weight=weight, groups=groups)
    va = load_tensors(processed_dir, fs, "valid", mmap=False)
    valid = (np.ascontiguousarray(va["cat"][:, cols]), va["dense"], va["y"][:, lab], *_seq_ptr(processed_dir, fs, "valid", ptr_cols))
    log(f"train rows {tr['cat'].shape[0]}, fields {len(cols)}, dense {len(enc['dense'])}, steps/epoch {stream.steps_per_epoch}, "
        f"pos_rate={np.round(valid[2].mean(0), 4)} (valid)")
    model, info = deep.fit(model, stream, valid, label_col=lab, lr=m.get("lr", 1e-3), epochs=m.get("epochs", 3),
                           evals_per_epoch=m.get("evals_per_epoch", 4), patience=m.get("patience", 4),
                           weight_decay=m.get("weight_decay", 0.0), device=m.get("device"), log_fn=log, loss=loss)
    if weight is not None:
        info["ips"] = {**ips, "mean": float(weight.mean()), "max": float(weight.max()), "min": float(weight.min())}
        log(f"ips weights: {info['ips']}")
    del tr, va, valid, stream, weight
    log(f"{m.get('arch', m.get('pooling'))} best valid_auc={info['best_valid_auc']:.4f} at epoch {info['best_epoch']} "
        f"({info['n_params']:,} params, {info['train_seconds']:.0f}s)")
    torch.save(model.state_dict(), run_dir / "model.pt")
    return info, _deep_predictor(model, cols, ptr_cols, config, processed_dir)


def load_predictor(run_dir: Path, processed_dir: Path = PROCESSED_DIR):
    """Rebuild predict_set(splits, tab) -> (p, meta) from a finished run's config.json + model.txt / model.pt."""
    config = json.loads((Path(run_dir) / "config.json").read_text())
    m = config["model"]
    if m["type"] == "column":
        return _matrix_predictor(processed_dir, [m["column"]], _column_scorer(m["column"]))
    if m["type"] == "lgbm":
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(Path(run_dir) / "model.txt"))  # saved at best_iteration
        names, _ = FEATURE_SETS[config.get("feature_set", "F1")]
        return _matrix_predictor(processed_dir, names, lambda X, _names: lgbm.predict(booster, X))
    if m["type"] in DEEP_TYPES:
        _, cols, ptr_cols, model = _deep_setup(config, processed_dir)
        model.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=True))
        return _deep_predictor(model, cols, ptr_cols, config, processed_dir)
    raise ValueError(f"unknown model type {m['type']!r}")


def label_scores(config: dict, p: np.ndarray) -> dict[str, np.ndarray]:
    """Score used for each evaluated label: a multi-task run ([n, tasks]) scores a label with its own head and labels it
    was not trained on with the primary label's head; a single-task run uses its one score for every label."""
    if p.ndim == 1:
        return {lab: p for lab in LABELS_EVAL}
    tasks = config["labels"]
    return {lab: p[:, tasks.index(lab if lab in tasks else config["label"])] for lab in LABELS_EVAL}


def prediction_frame(meta: pl.DataFrame, p: np.ndarray, config: dict | None = None) -> pl.DataFrame:
    """row_id, user_id, labels, p (primary score) and, for multi-task runs, p_<label> per trained label."""
    df = meta.select("row_id", "user_id", *LABELS_EVAL)
    if p.ndim == 1:
        return df.with_columns(p=pl.Series(p, dtype=pl.Float64))
    scores = label_scores(config, p)
    return df.with_columns(p=pl.Series(scores[config["label"]], dtype=pl.Float64),
                           **{f"p_{lab}": pl.Series(scores[lab], dtype=pl.Float64) for lab in config["labels"]})


CACHED_SETS = ("random", "test_tab1")


def write_predictions(df: pl.DataFrame, path: Path) -> None:
    """Scores as float32 (test tab 1 has 2.8M rows; the cache is ~30 MB per run)."""
    df.with_columns(pl.col("^p.*$").cast(pl.Float32)).write_parquet(path)


def request_ids(meta: pl.DataFrame, processed_dir: Path = PROCESSED_DIR) -> np.ndarray:
    """One id per (user_id, time_ms) = per request, row-aligned with meta (for GAUC grouped by request)."""
    times = pl.read_parquet(Path(processed_dir) / "log.parquet", columns=["row_id", "time_ms"])
    j = meta.select("row_id", "user_id").join(times, on="row_id", how="left", maintain_order="left")
    return j.select(pl.struct("user_id", "time_ms").rank("dense")).to_series().to_numpy()


def _nan_to_none(d):
    if isinstance(d, dict):
        return {k: _nan_to_none(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_nan_to_none(v) for v in d]
    if isinstance(d, float) and np.isnan(d):
        return None
    return d


def run_experiment(config: dict, processed_dir: Path = PROCESSED_DIR, runs_dir: Path = RUNS_DIR) -> Path:
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{config['name']}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    log = Logger(run_dir / "log.txt")
    label = config["label"]
    names, categorical = FEATURE_SETS[config.get("feature_set", "F1")]
    model_cfg = config["model"]
    model_info: dict = {"type": model_cfg["type"]}

    if model_cfg["type"] == "column":
        names = [model_cfg["column"]]
        predict_set = _matrix_predictor(processed_dir, names, _column_scorer(model_cfg["column"]))
    elif model_cfg["type"] == "lgbm":
        cats = [c for c in categorical if c in names]
        params = model_cfg.get("params")
        X_tr, meta_tr = load_split(processed_dir, [SPLIT_CODES["train"]], names)
        y_tr = meta_tr[label].to_numpy()
        log(f"train matrix {X_tr.shape}, pos_rate={y_tr.mean():.4f}")
        ds_tr = lgbm.make_dataset(X_tr, y_tr, names, cats, params)
        del X_tr, meta_tr  # binned copy only from here on
        X_va, meta_va = load_split(processed_dir, [SPLIT_CODES["valid"]], names)
        y_va = meta_va[label].to_numpy()
        log(f"valid matrix {X_va.shape}, pos_rate={y_va.mean():.4f}")
        ds_va = lgbm.make_dataset(X_va, y_va, names, cats, params, reference=ds_tr)
        del X_va, meta_va
        booster, info = lgbm.fit(ds_tr, ds_va, params=params, num_rounds=model_cfg.get("num_rounds", 2000),
                                 early_stopping=model_cfg.get("early_stopping", 50), log_fn=log)
        del ds_tr, ds_va
        booster.save_model(str(run_dir / "model.txt"))
        imp = lgbm.importance(booster)
        (run_dir / "importance.csv").write_text("feature,gain\n" + "\n".join(f"{n},{g:.1f}" for n, g in imp))
        model_info.update(info)
        model_info["top_features"] = imp[:30]
        predict_set = _matrix_predictor(processed_dir, names, lambda X, _names: lgbm.predict(booster, X))
    elif model_cfg["type"] in DEEP_TYPES:
        info, predict_set = _fit_deep(config, processed_dir, run_dir, log)
        model_info.update(info)
    else:
        raise ValueError(f"unknown model type {model_cfg['type']!r}")

    bootstrap = int(config.get("eval", {}).get("bootstrap", 1000))
    results: dict = {}
    full: dict = {}  # splits -> (p, meta) of the unfiltered set: test tab 1 is filtered from test, not re-predicted
    for set_name, (splits, tab) in EVAL_SETS.items():
        key = tuple(splits)
        if key not in full:
            full[key] = predict_set(splits, None)
        p, meta = full[key]
        if tab is not None:
            keep = (meta["tab"] == tab).to_numpy()
            p, meta = p[keep], meta.filter(pl.Series(keep))
        scores = label_scores(config, p)
        req = None if set_name == "random" else request_ids(meta, processed_dir)  # random: one video per request
        results[set_name] = {
            lab: evaluate(meta[lab].to_numpy(), scores[lab], meta["user_id"].to_numpy(), bootstrap=bootstrap if set_name == "random" else 0,
                          request=req)
            for lab in LABELS_EVAL
        }
        if set_name in CACHED_SETS:  # kept so any two runs (or seed-averaged variants) can be compared paired (kurec/compare.py)
            write_predictions(prediction_frame(meta, p, config), run_dir / f"pred_{set_name}.parquet")
        log(f"{set_name}: n={meta.height} " + " ".join(f"gauc[{lab}]={results[set_name][lab]['gauc']:.4f}" for lab in ("is_click", "long_view")))
        del meta, p
    del full

    metrics = _nan_to_none({"run_id": run_id, "label": label, "feature_set": feature_set_label(config),
                            "model": model_info, "results": results, "seconds": time.time() - log.t0})
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (run_dir / "log_row.md").write_text(log_row(metrics, config) + "\n")
    log("done")
    return run_dir


def _f(x) -> str:
    return "nan" if x is None else f"{x:.4f}"


def log_row(metrics: dict, config: dict) -> str:
    r = metrics["results"]
    rnd = r["random"]["is_click"]
    ci = f" [{_f(rnd['gauc_lo'])}, {_f(rnd['gauc_hi'])}]" if rnd.get("gauc_lo") is not None else ""
    click = f"{_f(r['test']['is_click']['gauc'])} / {_f(r['test_tab1']['is_click']['gauc'])} / {_f(rnd['gauc'])}{ci}"
    lv = f"{_f(r['test']['long_view']['gauc'])} / {_f(r['test_tab1']['long_view']['gauc'])} / {_f(r['random']['long_view']['gauc'])}"
    m = config["model"]
    if m["type"] == "column":
        desc = m["column"]
    elif m["type"] in ("deep", "seq"):
        desc = f"{m.get('arch', m.get('pooling', 'din'))}(label={config['label']}, d={m.get('dim', 16)})"
        if m.get("ips"):
            desc += f"+ips(alpha={m['ips'].get('alpha', 0.5)}, clip={m['ips'].get('clip', 10.0)})"
    elif m["type"] == "mtl":
        desc = f"{m.get('arch', 'mmoe')}(tasks={len(config['labels'])}, d={m.get('dim', 16)})"
    elif m["type"] == "rank":
        bb, head = m.get("backbone") or {"type": "dcn"}, m.get("mtl") or {"type": "single"}
        desc = (f"rank(bb={bb['type']}{bb.get('layers', '')}, mtl={head['type']}, gate={(m.get('gate') or {}).get('type')}, "
                f"tasks={len(task_labels(config) or [config['label']])}, seed={m.get('seed', 0)})")
        if m.get("loss"):
            desc += f"+loss({','.join(sorted(m['loss']))})"
    else:
        desc = f"lgbm(label={config['label']})"
    secs = metrics["model"].get("train_seconds", 0.0)
    stage = config.get("stage", "Day 1")
    return (f"| | {datetime.now():%Y-%m-%d} | {metrics['run_id']} | {stage} | {config['name']}: {desc} | {metrics['feature_set']} "
            f"| {click} | {lv} | {_f(r['test']['is_click']['logloss'])} | {secs:.0f}s | |")
