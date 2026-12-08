"""One learning-track run. From the project root:

    D:/code/miniconda3/envs/rec/python.exe -m learn.run --name L1_shared_4t --model shared_bottom \
        --tasks is_click,long_view,is_like,is_follow

--kw passes model arguments as JSON, e.g. --kw '{"n_experts": 4, "gate_dropout": 0.1}'.
Compare two runs paired on the same users: python -m learn.compare [--set test_tab1] <baseline> <run>.
"""
import argparse
import json

from learn.train import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default="is_click,long_view,is_like,is_follow")
    ap.add_argument("--weights", default=None, help="comma-separated loss weight per task")
    ap.add_argument("--neg-rate", default=None, help="comma-separated fraction of negatives kept per task (E1.2); "
                                                     "predictions are calibrated back at evaluation")
    ap.add_argument("--select", default="first", choices=["first", "mean"],
                    help="checkpoint by valid GAUC of the first task, or the mean over tasks")
    ap.add_argument("--select-tab", type=int, default=None, help="1: compute that valid GAUC on tab 1 only (as the test set)")
    ap.add_argument("--kw", default="{}", help="model arguments as JSON")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--ids", action="store_true", help="also embed user / author / video id")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train_kw = {"epochs": a.epochs, "lr": a.lr, "batch_size": a.batch_size}
    if a.select != "first" or a.select_tab is not None:
        train_kw.update(select=a.select, select_tab=a.select_tab)
    if a.weights:
        train_kw["task_weights"] = [float(x) for x in a.weights.split(",")]
    if a.neg_rate:
        train_kw["neg_rate"] = [float(x) for x in a.neg_rate.split(",")]
    run(a.name, a.model, a.tasks.split(","), json.loads(a.kw), train_kw, ids=a.ids, seed=a.seed)
