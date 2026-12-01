"""Public next-item benchmark: rank metrics and the leave-one-out evaluation (kurec/pure/nextitem/evaluate.py)."""
import numpy as np
import torch

from kurec.metrics import rank_metrics
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.evaluate import evaluate, ranks_from_scores, summarize
from test_pure_next_data import _arrays


def test_rank_metrics_per_row():
    m = rank_metrics(np.array([1, 10, 11, 50, 51, 3000]), ks=(10, 50), cap=2500)
    assert m["hr@10"].tolist() == [1, 1, 0, 0, 0, 0]
    assert m["hr@50"].tolist() == [1, 1, 1, 1, 0, 0]
    np.testing.assert_allclose(m["ndcg@10"], [1, 1 / np.log2(11), 0, 0, 0, 0])
    np.testing.assert_allclose(m["ndcg@50"][2:4], [1 / np.log2(12), 1 / np.log2(51)])
    np.testing.assert_allclose(m["mrr"], [1, 1 / 10, 1 / 11, 1 / 50, 1 / 51, 1 / 2501])  # beyond the cap counts as cap + 1


def test_rank_counts_items_scored_above_the_target():
    scores = torch.tensor([[9.0, 0.1, 0.5, 0.3, 0.9, 0.2]])  # column 0 is the padding id and never counts
    assert ranks_from_scores(scores, torch.tensor([3]), torch.zeros(1, 2, dtype=torch.long)).tolist() == [3]


def test_rank_removes_history_items_and_fails_a_target_that_is_in_its_history():
    scores = torch.tensor([[0.0, 0.1, 0.5, 0.3, 0.9, 0.2], [0.0, 0.1, 0.5, 0.3, 0.9, 0.2]])
    hist = torch.tensor([[4, 0], [3, 2]])
    assert ranks_from_scores(scores, torch.tensor([3, 3]), hist).tolist() == [2, 6]  # 6 = number of items + 1


def test_rank_counts_ties_against_the_target():
    scores = torch.tensor([[0.0, 0.3, 0.3, 0.3, 0.1, 0.9]])
    assert ranks_from_scores(scores, torch.tensor([2]), torch.zeros(1, 1, dtype=torch.long)).tolist() == [4]


class _Stub:
    """Scores every item by its id, so the rank of item i among the 5 items is 6 - i before the history is removed."""

    cfg = {"max_len": 3}

    def __init__(self):
        self.seen = []

    def eval(self):
        return self

    def score(self, w):
        self.seen.append({k: v.clone() for k, v in w.items()})
        return torch.arange(6, dtype=torch.float32).repeat(w["item"].shape[0], 1)


def test_evaluate_ranks_the_last_row_of_each_window_against_all_items():
    d, m = SeqData(_arrays()), _Stub()
    ranks = evaluate(m, d, drop=0, batch=8)
    # user 3: target 5, nothing above it. user 7: target 1 is among the 3 rows before it (items 1, 4, 5), so it fails.
    assert ranks.tolist() == [1, 6]
    assert m.seen[0]["item"].tolist() == [[2, 3, 4, 5], [1, 4, 5, 1]]
    ranks = evaluate(m, d, drop=1, batch=1)  # validation target = the second-to-last row
    # user 3: target 4, item 5 above it. user 7: target 5, history [3, 1, 4].
    assert ranks.tolist() == [2, 1]


def test_summarize_averages_the_capped_metrics():
    s = summarize(np.array([1, 3, 20, 4000]))
    assert s["hr@10"] == 0.5 and s["hr@50"] == 0.75
    np.testing.assert_allclose(s["ndcg@10"], (1 + 0.5) / 4)
    np.testing.assert_allclose(s["mrr"], (1 + 1 / 3 + 1 / 20 + 1 / 2501) / 4)
