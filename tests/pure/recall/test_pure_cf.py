import numpy as np
import polars as pl
import pytest
import torch

from kurec.pure.recall.cf import click_matrix, itemcf_sim, popularity, swing_sim, trigger_matrix, usercf_scorer
from kurec.pure.snapshot import EventIndex

# users x items: u0 {0,1}, u1 {0,1,2}, u2 {2}, u3 {0}
U = [0, 0, 1, 1, 1, 2, 3]
I = [0, 1, 0, 1, 2, 2, 0]


def _x():
    return click_matrix(U, I, 4, 3, device="cpu")


def test_itemcf_cosine_without_iuf():
    sim = itemcf_sim(_x(), iuf=False, alpha=0.5)
    # co(0,1) = 2, n0 = 3, n1 = 2 -> 2 / sqrt(6)
    assert sim[0, 1].item() == pytest.approx(2 / np.sqrt(6))
    assert sim[0, 0].item() == 0.0
    assert torch.allclose(sim, sim.T)


def test_itemcf_alpha_penalises_popular_candidate_and_shrink_and_topk():
    sim = itemcf_sim(_x(), iuf=False, alpha=1.0)
    assert sim[1, 0].item() == pytest.approx(2 / 3)   # candidate 0 has 3 clicks
    assert sim[0, 1].item() == pytest.approx(2 / 2)   # candidate 1 has 2 clicks
    sh = itemcf_sim(_x(), iuf=False, alpha=0.5, shrink=2.0)
    assert sh[0, 1].item() == pytest.approx(2 / np.sqrt(6) * 2 / 4)
    top1 = itemcf_sim(_x(), iuf=False, alpha=0.5, topk=1)
    assert (top1 > 0).sum(1).tolist() == [1, 1, 1]


def test_itemcf_iuf_downweights_active_users():
    sim = itemcf_sim(_x(), iuf=True, alpha=0.5)
    c01 = 1 / np.log(3) + 1 / np.log(4)
    assert sim[0, 1].item() == pytest.approx(c01 / np.sqrt(6), rel=1e-5)


def test_swing_needs_two_common_users():
    sim = swing_sim(_x(), alpha=1.0)
    # items 0 and 1 share u0, u1 with 2 common items: 2 ordered pairs * 1/(1+2) * 1/sqrt(2*3)
    assert sim[0, 1].item() == pytest.approx(2 / 3 / np.sqrt(6), rel=1e-5)
    assert sim[0, 2].item() == 0.0  # only u1 clicked both


def test_trigger_matrix_recent_and_decay():
    ev = pl.DataFrame({"u": [0, 0, 0, 1], "i": [0, 1, 2, 2], "time_ms": [0, 86400_000, 2 * 86400_000, 5 * 86400_000]})
    ix = EventIndex(ev, n_users=2)
    t = 3 * 86400_000
    w = trigger_matrix(ix, t, 2, 3, n_recent=2, half_life_days=1.0, device="cpu")
    assert w[0].tolist() == pytest.approx([0.0, 0.25, 0.5])
    assert w[1].tolist() == [0.0, 0.0, 0.0]  # the click of user 1 is after t
    assert trigger_matrix(ix, t, 2, 3, device="cpu")[0].tolist() == [1.0, 1.0, 1.0]


def test_popularity_decay():
    p = popularity([0, 0], [1, 1], [0, 86400_000], n_items=3, t_ref=86400_000, half_life_days=1.0)
    assert p.tolist() == pytest.approx([0.0, 1.5, 0.0])


def test_usercf_scores_items_of_nearest_neighbour():
    x = _x()
    score = usercf_scorer(x, x, k=1, iif=False)
    s = score(torch.tensor([0]))
    # nearest neighbour of u0 is u1 (cos = 2/sqrt(6)); u1 clicked item 2
    assert s[0, 2].item() == pytest.approx(2 / np.sqrt(6), rel=1e-5)
