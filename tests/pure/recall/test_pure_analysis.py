import numpy as np
import pytest

from kurec.pure.recall.analysis import bucketed_recall, hit_mask, merge, overlap, paired_bootstrap, unique_hits

N = 6
A = np.array([[0, 1, 2], [3, 4, 5]])
B = np.array([[2, 5, 0], [3, 1, 0]])
GT = np.sort(np.array([0 * N + 1, 0 * N + 5, 1 * N + 3, 1 * N + 0]))  # u0 likes {1, 5}; u1 likes {3, 0}


def test_paired_bootstrap_point_and_interval():
    a = np.array([0.5, 0.2, np.nan, 0.9])
    b = np.array([0.4, 0.2, 0.3, 0.5])
    point, lo, hi = paired_bootstrap(a, b, n_boot=500)
    assert point == pytest.approx((0.1 + 0.0 + 0.4) / 3)
    assert lo <= point <= hi
    assert paired_bootstrap(a, a) == (0.0, 0.0, 0.0)
    w = np.array([1.0, 3.0, 1.0, 0.0])
    assert paired_bootstrap(a, b, n_boot=50, weights=w)[0] == pytest.approx(0.1 / 4)


def test_bucketed_recall_by_item_and_user():
    bucket = np.array([0, 0, 0, 1, 1, 1])
    hit = hit_mask(A, GT, N, k=2)
    assert hit.tolist() == hit_mask(A, GT, N, k=2, device="cpu").tolist()
    r = bucketed_recall(hit, GT, N, bucket_of_item=bucket)
    assert r[0] == (pytest.approx(0.5), 2)   # pairs (u0,1) hit, (u1,0) missed
    assert r[1] == (pytest.approx(0.5), 2)   # (u1,3) hit, (u0,5) missed
    r = bucketed_recall(hit_mask(A, GT, N, k=3), GT, N, bucket_of_user=np.array([7, 9]))
    assert r[7] == (pytest.approx(0.5), 2) and r[9] == (pytest.approx(0.5), 2)


def test_overlap_and_unique_hits():
    assert overlap(A, B, N, k=3) == pytest.approx((2 + 1) / 6)
    assert overlap(A, B, N, k=3, device="cpu") == pytest.approx((2 + 1) / 6)
    u = unique_hits({"a": hit_mask(A, GT, N, 3), "b": hit_mask(B, GT, N, 3)})
    assert u["a"]["hits"] == 2 and u["a"]["unique"] == 1      # a: (u0,1), (u1,3); only (u0,1) is unique
    assert u["b"]["hits"] == 3 and u["b"]["unique"] == 2      # b: (u0,5), (u1,3), (u1,0)
    assert u["_union"] == {"hits": 4, "positives": 4}


def test_merge_rrf_and_quota():
    m = merge([A, B], N, k=3)
    assert m[0, 0] in (0, 2) and set(m[0].tolist()) == {0, 2, 1} or set(m[0].tolist()) == {0, 2, 5}
    assert m[1, 0] == 3                                        # rank 0 in both lists
    q = merge([A, B], N, k=3, quotas=[1, 2])
    assert set(q[0].tolist()) == {0, 2, 5}                     # first of A, first two of B
    assert set(q[1].tolist()) == {3, 1} | {q[1, 2]} and q[1, 0] == 3
