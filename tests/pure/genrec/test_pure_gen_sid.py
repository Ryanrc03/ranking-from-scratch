"""Semantic IDs: residual k-means, unique codes, statistics and the prefix tables (kurec/pure/genrec/sid.py)."""
import numpy as np
import pytest
import torch

from kurec.pure.genrec.sid import kmeans, make_unique, prefix_tables, prepare, purity, random_codes, rq_kmeans, rq_vae, sid_stats
from kurec.pure.genrec.text import clean_caption, item_text


def _blobs(seed=0, per=40, d=8, spread=0.05):
    g = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[4.0] * d, [-4.0] * d, [4.0, -4.0] * (d // 2)])
    x = torch.cat([c + spread * torch.randn(per, d, generator=g) for c in centers])
    return x, torch.arange(3).repeat_interleave(per)


def test_kmeans_separates_well_separated_blobs():
    x, label = _blobs()
    centers, assign = kmeans(x, 3, iters=20, seed=0)
    assert centers.shape == (3, 8)
    for c in range(3):  # each blob lands in one cluster, and the three clusters differ
        assert assign[label == c].unique().numel() == 1
    assert assign.unique().numel() == 3


def test_kmeans_leaves_no_cluster_empty_when_points_allow():
    x = torch.randn(50, 4, generator=torch.Generator().manual_seed(1))
    _, assign = kmeans(x, 16, iters=10, seed=0)
    assert assign.unique().numel() == 16


def test_rq_kmeans_residual_error_falls_with_every_level():
    x = torch.randn(400, 6, generator=torch.Generator().manual_seed(2))
    codes, books = rq_kmeans(x, levels=3, k=8, iters=20, seed=0)
    assert codes.shape == (400, 3) and codes.dtype == torch.long
    assert int(codes.min()) >= 0 and int(codes.max()) < 8
    err, recon = [], torch.zeros_like(x)
    for lv in range(3):
        recon = recon + books[lv][codes[:, lv]]
        err.append(float(((x - recon) ** 2).sum(1).mean()))
    assert err[0] > err[1] > err[2]
    again, _ = rq_kmeans(x, levels=3, k=8, iters=20, seed=0)
    assert torch.equal(codes, again)


def test_make_unique_changes_only_the_last_level_and_removes_collisions():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(30, 4, generator=g)
    x = torch.cat([x, x[:10]])  # ten exact duplicates: they collide at every level
    codes, books = rq_kmeans(x, levels=3, k=16, iters=10, seed=0)
    assert len({tuple(r) for r in codes.tolist()}) < 40
    fixed = make_unique(codes, x, books)
    assert torch.equal(fixed[:, :2], codes[:, :2])
    assert len({tuple(r) for r in fixed.tolist()}) == 40


def test_make_unique_keeps_codes_that_were_already_unique():
    codes = torch.tensor([[0, 0], [0, 1], [1, 0]])
    books = [torch.eye(2), torch.eye(2)]
    x = torch.stack([books[0][a] + books[1][b] for a, b in codes.tolist()])
    assert torch.equal(make_unique(codes, x, books), codes)


def test_make_unique_fails_when_a_prefix_holds_more_items_than_codes():
    x = torch.zeros(5, 2)
    codes = torch.zeros(5, 2, dtype=torch.long)
    with pytest.raises(ValueError):
        make_unique(codes, x, [torch.zeros(4, 2), torch.zeros(4, 2)])


def test_random_codes_are_unique_and_seeded():
    a, b = random_codes(200, levels=2, k=16, seed=0), random_codes(200, levels=2, k=16, seed=0)
    assert torch.equal(a, b) and a.shape == (200, 2)
    assert len({tuple(r) for r in a.tolist()}) == 200
    assert not torch.equal(a, random_codes(200, levels=2, k=16, seed=1))


def test_sid_stats_counts_collisions_and_code_usage():
    codes = torch.tensor([[0, 0], [0, 0], [0, 1], [1, 3], [1, 3], [1, 3]])
    s = sid_stats(codes, k=4)
    assert s["items"] == 6 and s["unique"] == 3
    assert s["collision_rate"] == pytest.approx(5 / 6)  # items that share their full code with another item
    assert s["largest_group"] == 3
    assert s["used"] == [2, 3]  # level 0 uses codes {0, 1}, level 1 uses {0, 1, 3}
    assert s["perplexity"][0] == pytest.approx(2.0)  # 3 / 3 split over two codes
    assert s["prefixes"] == [2, 3]  # distinct prefixes of depth 1 and 2


def test_prefix_tables_walk_from_the_root_to_each_item():
    codes = torch.tensor([[2, 0], [2, 1], [0, 1], [3, 3]])  # items 1..4
    t = prefix_tables(codes, k=4)
    assert t["n_prefix"] == [1, 3]  # the root, then the three first codes in use
    assert t["allowed"][0].tolist() == [[True, False, True, True]]
    node = torch.zeros(4, dtype=torch.long)
    for lv in range(2):
        assert bool(t["allowed"][lv][node, codes[:, lv]].all())
        node = t["child"][lv][node, codes[:, lv]]
    assert node.tolist() == [1, 2, 3, 4]  # the last level leads to the item id (1-based, 0 pads)
    assert t["child"][0][0, 1] == -1 and not t["allowed"][0][0, 1]
    assert t["item_prefix"][1].tolist() == t["child"][0][0, codes[:, 0]].tolist()  # depth-1 node of each item
    assert t["item_prefix"][0].tolist() == [0, 0, 0, 0]


def test_prefix_tables_reject_duplicate_codes():
    with pytest.raises(ValueError):
        prefix_tables(torch.tensor([[1, 1], [1, 1]]), k=4)


def test_clean_caption_drops_mentions_and_keeps_hashtags():
    assert clean_caption(" #奇皇后 太后下跪 #韩剧  @极速版通知小助手(O40300158)  @快手平台帐号(O90041)") == "#奇皇后 太后下跪 #韩剧"
    assert clean_caption(None) == ""


def test_item_text_joins_caption_cover_and_known_categories():
    t = item_text("两种材料做凉粉 #美食教程", "", ["美食", "美食教程", "菜肴", "UNKNOWN"])
    assert t == "类目：美食/美食教程/菜肴。标题：两种材料做凉粉 #美食教程"
    assert item_text(None, "多风格女朋友", ["时尚", "UNKNOWN", None, "UNKNOWN"]) == "类目：时尚。封面：多风格女朋友"
    assert item_text("", "", ["UNKNOWN"] * 4) == "类目：未知。"


def test_prepare_centers_scales_and_optionally_reduces():
    x = torch.randn(200, 12, generator=torch.Generator().manual_seed(4)) * torch.linspace(3, 0.1, 12) + 5.0
    y = prepare(x)
    assert y.shape == (200, 12)
    assert torch.allclose(y.mean(0), torch.zeros(12), atol=1e-4)
    assert float(y.norm(dim=1).pow(2).mean()) == pytest.approx(1.0, rel=1e-4)
    z = prepare(x, pca=3)
    assert z.shape == (200, 3)
    assert float(z.norm(dim=1).pow(2).mean()) == pytest.approx(1.0, rel=1e-4)
    var = z.var(0)
    assert bool((var[:-1] >= var[1:]).all())  # principal axes, largest variance first


def test_purity_is_the_share_of_items_in_the_majority_label_of_their_cluster():
    cluster = torch.tensor([0, 0, 0, 1, 1, 2])
    label = ["a", "a", "b", "c", "c", "a"]
    assert purity(cluster, label) == pytest.approx(5 / 6)


def test_balanced_kmeans_caps_every_cluster_at_the_even_share():
    g = torch.Generator().manual_seed(5)
    x = torch.cat([torch.randn(90, 4, generator=g) * 0.1, torch.randn(10, 4, generator=g) + 6.0])  # 90 / 10 imbalance
    _, plain = kmeans(x, 4, iters=20, seed=0)
    assert int(torch.bincount(plain, minlength=4).max()) > 25
    centers, assign = kmeans(x, 4, iters=20, seed=0, balanced=True)
    size = torch.bincount(assign, minlength=4)
    assert int(size.max()) <= 25 and int(size.min()) >= 1 and int(size.sum()) == 100
    assert centers.shape == (4, 4)


def test_balanced_rq_kmeans_uses_all_codes_evenly_at_every_level():
    x = torch.randn(256, 6, generator=torch.Generator().manual_seed(6)) * torch.linspace(2, 0.2, 6)
    codes, _ = rq_kmeans(x, levels=2, k=16, iters=10, seed=0, balanced=True)
    for lv in range(2):
        assert torch.bincount(codes[:, lv], minlength=16).tolist() == [16] * 16


def test_rq_vae_reconstructs_better_than_the_mean_and_returns_codes_in_its_latent_space():
    g = torch.Generator().manual_seed(7)
    centers = torch.randn(12, 16, generator=g) * 2
    x = centers[torch.randint(12, (360,), generator=g)] + 0.1 * torch.randn(360, 16, generator=g)
    codes, z, books, info = rq_vae(x, levels=2, k=8, latent=4, hidden=(16,), steps=1000, seed=0)
    assert codes.shape == (360, 2) and int(codes.min()) >= 0 and int(codes.max()) < 8
    assert z.shape == (360, 4) and [tuple(b.shape) for b in books] == [(8, 4), (8, 4)]
    assert info["recon"] < 0.5 * float(((x - x.mean(0)) ** 2).mean())
    assert codes[:, 0].unique().numel() >= 6  # the first level is in use, not collapsed
    again, *_ = rq_vae(x, levels=2, k=8, latent=4, hidden=(16,), steps=1000, seed=0)
    assert torch.equal(codes, again)
    # the codes are the nearest codebook entries of the residual, level by level, so make_unique can work in z
    r = z.clone()
    for lv in range(2):
        assert torch.equal(((r[:, None, :] - books[lv][None]) ** 2).sum(-1).argmin(1), codes[:, lv])
        r = r - books[lv][codes[:, lv]]


def test_rq_vae_does_not_collapse_when_the_inputs_are_small():
    # found on the real text vectors (rms 0.03 per dimension): the reconstruction loss was negligible next to the
    # quantisation loss, the encoder shrank every latent to one point and all items got the same code
    g = torch.Generator().manual_seed(7)
    centers = torch.randn(12, 16, generator=g) * 2
    x = centers[torch.randint(12, (360,), generator=g)] + 0.1 * torch.randn(360, 16, generator=g)
    big, *_ = rq_vae(x, levels=2, k=8, latent=4, hidden=(16,), steps=1000, seed=0)
    small, _, _, info = rq_vae(x * 0.01, levels=2, k=8, latent=4, hidden=(16,), steps=1000, seed=0)
    assert small[:, 0].unique().numel() >= 6
    assert float((small == big).float().mean()) > 0.9  # the codes barely depend on the scale of the input (rounding only)
    assert info["recon"] < 0.5 * float((((x - x.mean(0)) * 0.01) ** 2).mean())  # reported in the units of the input
