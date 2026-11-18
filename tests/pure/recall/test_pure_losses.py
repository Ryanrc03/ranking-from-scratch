import math

import pytest
import torch
import torch.nn.functional as F

from kurec.pure.recall.losses import bce_loss, bpr_loss, full_softmax_loss, hinge_loss, inbatch_softmax_loss

UV = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=1)
V = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), dim=1)


def test_full_softmax_matches_cross_entropy():
    t = torch.tensor([0, 1])
    assert torch.allclose(full_softmax_loss(UV, V, t, tau=0.5), F.cross_entropy(UV @ V.T / 0.5, t, reduction="none"))


def test_full_softmax_masks_false_negatives_but_keeps_target():
    t = torch.tensor([0, 1])
    fn = torch.tensor([[True, False, True], [False, False, False]])  # row 0: target itself and item 2 are positives
    loss = full_softmax_loss(UV, V, t, tau=1.0, fn_mask=fn)
    s = UV @ V.T
    assert loss[0].item() == pytest.approx(-s[0, 0].item() + math.log(math.exp(s[0, 0]) + math.exp(s[0, 1])), rel=1e-5)
    assert loss[1].item() == pytest.approx(F.cross_entropy(s[1:2], t[1:2]).item(), rel=1e-5)


def test_full_softmax_upweights_hard_negatives():
    t = torch.tensor([0])
    hard = torch.tensor([[False, True, False]])
    s = UV[:1] @ V.T
    loss = full_softmax_loss(UV[:1], V, t, tau=1.0, hard_mask=hard, hard_alpha=3.0)
    denom = math.exp(s[0, 0]) + 3.0 * math.exp(s[0, 1]) + math.exp(s[0, 2])
    assert loss.item() == pytest.approx(-s[0, 0].item() + math.log(denom), rel=1e-5)


def test_inbatch_drops_duplicate_items_and_applies_logq():
    items = torch.tensor([0, 0, 2])
    uv = F.normalize(torch.tensor([[1.0, 0.0], [1.0, 0.2], [0.5, 1.0]]), dim=1)
    vb = V[items]
    loss = inbatch_softmax_loss(uv, vb, items, tau=1.0)
    s = uv @ vb.T
    # row 0: column 1 holds the same item -> only columns 0 and 2 remain
    assert loss[0].item() == pytest.approx(-s[0, 0].item() + math.log(math.exp(s[0, 0]) + math.exp(s[0, 2])), rel=1e-5)
    logq = torch.tensor([0.0, 0.0, -2.0])
    corrected = inbatch_softmax_loss(uv, vb, items, tau=1.0, logq=logq)
    assert corrected[0].item() == pytest.approx(
        -s[0, 0].item() + math.log(math.exp(s[0, 0]) + math.exp(s[0, 2] + 2.0)), rel=1e-5)
    fn = torch.tensor([[False, False, True], [False] * 3, [False] * 3])
    assert inbatch_softmax_loss(uv, vb, items, tau=1.0, fn_mask=fn)[0].item() == pytest.approx(0.0, abs=1e-6)


def test_pairwise_and_pointwise():
    sp, sn = torch.tensor([0.8]), torch.tensor([[0.2, 0.9]])
    assert bpr_loss(sp, sn, tau=1.0).item() == pytest.approx(
        (F.softplus(torch.tensor(-0.6)) + F.softplus(torch.tensor(0.1))).item() / 2, rel=1e-5)
    assert bpr_loss(sp, sn, tau=1.0, neg_valid=torch.tensor([[True, False]])).item() == pytest.approx(
        F.softplus(torch.tensor(-0.6)).item(), rel=1e-5)
    assert hinge_loss(sp, sn, margin=0.5).item() == pytest.approx((0.0 + 0.6) / 2, rel=1e-5)
    assert bce_loss(torch.tensor([0.0]), torch.tensor([1.0])).item() == pytest.approx(math.log(2), rel=1e-5)


def test_full_softmax_prior_shifts_logits():
    t = torch.tensor([0])
    prior = torch.tensor([0.0, 2.0, 0.0])
    s = UV[:1] @ V.T
    loss = full_softmax_loss(UV[:1], V, t, tau=1.0, prior=prior)
    denom = math.exp(s[0, 0]) + math.exp(s[0, 1] + 2.0) + math.exp(s[0, 2])
    assert loss.item() == pytest.approx(-s[0, 0].item() + math.log(denom), rel=1e-5)
