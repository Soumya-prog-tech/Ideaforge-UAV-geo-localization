"""Loss terms, masked patches, centring twin, patch re-ID metric."""

import numpy as np
import pytest
import torch

from geoloc.coarse.query import center_cells
from geoloc.train.spectradino import losses as L
from geoloc.train.spectradino import metrics as Mx


def unit(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return L.l2n(torch.randn(*shape, generator=g))


def test_center_tokens_matches_the_pipeline_function():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(1, 5, 6, 16)).astype(np.float32)
    f /= np.linalg.norm(f, axis=-1, keepdims=True)
    valid = rng.random((1, 5, 6)) > 0.3
    f[~valid] = 0
    mean = f[0][valid[0]].mean(0)
    f[0, np.argwhere(valid[0])[0][0], np.argwhere(valid[0])[0][1]] = mean     # a cell equal to the mean -> stays 0
    want = center_cells(f, valid)
    got = L.center_tokens(torch.from_numpy(f).reshape(1, 30, 16), torch.from_numpy(valid).reshape(1, 30))
    assert np.allclose(got.numpy().reshape(1, 5, 6, 16), want, atol=1e-5)


def test_cosine_loss_and_mask():
    s, t = unit(2, 10, 8), unit(2, 10, 8, seed=1)
    v = torch.ones(2, 10, dtype=torch.bool)
    assert L.cosine_loss(s, s, v).abs() < 1e-6
    assert L.cosine_loss(s, -s, v) == pytest.approx(2.0, abs=1e-5)
    v2 = v.clone()
    v2[:, 5:] = False
    t2 = t.clone()
    t2[:, 5:] = 123.0                                   # junk in masked positions must not matter
    assert L.cosine_loss(s, t2, v2) == pytest.approx(float(L.cosine_loss(s[:, :5], t[:, :5], v[:, :5])), abs=1e-6)


def test_infonce_prefers_matching_patches_and_ignores_invalid():
    t = unit(3, 16, 32)
    v = torch.ones(3, 16, dtype=torch.bool)
    good = L.patch_infonce(t, t, v, 14.0, n_neg=8, generator=torch.Generator().manual_seed(0))
    bad = L.patch_infonce(unit(3, 16, 32, seed=9), t, v, 14.0, n_neg=8, generator=torch.Generator().manual_seed(0))
    assert good < bad
    v2 = v.clone()
    v2[:, 8:] = False
    t_junk = t.clone()
    t_junk[:, 8:] = 5.0
    a = L.patch_infonce(t, t, v2, 14.0, n_neg=0)
    b = L.patch_infonce(t, t_junk, v2, 14.0, n_neg=0)       # only the invalid teacher patches differ
    assert a == pytest.approx(float(b), abs=1e-5)


def test_infonce_negatives_never_come_from_the_same_image():
    # Perfect student (s == t), sharp temperature. With 500 draws from a pool of 24 patches, each
    # positive would be drawn ~20 times as its own "negative" if same-image patches were allowed:
    # the loss would be about log(21) = 3. With the same-image mask it stays near 0.
    s = unit(2, 12, 16)
    v = torch.ones(2, 12, dtype=torch.bool)
    loss = L.patch_infonce(s, s.clone(), v, 30.0, n_neg=500, generator=torch.Generator().manual_seed(0))
    assert loss < 0.3


def test_patchlosses_terms_and_options():
    s, t = unit(2, 3, 4, 8), unit(2, 3, 4, 8, seed=1)
    v = torch.ones(2, 3, 4, dtype=torch.bool)
    cls_s, cls_t = unit(2, 8), unit(2, 8, seed=2)
    base = L.PatchLosses(nce_weight=0.5, cls_weight=0.1)
    tot, terms = base(s, t, v, cls_s, cls_t)
    assert set(terms) == {"cos", "nce", "cls", "total"}
    assert terms["total"] == pytest.approx(terms["cos"] + 0.5 * terms["nce"] + 0.1 * terms["cls"], abs=1e-5)
    _, no_cls = base(s, t, v, None, None)                  # full teacher context: no global token
    assert "cls" not in no_cls
    cc = L.PatchLosses(nce_weight=0.0, cls_weight=0.0, ccos_weight=1.0)
    _, tc = cc(s, t, v)
    assert "ccos" in tc and "nce" not in tc
    off = L.PatchLosses(nce_weight=0.0, cls_weight=0.0, ccos_weight=0.0)
    assert "ccos" not in off(s, t, v)[1]
    assert not any(p.requires_grad for p in base.parameters())
    assert [p for p in L.PatchLosses(learnable_tau=True).parameters()][0].requires_grad


def test_loss_backward_only_through_student():
    s = unit(2, 3, 3, 8).requires_grad_(True)
    t = unit(2, 3, 3, 8, seed=1)
    v = torch.ones(2, 3, 3, dtype=torch.bool)
    loss, _ = L.PatchLosses(ccos_weight=0.5)(s, t, v, s.reshape(2, 9, 8)[:, 0], t.reshape(2, 9, 8)[:, 0])
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all() and t.grad is None


def test_reid_metric():
    t = unit(6, 6, 32)
    v = torch.ones(6, 6, dtype=torch.bool)
    c = Mx.reid_counts(t, t, v)
    assert Mx.rates(c)["top1"] == 1.0 and c["n"] == 36
    shifted = torch.roll(t, -1, dims=1)                  # student patch (y, x) looks like teacher (y, x+1)
    c = Mx.reid_counts(shifted, t, v)
    r = Mx.rates(c)
    assert r["top1"] < 0.2 and r["within1"] > 0.8
    v2 = v.clone()
    v2[:, :2] = False
    assert Mx.reid_counts(t, t, v2, centred=True)["n"] == 24
    assert Mx.reid_counts(t, t, torch.zeros_like(v))["n"] == 0
