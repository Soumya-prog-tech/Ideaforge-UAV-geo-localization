"""nce_place_384 (geoloc/eval/t1_w384.py): the 384-d transform followed by the map's own PCA and M1."""

import numpy as np
import torch

from geoloc.coarse.stats import MapStats, StatsTransform, apply_query_stats
from geoloc.eval import t1_pca as tp
from geoloc.eval import t1_w384 as w
from geoloc.offline.features import fit_pca

C, D = 24, 8


def setup(seed=0):
    rng = np.random.default_rng(seed)
    pca = fit_pca(rng.normal(size=(500, C)) * np.linspace(3, 0.3, C), D)
    tok = rng.normal(size=(3, 6, 6, C)).astype(np.float32)
    valid = rng.random((3, 6, 6)) > 0.25
    valid[0] = True
    tok[~valid] = 0
    sigma = np.linspace(0.5, 1.5, D)
    st = StatsTransform({"center": "self", "stats": "m1"}, MapStats(np.zeros(D), sigma, np.eye(D), 10))
    return pca, tok, valid, st


def run(tok, valid, W, b, pca, st):
    bs = w.Basis(pca, st, torch.device("cpu"))
    return w.pipeline_t(torch.from_numpy(tok), torch.from_numpy(valid), torch.from_numpy(W.astype(np.float32)),
                        torch.from_numpy(b.astype(np.float32)), bs.mean, bs.comp, bs.sigma, bs.eps).numpy()


def test_identity_is_m1():
    pca, tok, valid, st = setup()
    ref = apply_query_stats(tp.project_canvases(tok, valid, pca), valid, st)
    np.testing.assert_allclose(run(tok, valid, np.eye(C), np.zeros(C), pca, st), ref, atol=2e-5)


def test_invalid_cells_stay_zero_and_valid_are_unit():
    pca, tok, valid, st = setup(1)
    rng = np.random.default_rng(2)
    out = run(tok, valid, np.eye(C) + 0.1 * rng.normal(size=(C, C)), 0.1 * rng.normal(size=C), pca, st)
    assert np.all(out[~valid] == 0)
    nrm = np.linalg.norm(out[valid], axis=-1)
    assert np.all((np.abs(nrm - 1) < 1e-4) | (nrm < 1e-6))


def test_gradient_reaches_w_and_b():
    pca, tok, valid, st = setup(3)
    bs = w.Basis(pca, st, torch.device("cpu"))
    dW = torch.zeros(C, C, requires_grad=True)
    b = torch.zeros(C, requires_grad=True)
    out = w.pipeline_t(torch.from_numpy(tok), torch.from_numpy(valid), torch.eye(C) + dW, b, bs.mean, bs.comp, bs.sigma, bs.eps)
    (out ** 3).sum().backward()
    assert dW.grad.abs().sum() > 0 and b.grad.abs().sum() > 0


# ---- the deployed chain (nce_place_384+coral_frame) in torch: train = deploy ---------------------------------

def coral_setup(seed=0, shrink=0.1):
    from geoloc.offline.features import fit_pca
    pca, tok, valid, _ = setup(seed)
    rng = np.random.default_rng(seed + 10)
    x = rng.normal(size=(4000, D)) * np.linspace(0.5, 1.5, D)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    cov = np.cov(x.T, bias=True)
    ms = MapStats(x.mean(0), np.sqrt(np.diag(cov)), cov, len(x))
    st = StatsTransform({"center": "self", "stats": "coral_frame", "coral_shrink": shrink}, ms)
    return pca, tok, valid, st


def run_coral(tok, valid, W, b, pca, st, shrink):
    bs = w.Basis(pca, st, torch.device("cpu"), shrink=shrink)
    return w.pipeline_t_coral(torch.from_numpy(tok), torch.from_numpy(valid), torch.from_numpy(W.astype(np.float32)),
                              torch.from_numpy(b.astype(np.float32)), bs.mean, bs.comp, bs.cm_half, bs.shrink, bs.eps).numpy()


def test_coral_chain_identity_reproduces_the_pipelines_coral_frame():
    """(a) W = I, b = 0 through the torch chain = apply_query_stats(coral_frame) on the pipeline's self-centred cells."""
    pca, tok, valid, st = coral_setup()
    ref = apply_query_stats(tp.project_canvases(tok, valid, pca), valid, st)
    out = run_coral(tok, valid, np.eye(C), np.zeros(C), pca, st, 0.1)
    np.testing.assert_allclose(out, ref, atol=2e-4)                    # float32 tokens vs the pipeline's float32 cells: the covariance is float64 in both
    assert np.all(out[~valid] == 0)


def test_coral_chain_with_a_trained_w_equals_pipeline_order():
    """The token transform first, then PCA, centre, coral (the order tests/test_qtransform.py checks through encode_canvases)."""
    pca, tok, valid, st = coral_setup(1)
    rng = np.random.default_rng(3)
    W, b = np.eye(C) + 0.1 * rng.normal(size=(C, C)), 0.1 * rng.normal(size=C)
    from geoloc.coarse import qtransform as qt
    t2 = qt.apply_pre(tok, valid, W, b)
    ref = apply_query_stats(tp.project_canvases(t2, valid, pca), valid, st)
    np.testing.assert_allclose(run_coral(tok, valid, W, b, pca, st, 0.1), ref, atol=2e-4)


def test_coral_chain_at_full_shrinkage_is_pipeline_t_the_m1_chain():
    """(b) coral_frame at shrink 1 is M1: the new chain equals pipeline_t."""
    pca, tok, valid, st = coral_setup(2, shrink=1.0)
    rng = np.random.default_rng(4)
    W, b = np.eye(C) + 0.1 * rng.normal(size=(C, C)), 0.1 * rng.normal(size=C)
    bs = w.Basis(pca, st, torch.device("cpu"), shrink=1.0)
    m1 = w.pipeline_t(torch.from_numpy(tok), torch.from_numpy(valid), torch.from_numpy(W.astype(np.float32)),
                      torch.from_numpy(b.astype(np.float32)), bs.mean, bs.comp, bs.sigma, bs.eps).numpy()
    np.testing.assert_allclose(run_coral(tok, valid, W, b, pca, st, 1.0), m1, atol=2e-4)


def test_coral_chain_gradcheck_small_case():
    """(c) autograd.gradcheck of the chain in W and b, D = 8, float64."""
    Dg, n = 8, 4
    g = torch.Generator().manual_seed(0)
    tok = torch.randn(1, n, n, Dg, generator=g, dtype=torch.float64)
    valid = torch.ones(1, n, n, dtype=torch.bool)
    valid[0, 0, :2] = False
    tok = tok * valid[..., None]
    A = torch.randn(Dg, Dg, generator=g, dtype=torch.float64)
    comp = torch.linalg.qr(A)[0]                                         # an orthonormal 8 x 8 "PCA"
    mean = torch.randn(Dg, generator=g, dtype=torch.float64) * 0.1
    cov = np.cov(np.random.default_rng(1).normal(size=(500, Dg)).T, bias=True)
    cm_half = torch.from_numpy(qt_sym_half(cov, 0.1))
    W = (torch.eye(Dg, dtype=torch.float64) + 0.05 * torch.randn(Dg, Dg, generator=g, dtype=torch.float64)).requires_grad_()
    b = (0.05 * torch.randn(Dg, generator=g, dtype=torch.float64)).requires_grad_()
    f = lambda W_, b_: w.pipeline_t_coral(tok, valid, W_, b_, mean, comp, cm_half, 0.1, 1e-3)
    assert torch.autograd.gradcheck(f, (W, b), eps=1e-6, atol=1e-4, rtol=1e-3)


def qt_sym_half(cov, s):
    from geoloc.coarse import qtransform as qt
    return qt.sym_pow(qt.shrink(cov, s), 0.5, 0.0)
