"""T1 fitting pieces that need no cache or GPU: ridge from sufficient statistics, NMS, inner groups, soft criterion."""

import numpy as np
import torch

from geoloc.eval import t1_fit


def fake_data(n_frames=6, cells=40, D=8, seed=0):
    """A TrainData-like object: m = A x + c exactly, two areas."""
    rng = np.random.default_rng(seed)
    A = np.eye(D) + 0.3 * rng.normal(size=(D, D))
    c = 0.1 * rng.normal(size=D)
    d = object.__new__(t1_fit.TrainData)
    d.X = rng.normal(size=(n_frames * cells, D)).astype(np.float16)
    d.M = (d.X.astype(np.float64) @ A.T + c).astype(np.float16)
    d.off = np.arange(n_frames + 1) * cells
    d.area = np.array(["a", "b"] * (n_frames // 2))
    d.frames = list(range(n_frames))
    d._gram, d.hard, d.pool = {}, {}, None
    return d, A, c


def test_ridge_recovers_a_linear_map_and_shrinks_to_identity():
    d, A, c = fake_data()
    W, b, _ = t1_fit.fit_ridge(d, ["a", "b"], 1e-8)
    assert np.allclose(W, A, atol=2e-2) and np.allclose(b, c, atol=2e-2)
    W, b, _ = t1_fit.fit_ridge(d, ["a", "b"], 1e8)
    assert np.allclose(W, np.eye(8), atol=1e-3)


def test_ridge_uses_only_the_given_areas():
    d, A, c = fake_data()
    Wa, _, _ = t1_fit.fit_ridge(d, ["a"], 1e-8)
    Wab, _, _ = t1_fit.fit_ridge(d, ["a", "b"], 1e-8)
    assert np.allclose(Wa, A, atol=5e-2) and np.allclose(Wab, A, atol=5e-2)
    assert d.gram("a")[2] == 3


def test_inner_groups_cover_the_areas_once():
    assert t1_fit.inner_groups(["b", "a", "c"], None) == [["a"], ["b"], ["c"]]
    g = t1_fit.inner_groups([f"a{i}" for i in range(9)], 3)
    assert sorted(sum(g, [])) == sorted(f"a{i}" for i in range(9)) and len(g) == 3


def test_local_maxima_orders_and_excludes():
    h = torch.zeros(20, 20)
    h[3, 3], h[10, 10], h[15, 4] = 3.0, 5.0, 4.0
    pk = t1_fit.local_maxima(h, radius=2, k=3, exclude_yx=(10, 10), exclude_r=1).tolist()
    assert pk[0] == [15, 4] and pk[1] == [3, 3] and [10, 10] not in pk
    h[0, 0] = -float("inf")
    assert [0, 0] not in t1_fit.local_maxima(h, radius=2, k=30).tolist()
