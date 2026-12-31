"""Feature statistics M1 / M2 (coarse.query.stats, geoloc/coarse/stats.py) on synthetic data."""

from types import SimpleNamespace

import numpy as np
import pytest
from rasterio import Affine

from geoloc.coarse import stats as S
from geoloc.coarse.croptta import crop_cells
from geoloc.coarse.query import center_cells, encode_canvases
from geoloc.coarse.search import correlate, search_window
from geoloc.coarse.window import SearchWindow
from geoloc.offline.features import PCA

D = 12


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _centred_query(rng, R=2, n=8, d=D, scale=None):
    """Self-centred unit query cells with a per-dimension spread, some cells invalid."""
    scale = np.linspace(2.0, 0.2, d) if scale is None else scale
    f = _unit(rng.normal(size=(R, n, n, d)) * scale + 0.5).astype(np.float32)
    v = rng.random((R, n, n)) > 0.25
    f[~v] = 0
    return center_cells(f, v), v


def _stats(mu=None, cov=None, sigma=None, d=D):
    cov = np.eye(d) if cov is None else cov
    return S.MapStats(np.zeros(d) if mu is None else mu,
                      np.sqrt(np.diag(cov)) if sigma is None else sigma, cov, 100)


def _t(mode, stats, **kw):
    return S.StatsTransform({"center": "self", "stats": mode, **kw}, stats)


def _grid(tmp_path, rng, rows=30, cols=34, d=D, store="store"):
    feat = _unit(rng.normal(size=(rows, cols, d)) * np.linspace(2, 0.2, d) + 0.3).astype(np.float16)
    valid = rng.random((rows, cols)) > 0.1
    feat[~valid] = 0
    return SimpleNamespace(features=feat, valid=valid, cell_m=8.0, epsg=32650,
                           transform=Affine(8.0, 0, 700000.0, 0, -8.0, 3000000.0),
                           meta={"name": "l008m", "n_valid": int(valid.sum())},
                           store_dir=tmp_path / store)


@pytest.fixture(autouse=True)
def _fresh_caches():
    S._STATS.clear()
    S._ANNOUNCED.clear()
    yield
    S._STATS.clear()


# ---- config ---------------------------------------------------------------------------------

def test_settings_defaults_and_validation():
    assert S.settings({})["stats"] == "none"
    assert S.settings({"center": "none"})["stats"] == "none"          # none works with any centring
    with pytest.raises(ValueError, match="one of"):
        S.settings({"stats": "m3", "center": "self"})
    with pytest.raises(ValueError, match="center: self"):
        S.settings({"stats": "m1"})
    with pytest.raises(ValueError, match="stats_eps"):
        S.settings({"stats": "m1", "center": "self", "stats_eps": 0})
    with pytest.raises(ValueError, match="m2_dims"):
        S.settings({"stats": "m2", "center": "self", "m2_dims": 0})


# ---- map statistics and their cache -----------------------------------------------------------

def test_map_stats_match_numpy_over_valid_cells_only_and_in_chunks(tmp_path):
    g = _grid(tmp_path, np.random.default_rng(0))
    junk = g.features.copy()
    junk[~g.valid] = 9.0                                              # garbage in invalid cells
    st = S.compute_map_stats(junk, g.valid, chunk_rows=7)
    x = g.features[g.valid].astype(np.float64)
    np.testing.assert_allclose(st.mu, x.mean(0), atol=1e-10)
    np.testing.assert_allclose(st.cov, np.cov(x.T, bias=True), atol=1e-10)
    np.testing.assert_allclose(st.sigma, x.std(0), atol=1e-10)
    assert st.n_cells == int(g.valid.sum())


def test_stats_cache_sits_next_to_the_store_and_is_reused_or_recomputed(tmp_path):
    g = _grid(tmp_path, np.random.default_rng(1))
    st = S.load_map_stats(g)
    path = tmp_path / "store.stats" / "l008m_d12.npz"
    assert st.file == str(path) and path.exists() and len(st.file_hash) == 12
    assert not (tmp_path / "store").exists()                          # nothing inside the store
    S._STATS.clear()
    again = S.load_map_stats(g)                                       # key matches: read, same hash
    assert again.file_hash == st.file_hash
    np.testing.assert_array_equal(again.cov, st.cov)
    S._STATS.clear()
    g2 = _grid(tmp_path, np.random.default_rng(2))
    g2.meta = {"name": "l008m", "n_valid": 12345}                     # a re-encoded level
    new = S.load_map_stats(g2)
    assert new.file_hash != st.file_hash
    np.testing.assert_allclose(new.mu, g2.features[g2.valid].astype(np.float64).mean(0), atol=1e-10)


def test_no_store_dir_computes_in_memory(tmp_path):
    g = _grid(tmp_path, np.random.default_rng(1))
    g.store_dir = None
    st = S.load_map_stats(g)
    assert st.file is None and st.file_hash is None


def test_grid_transform_none_mode_and_one_announcement(tmp_path):
    g = _grid(tmp_path, np.random.default_rng(1))
    assert S.grid_transform(g, {"stats": "none"}) is None
    assert S.grid_transform(g, {}) is None
    lines = []
    q = {"center": "self", "stats": "m2", "m2_lambda": 0.2, "stats_eps": 1e-3}
    t = S.grid_transform(g, q, log=lines.append)
    S.grid_transform(g, q, log=lines.append)
    assert len(lines) == 1
    for word in ("stats=m2", "lambda=", "eps=0.001", "store.stats", "hash=" + t.stats.file_hash):
        assert word in lines[0]


# ---- whitening matrix --------------------------------------------------------------------------

def test_whitening_matrix_whitens_and_lambda_is_a_fraction_of_the_mean_eigenvalue():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(D, D))
    cov = A @ A.T / D
    W, lam = S.whitening_matrix(cov, 0.0)
    np.testing.assert_allclose(W @ cov @ W.T, np.eye(D), atol=1e-8)
    assert W.shape == (D, D) and np.allclose(W, W.T)
    _, lam = S.whitening_matrix(cov, 0.1)
    assert lam == pytest.approx(0.1 * np.trace(cov) / D)


def test_m2_dims_keeps_the_largest_directions():
    cov = np.diag(np.arange(1.0, D + 1))                               # eigenvalues 1..12
    W, lam = S.whitening_matrix(cov, 0.0, dims=3)
    assert W.shape == (D, 3)
    assert set(np.nonzero(np.abs(W).max(axis=1) > 1e-9)[0]) == {D - 1, D - 2, D - 3}


# ---- query side --------------------------------------------------------------------------------

def test_none_returns_the_input_object():
    f, v = _centred_query(np.random.default_rng(0))
    assert S.apply_query_stats(f, v, None) is f


def test_m1_with_query_std_equal_map_std_is_a_noop():
    f, v = _centred_query(np.random.default_rng(1))
    sig = np.stack([f[r][v[r]].astype(np.float64).std(0) for r in range(2)])
    for r in range(2):                                                # per canvas: sigma_m := sigma_q
        t = _t("m1", _stats(sigma=sig[r]))
        out = S.apply_query_stats(f[r:r + 1], v[r:r + 1], t)
        np.testing.assert_allclose(out[0], f[r], atol=1e-5)


def test_m1_matches_the_map_spread_and_keeps_masks_and_unit_norm():
    rng = np.random.default_rng(2)
    f, v = _centred_query(rng)
    sig_m = np.full(D, 0.1)
    sig_m[:3] = 0.5
    out = S.apply_query_stats(f, v, _t("m1", _stats(sigma=sig_m)))
    assert out.shape == f.shape and (out[~v] == 0).all()
    np.testing.assert_allclose(np.linalg.norm(out[v], axis=-1), 1.0, atol=1e-5)
    # before the final re-normalisation each dim's std is sigma_m, so the ratio of the first three
    # dims to the rest rises toward sigma_m's 5:1
    before = f[0][v[0]].std(0)
    after = out[0][v[0]].std(0)
    assert after[:3].mean() / after[3:].mean() > before[:3].mean() / before[3:].mean()


def test_m1_clamps_a_flat_dimension():
    f, v = _centred_query(np.random.default_rng(3))
    f[..., 4] = 0.0                                                   # a dim with zero spread
    out = S.apply_query_stats(f, v, _t("m1", _stats(sigma=np.full(D, 1.0)), stats_eps=1e-3))
    assert np.isfinite(out).all() and (out[..., 4] == 0).all()


def test_m2_with_identity_covariance_is_centring_only():
    f, v = _centred_query(np.random.default_rng(4))
    out = S.apply_query_stats(f, v, _t("m2", _stats()))               # cov = I: W = c I, re-normalised
    np.testing.assert_allclose(out, f, atol=1e-5)
    # the map side with mu = 0, cov = I is the identity as well
    rng = np.random.default_rng(5)
    win = SearchWindow(_unit(rng.normal(size=(9, 9, D))).astype(np.float16), np.ones((9, 9), bool),
                       0, 0, Affine(8, 0, 0, 0, -8, 0), 8.0, 32650, (0, 0), "whole_map")
    w2 = S.whiten_window(win, _t("m2", _stats()))
    np.testing.assert_allclose(w2.features.astype(np.float32), win.features.astype(np.float32), atol=2e-3)


def test_m2_masks_and_zero_cells_and_junk_in_invalid_cells():
    rng = np.random.default_rng(6)
    f, v = _centred_query(rng)
    f[0, 0, 0] = 0
    v[0, 0, 0] = True                                                 # a valid cell with zero norm
    t = _t("m2", _stats(cov=np.diag(np.linspace(1, 3, D))))
    out = S.apply_query_stats(f, v, t)
    junk = f.copy()
    junk[~v] = 7.0
    np.testing.assert_array_equal(S.apply_query_stats(junk, v, t), out)   # invalid cells ignored
    assert (out[~v] == 0).all() and (out[0, 0, 0] == 0).all() and np.isfinite(out).all()
    np.testing.assert_allclose(np.linalg.norm(out[v & (np.abs(f).sum(-1) > 0)], axis=-1), 1, atol=1e-5)


def test_m2_dims_changes_the_dimension_of_both_sides():
    rng = np.random.default_rng(7)
    f, v = _centred_query(rng)
    t = _t("m2", _stats(cov=np.diag(np.linspace(1, 3, D))), m2_dims=5)
    assert S.apply_query_stats(f, v, t).shape == f.shape[:3] + (5,)
    win = SearchWindow(_unit(rng.normal(size=(9, 9, D))).astype(np.float16), np.ones((9, 9), bool),
                       0, 0, Affine(8, 0, 0, 0, -8, 0), 8.0, 32650, (0, 0), "whole_map")
    assert S.whiten_window(win, t).features.shape == (9, 9, 5)


# ---- map side: window ---------------------------------------------------------------------------

def test_whiten_window_matches_a_direct_computation_and_leaves_the_source_alone(tmp_path):
    rng = np.random.default_rng(8)
    g = _grid(tmp_path, rng)
    cov = np.cov(rng.normal(size=(200, D)).T) + np.eye(D) * 0.1
    st = _stats(mu=g.features[g.valid].astype(np.float64).mean(0), cov=cov)
    t = _t("m2", st)
    win = SearchWindow(g.features.copy(), g.valid.copy(), 0, 0, g.transform, 8.0, 32650, (0, 0), "whole_map")
    w2 = S.whiten_window(win, t, chunk_rows=4)
    x = (g.features.astype(np.float64) - st.mu) @ t.W
    ref = np.where(g.valid[..., None], _unit(x), 0)
    np.testing.assert_allclose(w2.features.astype(np.float32), ref, atol=2e-3)
    assert (w2.features[~g.valid] == 0).all() and w2.features.dtype == np.float16
    np.testing.assert_array_equal(win.features, g.features)           # the input window is unchanged
    m1 = S.whiten_window(win, _t("m1", st))
    assert m1 is win                                                  # M1 leaves the map alone
    assert S.whiten_window(None, t) is None


def test_search_window_whitens_and_the_whole_map_cache_is_keyed_by_mode(tmp_path):
    rng = np.random.default_rng(9)
    g = _grid(tmp_path, rng)
    base = {"window": {"margin_m": 100}, "search": {"region": "whole_map"}}
    prior = (700000.0 + 100 * 8, 3000000.0 - 100 * 8)
    none = {**base, "query": {"center": "self"}}
    m2 = {**base, "query": {"center": "self", "stats": "m2"}}
    a = search_window(g, prior, 5000.0, 7, none)
    b = search_window(g, prior, 5000.0, 7, m2)
    a2 = search_window(g, prior, 5000.0, 7, none)
    assert a.features.shape == b.features.shape == a2.features.shape       # k = all dims
    assert not np.allclose(a.features.astype(np.float32), b.features.astype(np.float32))
    np.testing.assert_array_equal(a.features, a2.features)                 # none again: not whitened


# ---- the whole search finds a planted placement ------------------------------------------------

@pytest.mark.parametrize("mode", ["none", "m1", "m2"])
def test_planted_query_is_still_found(tmp_path, mode):
    rng = np.random.default_rng(10)
    g = _grid(tmp_path, rng, rows=40, cols=44)
    n, y0, x0 = 9, 17, 21
    raw = np.asarray(g.features[y0:y0 + n, x0:x0 + n], np.float32)[None]
    v = g.valid[y0:y0 + n, x0:x0 + n][None]
    q = center_cells(raw, v)
    qcfg = {"center": "self", "stats": mode}
    t = S.grid_transform(g, qcfg, log=lambda s: None)
    qf = S.apply_query_stats(q, v, t)
    win = SearchWindow(g.features.copy(), g.valid.copy(), 0, 0, g.transform, 8.0, 32650, (0, 0), "whole_map")
    win = S.whiten_window(win, t)
    sc, _ = correlate(win.features, win.valid, qf, v, device="cpu")
    y, x = np.unravel_index(np.argmax(sc[0]), sc[0].shape)
    assert (y, x) == (y0, x0)


# ---- the main query path ------------------------------------------------------------------------

class _Enc:
    patch_px = 14

    def __call__(self, tiles, masks=None, mask_mode="token"):
        b, h, w, _ = tiles.shape
        x = tiles.reshape(b, h // 14, 14, w // 14, 14, 3).astype(np.float32).mean(axis=(2, 4))
        return np.concatenate([x / 255, (x / 255) ** 2, np.ones_like(x[..., :1])], axis=-1)


def _canvases():
    rng = np.random.default_rng(3)
    n, R = 6, 2
    canv = rng.integers(0, 256, (R, n * 14, n * 14, 3), dtype=np.uint8)
    vpx = np.zeros((R, n * 14, n * 14), bool)
    vpx[:, 10:70, 5:80] = True
    pca = PCA(np.zeros(7, np.float32), np.eye(7, dtype=np.float32)[:5], np.ones(5, np.float32) / 5, 10)
    return canv, vpx, pca


def test_stats_none_is_bit_identical_in_encode_canvases():
    canv, vpx, pca = _canvases()
    q = {"fill": "mean", "min_valid_frac": 0.5, "erode_cells": 0, "max_batch": 0, "center": "self"}
    ref, vref, _ = encode_canvases(canv, vpx, _Enc(), pca, q)
    got, vgot, _ = encode_canvases(canv, vpx, _Enc(), pca, {**q, "stats": "none"}, None)
    assert ref.tobytes() == got.tobytes() and np.array_equal(vref, vgot)
    t = _t("m1", _stats(sigma=np.full(5, 0.3), d=5))
    m1, _, _ = encode_canvases(canv, vpx, _Enc(), pca, {**q, "stats": "m1"}, t)
    np.testing.assert_allclose(m1, S.apply_query_stats(ref, vref, t))
    assert not np.allclose(m1, ref)


def test_crop_cells_apply_the_statistics_to_each_crop():
    rng = np.random.default_rng(11)
    raw, _ = _centred_query(rng, R=1, n=9)
    raw = np.abs(raw[0]) + 0.1
    raw = _unit(raw).astype(np.float32)
    valid = np.ones((9, 9), bool)
    masks = np.stack([np.pad(np.ones((5, 5), bool), ((0, 4), (0, 4))),
                      np.pad(np.ones((5, 5), bool), ((4, 0), (4, 0)))])
    centred = center_cells(raw[None], valid[None])[0]
    t = _t("m1", _stats(sigma=np.linspace(0.5, 0.05, D)))
    plain = crop_cells(raw, centred, masks, "crop")
    out = crop_cells(raw, centred, masks, "crop", t)
    np.testing.assert_allclose(out, S.apply_query_stats(plain, masks, t))
    assert (out[~masks] == 0).all() and not np.allclose(out, plain)
    np.testing.assert_array_equal(crop_cells(raw, centred, masks, "none", t),
                                  crop_cells(raw, centred, masks, "none"))   # `none` re-uses centred cells
