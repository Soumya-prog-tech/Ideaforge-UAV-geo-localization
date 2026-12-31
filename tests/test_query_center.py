"""Query self-centring (coarse.query.center, geoloc.coarse.query.center_cells) on synthetic data."""

import numpy as np
import pytest

from geoloc.coarse.query import center_cells, encode_canvases
from geoloc.coarse.search import correlate
from geoloc.offline.features import PCA


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _planted(rng, R=3, n=7, D=16, tint=10.0):     # cos(cell, tint) ~ 10 / sqrt(100 + 16)
    """Unit query cells = a common tint + small per-cell structure; some cells invalid (0)."""
    t = _unit(rng.normal(size=D))
    f = _unit(tint * t + rng.normal(size=(R, n, n, D))).astype(np.float32)
    v = rng.random((R, n, n)) > 0.2
    f[~v] = 0
    return f, v, t


def test_centring_removes_a_planted_common_vector():
    rng = np.random.default_rng(0)
    f, v, t = _planted(rng)
    before = np.abs(f[v] @ t).mean()
    c = center_cells(f, v)
    assert before > 0.9 and np.abs(c[v] @ t).mean() < 0.35
    for r in range(f.shape[0]):
        m = c[r][v[r]].mean(axis=0)
        assert np.linalg.norm(m) < 0.25          # mean ~0 after centring (unit norms re-applied)
    assert np.allclose(np.linalg.norm(c[v], axis=-1), 1.0, atol=1e-5)
    assert not np.shares_memory(c, f) and np.allclose(f[v] @ t, f[v] @ t)   # input untouched


def test_invalid_cells_are_excluded_from_the_mean_and_stay_zero():
    rng = np.random.default_rng(1)
    f, v, _ = _planted(rng, R=1)
    junk = f.copy()
    junk[~v] = 50.0                              # garbage in invalid cells must not shift the mean
    c1, c2 = center_cells(f, v), center_cells(junk, v)
    np.testing.assert_allclose(c1[v], c2[v], atol=1e-6)
    assert (c2[~v] == 50.0).all()                # invalid cells untouched (encode zeroes them before)
    assert (c1[~v] == 0).all()


def test_zero_vectors_stay_zero_and_mask_unchanged():
    f = np.zeros((1, 2, 2, 3), np.float32)
    f[0, 0, 0] = f[0, 0, 1] = f[0, 1, 0] = [1, 0, 0]  # three identical valid cells: all equal the mean
    v = np.array([[[True, True], [True, False]]])
    c = center_cells(f, v)
    assert np.isfinite(c).all() and (c == 0).all()
    empty = center_cells(f, np.zeros_like(v))     # no valid cell: unchanged
    np.testing.assert_array_equal(empty, f)


def test_uniform_map_window_scores_near_zero_against_a_centred_query():
    """A lake is a window of identical map vectors; the tint matched it before centring."""
    rng = np.random.default_rng(2)
    f, v, t = _planted(rng, R=2, n=9, D=16)
    lake = np.broadcast_to(t, (9, 9, 16)).astype(np.float16).copy()
    mv = np.ones((9, 9), bool)
    before, _ = correlate(lake, mv, f, v, device="cpu")
    after, _ = correlate(lake, mv, center_cells(f, v), v, device="cpu")
    assert before.min() > 0.9 and np.abs(after).max() < 0.1


class _Enc:
    patch_px = 14

    def __call__(self, tiles, masks=None, mask_mode="token"):
        b, h, w, _ = tiles.shape
        x = tiles.reshape(b, h // 14, 14, w // 14, 14, 3).astype(np.float32).mean(axis=(2, 4))
        return np.concatenate([x / 255, (x / 255) ** 2, np.ones_like(x[..., :1])], axis=-1)


def test_none_mode_is_byte_identical_to_the_previous_code():
    rng = np.random.default_rng(3)
    n, R = 6, 2
    canv = rng.integers(0, 256, (R, n * 14, n * 14, 3), dtype=np.uint8)
    vpx = np.zeros((R, n * 14, n * 14), bool)
    vpx[:, 10:70, 5:80] = True
    pca = PCA(np.zeros(7, np.float32), np.eye(7, dtype=np.float32)[:5], np.ones(5, np.float32) / 5, 10)
    q = {"fill": "mean", "min_valid_frac": 0.5, "erode_cells": 0, "max_batch": 0}
    f_none, v_none, _ = encode_canvases(canv, vpx, _Enc(), pca, {**q, "center": "none"})
    f_missing, v_missing, _ = encode_canvases(canv, vpx, _Enc(), pca, q)
    # the code before centring existed: project, L2-normalise, zero invalid
    from geoloc.coarse.query import fill_empty, query_cell_valid
    filled = np.stack([fill_empty(c, x, "mean") for c, x in zip(canv, vpx)])
    ref = pca.project(_Enc()(filled)).astype(np.float32)
    ref /= np.maximum(np.linalg.norm(ref, axis=-1, keepdims=True), 1e-12)
    valid = np.stack([query_cell_valid(x, 14, 0.5, 0) for x in vpx])
    ref[~valid] = 0.0
    assert f_none.tobytes() == f_missing.tobytes() == ref.tobytes()
    assert np.array_equal(v_none, valid) and np.array_equal(v_missing, valid)
    f_self, v_self, _ = encode_canvases(canv, vpx, _Enc(), pca, {**q, "center": "self"})
    assert np.array_equal(v_self, valid) and not np.allclose(f_self, f_none)
    np.testing.assert_allclose(f_self, center_cells(f_none, valid), atol=1e-6)
    with pytest.raises(ValueError, match="center"):
        encode_canvases(canv, vpx, _Enc(), pca, {**q, "center": "global"})
