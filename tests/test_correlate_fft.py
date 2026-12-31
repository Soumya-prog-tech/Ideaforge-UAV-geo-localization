"""coarse.search.backend "fft" against the conv2d reference: masks, tiling, and the whole search."""

import numpy as np
import pytest

from geoloc.coarse.search import (coarse_search, correlate, correlate_fft, correlate_tiled)
from geoloc.coarse.window import read_window
from test_coarse import CCFG, centre_of_grid_placement, make_grid, planted_query, unit

ATOL = 1e-4          # float32 FFT rounding; scores are cosines in [-1, 1]


def _inputs(seed=0, H=47, W=61, D=6, R=3, n=7):
    rng = np.random.default_rng(seed)
    f = unit(rng, H, W, D).astype(np.float16)           # prime-ish sizes: not FFT friendly
    v = rng.random((H, W)) > 0.2                        # holes in the map
    f[~v] = 0
    qf = unit(rng, R, n, n, D)
    qv = rng.random((R, n, n)) > 0.3                    # holes in each rotation's query
    qv[1, :, :3] = False
    return f, v, qf, qv


def test_fft_matches_conv_scores_and_counts():
    f, v, qf, qv = _inputs()
    ref_s, ref_c = correlate(f, v, qf, qv, device="cpu")
    s, c = correlate(f, v, qf, qv, device="cpu", backend="fft")
    assert s.shape == ref_s.shape == (3, 47 - 7 + 1, 61 - 7 + 1) and s.dtype == np.float32
    np.testing.assert_array_equal(c, ref_c)             # counts: integers after rounding
    np.testing.assert_allclose(s, ref_s, rtol=0, atol=ATOL)
    assert (s[c == 0] == 0).all()                       # no overlap -> score 0, as conv2d


@pytest.mark.parametrize("max_cells", [7 * 7, 20 * 20, 31 * 31, 10 ** 9])
def test_fft_tiling_matches_conv(max_cells):
    f, v, qf, qv = _inputs(seed=5)
    ref_s, ref_c = correlate(f, v, qf, qv, device="cpu")
    s, c = correlate_tiled(f, v, qf, qv, device="cpu", max_cells=max_cells, backend="fft")
    np.testing.assert_array_equal(c, ref_c)
    np.testing.assert_allclose(s, ref_s, rtol=0, atol=ATOL)
    with pytest.raises(ValueError, match="max_window_cells"):
        correlate_fft(f, v, qf, qv, device="cpu", max_cells=7 * 7 - 1)


def test_fft_channel_chunking_and_small_budget(monkeypatch):
    import geoloc.coarse.search as search
    f, v, qf, qv = _inputs(seed=7, D=40)
    ref_s, ref_c = correlate(f, v, qf, qv, device="cpu")
    monkeypatch.setattr(search, "FFT_CHUNK_BYTES", 1)        # one channel per product chunk
    monkeypatch.setattr(search, "FFT_QUERY_BYTES", 1)        # smallest tile: edge = 2n
    s, c = correlate_fft(f, v, qf, qv, device="cpu")
    np.testing.assert_array_equal(c, ref_c)
    np.testing.assert_allclose(s, ref_s, rtol=0, atol=ATOL)


def test_unknown_backend_is_rejected():
    f, v, qf, qv = _inputs()
    with pytest.raises(ValueError, match="backend"):
        correlate(f, v, qf, qv, device="cpu", backend="cufft")
    with pytest.raises(ValueError, match="backend"):
        correlate_tiled(f, v, qf, qv, device="cpu", backend="cufft")


def test_coarse_search_same_peaks_with_fft_backend():
    rng = np.random.default_rng(6)
    grid = make_grid(rng, hole=(5, 15, 50, 65))
    n = 21
    q = planted_query(grid, 23, 31, n, 4, 6, rng)
    e, nn = centre_of_grid_placement(23, 31, n)
    win = read_window(grid, (e + 300.0, nn - 200.0), 5000.0, n, 0.0)
    ref = coarse_search(win, q, CCFG, 5000.0, device="cpu")
    fft = {**CCFG, "search": {**CCFG["search"], "backend": "fft", "max_window_cells": 900}}
    res = coarse_search(win, q, fft, 5000.0, device="cpu")
    np.testing.assert_array_equal(res.allowed, ref.allowed)
    np.testing.assert_allclose(res.heat[res.allowed], ref.heat[ref.allowed], rtol=0, atol=ATOL)
    assert [(p["y"], p["x"], p["rotation_deg"]) for p in res.peaks] == \
        [(p["y"], p["x"], p["rotation_deg"]) for p in ref.peaks]
