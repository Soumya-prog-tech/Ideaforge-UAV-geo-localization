"""Search region (prior_disc | whole_map), tiled correlation, the blocked NMS and the truth-rank
diagnostics, on synthetic feature grids (no encoder, no map files)."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from geoloc.coarse import search
from geoloc.coarse.search import (coarse_search, correlate, correlate_tiled, nms_peaks,
                                  nms_peaks_blocked, search_window)
from geoloc.coarse.window import (SearchWindow, allowed_mask, placement_centres, read_window,
                                  window_cells)
from geoloc.eval.diagnostics import RANK_KEYS, truth_diagnostics
from test_coarse import CCFG, CELL, TF, centre_of_grid_placement, make_grid, planted_query, unit

WHOLE = {**CCFG, "search": {**CCFG["search"], "region": "whole_map"}}


# ---- region ------------------------------------------------------------------------------------

def test_whole_map_window_covers_the_grid_and_ignores_the_prior():
    rng = np.random.default_rng(1)
    grid = make_grid(rng, rows=40, cols=50, dim=4)
    n = 9
    far = tuple(TF @ (500.0, -400.0))                          # prior far off the grid
    assert read_window(grid, far, 300.0, n, 0.0) is None       # prior_disc: misses the grid
    win = read_window(grid, far, 300.0, n, 0.0, region="whole_map")
    assert win.region == "whole_map" and win.prior_en == (float(far[0]), float(far[1]))
    assert window_cells(TF, 40, 50, CELL, far, 300.0, n, 0.0, "whole_map") == (-5, 45, -5, 55)
    assert win.valid[5:45, 5:55].all() and win.valid.sum() == 40 * 50
    with pytest.raises(ValueError, match="region"):
        window_cells(TF, 40, 50, CELL, far, 300.0, n, 0.0, "everywhere")


def test_whole_map_allowed_mask_is_every_placement_with_enough_map():
    rng = np.random.default_rng(2)
    grid = make_grid(rng, rows=50, cols=60, dim=4, hole=(10, 30, 20, 45))
    n = 9
    prior = tuple(TF @ (30.0, 25.0))
    win = read_window(grid, prior, 200.0, n, 0.0, region="whole_map")
    qv = np.ones((2, n, n), bool)
    qv[1, :, :3] = False
    _, counts = correlate(win.features, win.valid, np.zeros((2, n, n, 4), np.float32), qv,
                          device="cpu")
    ok = allowed_mask(win, counts, qv.sum(axis=(1, 2)), n, 200.0, 0.5)
    need = 0.5 * qv.sum(axis=(1, 2))
    assert np.array_equal(ok, counts >= need[:, None, None] - 1e-6)
    disc = allowed_mask(SearchWindow(**{**win.__dict__, "region": "prior_disc"}), counts,
                        qv.sum(axis=(1, 2)), n, 200.0, 0.5)
    assert ok.sum() > disc.sum() > 0 and not (disc & ~ok).any()   # the disc is a subset


def test_whole_map_finds_a_place_outside_the_prior_disc():
    rng = np.random.default_rng(3)
    grid = make_grid(rng, rows=60, cols=70, dim=8)
    n, y0, x0 = 15, 40, 50
    q = planted_query(grid, y0, x0, n, 1, 3, rng)
    e, nn = centre_of_grid_placement(y0, x0, n)
    prior = (e - 600.0, nn + 500.0)                             # truth 781 m away
    disc = coarse_search(read_window(grid, prior, 400.0, n, 0.0), q, CCFG, 400.0, device="cpu")
    assert np.hypot(disc.peaks[0]["e"] - e, disc.peaks[0]["n"] - nn) > 100
    whole = coarse_search(read_window(grid, prior, 400.0, n, 0.0, region="whole_map"), q, WHOLE,
                          400.0, device="cpu")
    top = whole.peaks[0]
    assert np.isclose(top["e"], e) and np.isclose(top["n"], nn)
    assert np.isclose(top["score"], 1.0, atol=1e-3)
    assert whole.signals["allowed_km2"] > disc.signals["allowed_km2"]


def test_search_window_reuses_the_whole_map_window_with_each_prior():
    rng = np.random.default_rng(4)
    grid = make_grid(rng, rows=30, cols=30, dim=4)
    search._WHOLE_MAP.clear()
    a = search_window(grid, (1.0, 2.0), 300.0, 9, WHOLE)
    b = search_window(grid, (3.0, 4.0), 300.0, 9, WHOLE)
    assert a.features is b.features and a.prior_en == (1.0, 2.0) and b.prior_en == (3.0, 4.0)
    c = search_window(grid, tuple(TF @ (15.0, 15.0)), 100.0, 9, CCFG)       # prior_disc
    assert c.region == "prior_disc" and c.features.shape[0] < a.features.shape[0]
    search._WHOLE_MAP.clear()


# ---- tiling --------------------------------------------------------------------------------------

@pytest.mark.parametrize("max_cells", [20 * 20, 31 * 31, 10 ** 9])
def test_tiled_correlation_equals_untiled(max_cells):
    rng = np.random.default_rng(5)
    H, W, D, R, n = 47, 61, 6, 3, 7
    f = unit(rng, H, W, D).astype(np.float16)
    v = rng.random((H, W)) > 0.2
    f[~v] = 0
    qf = unit(rng, R, n, n, D)
    qv = rng.random((R, n, n)) > 0.3
    ref_s, ref_c = correlate(f, v, qf, qv, device="cpu")
    s, c = correlate_tiled(f, v, qf, qv, device="cpu", max_cells=max_cells)
    assert s.shape == ref_s.shape == (R, H - n + 1, W - n + 1)
    np.testing.assert_allclose(s, ref_s, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(c, ref_c)
    with pytest.raises(ValueError, match="max_window_cells"):
        correlate_tiled(f, v, qf, qv, device="cpu", max_cells=n * n - 1)
    s1, _ = correlate_tiled(f, v, qf, qv, device="cpu", max_cells=n * n)   # one placement per tile
    np.testing.assert_allclose(s1, ref_s, rtol=0, atol=1e-6)


def test_prior_disc_search_is_unchanged_by_tiling_and_by_the_region_key():
    rng = np.random.default_rng(6)
    grid = make_grid(rng, hole=(5, 15, 50, 65))
    n = 21
    q = planted_query(grid, 23, 31, n, 4, 6, rng)
    e, nn = centre_of_grid_placement(23, 31, n)
    win = read_window(grid, (e + 300.0, nn - 200.0), 5000.0, n, 0.0)
    ref = coarse_search(win, q, CCFG, 5000.0, device="cpu")              # no region / tiling keys
    tiled = {**CCFG, "search": {**CCFG["search"], "region": "prior_disc", "max_window_cells": 900}}
    res = coarse_search(win, q, tiled, 5000.0, device="cpu")
    np.testing.assert_allclose(res.heat, ref.heat, rtol=0, atol=1e-6)
    assert [(p["y"], p["x"], p["rotation_deg"]) for p in res.peaks] == \
        [(p["y"], p["x"], p["rotation_deg"]) for p in ref.peaks]
    assert res.signals.keys() == ref.signals.keys()
    assert all(np.isclose(res.signals[k], ref.signals[k], equal_nan=True) for k in ref.signals)


# ---- blocked NMS ---------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(4))
def test_blocked_nms_equals_nms(seed):
    rng = np.random.default_rng(seed)
    heat = np.round(rng.random((90, 130)), 2).astype(np.float32)        # many exact ties
    heat[rng.random(heat.shape) < 0.2] = -np.inf
    for radius, k in ((3.0, 40), (5.5, 500), (1.0, 2000)):
        assert nms_peaks_blocked(heat, radius, k, block=16) == nms_peaks(heat, radius, k)
    full = nms_peaks(heat, 4.0, 10 ** 6)
    stop = nms_peaks_blocked(heat, 4.0, 10 ** 6, stop_below=0.5, block=32)
    assert stop == [p for p in full if heat[p] >= 0.5]


# ---- truth rank ----------------------------------------------------------------------------------

def _result(heat, peaks_yx, n=5, cell=10.0, footprint=(80.0, 80.0)):
    """A CoarseResult-like object on a 10 m grid; NMS radius = 0.5 x 80 / 10 = 4 cells."""
    win = SearchWindow(np.zeros((1, 1, 1), np.float16), np.zeros((1, 1), bool), 0, 0,
                       TF.__class__(cell, 0, 0.0, 0, -cell, 0.0), cell, 32650, (0.0, 0.0))
    allowed = np.isfinite(heat)
    vals = heat[allowed]
    peaks = []
    for y, x in peaks_yx:
        e, nn = placement_centres(win, y, x, n)
        peaks.append({"y": y, "x": x, "e": float(e), "n": float(nn), "score": float(heat[y, x])})
    res = SimpleNamespace(heat=heat, allowed=allowed, rot_idx=np.zeros(heat.shape, int),
                          offsets_deg=np.array([0.0]), window=win, peaks=peaks,
                          signals={"heat_mean": float(vals.mean()), "heat_std": float(vals.std())})
    q = SimpleNamespace(n=n, footprint_m=(footprint[0], footprint[1], np.hypot(*footprint)))
    return res, q


def _truth_en(res, q, y, x):
    e, nn = placement_centres(res.window, y, x, q.n)
    return float(e), float(nn)


RCFG = {"nms": {"radius_frac": 0.5, "top_k": 3}, "diag_max_peaks": 1000, "diag_hit_m": 100.0}


def test_rank_counts_distinct_places_and_skips_the_truth_neighbourhood():
    heat = np.full((60, 60), 0.1, np.float32)
    heat[:2] = -np.inf                                            # not allowed
    heat[30, 30] = 0.60                                           # truth placement
    heat[31, 31] = 0.62                                           # a cell off the truth: excluded
    for (y, x), s in {(10, 10): 0.9, (10, 12): 0.85, (45, 50): 0.8, (20, 50): 0.7,
                      (50, 10): 0.55}.items():
        heat[y, x] = s                                            # (10, 12) is within (10, 10)'s radius
    res, q = _result(heat, [(10, 10), (45, 50), (20, 50)])
    d = truth_diagnostics(res, q, _truth_en(res, q, 30, 30), RCFG)
    assert d["gt_truth_score"] == pytest.approx(0.6)
    assert d["gt_distinct_above"] == 3                            # 0.9, 0.8, 0.7 (0.85 suppressed)
    assert d["gt_peak_rank"] == 4 and d["gt_hit_rank"] == 4       # the 0.62 peak is the 4th
    assert d["gt_in_topk"] is False and d["gt_rank_capped"] is False
    assert d["gt_truth_z"] == pytest.approx((0.6 - res.signals["heat_mean"]) / res.signals["heat_std"])
    assert d["gt_truth_frac_above"] == pytest.approx(5 / heat[2:].size)   # cells, not places
    res2, _ = _result(heat, [(10, 10), (31, 31)])
    assert truth_diagnostics(res2, q, _truth_en(res2, q, 30, 30), RCFG)["gt_in_topk"] is True


def test_rank_cap_and_truth_outside():
    heat = np.full((80, 80), 0.1, np.float32)
    for k in range(30):
        heat[5 + 2 * (k // 6) * 6 % 70, 5 + (k % 6) * 12] = 0.9 - 0.01 * k   # 30 separated decoys
    heat[70, 70] = 0.3
    res, q = _result(heat, [])
    cfg = {**RCFG, "diag_max_peaks": 10}
    d = truth_diagnostics(res, q, _truth_en(res, q, 70, 70), cfg)
    assert d["gt_rank_capped"] is True and d["gt_distinct_above"] == 10   # a lower bound
    assert np.isnan(d["gt_hit_rank"])
    full = truth_diagnostics(res, q, _truth_en(res, q, 70, 70), RCFG)
    assert full["gt_rank_capped"] is False and full["gt_distinct_above"] >= 25
    out = truth_diagnostics(res, q, _truth_en(res, q, 500, 500), RCFG)    # off the window
    assert out["gt_truth_allowed"] is False and all(np.isnan(out[k]) for k in RANK_KEYS)
    legacy = truth_diagnostics(res, q, _truth_en(res, q, 70, 70))           # no ccfg: old keys
    assert not set(RANK_KEYS) & set(legacy)


def test_planted_search_truth_is_rank_one():
    rng = np.random.default_rng(7)
    grid = make_grid(rng)
    n = 21
    q = planted_query(grid, 23, 31, n, 4, 6, rng)
    e, nn = centre_of_grid_placement(23, 31, n)
    res = coarse_search(read_window(grid, (e + 300.0, nn - 200.0), 5000.0, n, 0.0), q, CCFG, 5000.0,
                        device="cpu")
    d = truth_diagnostics(res, q, (float(e), float(nn)), {**copy.deepcopy(CCFG),
                                                           "diag_max_peaks": 1000, "diag_hit_m": 100})
    assert d["gt_peak_rank"] == 1 and d["gt_hit_rank"] == 1 and d["gt_in_topk"] is True
    assert d["gt_truth_z"] > 5
