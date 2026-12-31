"""geoloc/eval/failure.py on synthetic data: collapse statistics, map rasters and window
statistics, water proxy, stripe spectra."""

import numpy as np
import pandas as pd
import pytest

from geoloc.eval import failure as fl


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


# ---- A. collapse ------------------------------------------------------------------------------

def test_collapsed_query_vs_scattered_map():
    rng = np.random.default_rng(0)
    D = 32
    offset = _unit(rng.normal(size=D))
    query = _unit(offset * 4 + 0.3 * rng.normal(size=(9, 9, D))).astype(np.float32)
    mapw = _unit(rng.normal(size=(9, 9, D))).astype(np.float32)
    v = np.ones((9, 9), bool)
    v[0, 0] = False
    qc, mc = fl.cos_to_own_mean(query, v), fl.cos_to_own_mean(mapw, v)
    assert qc.shape == (80,) and qc.mean() > 0.9 and mc.mean() < 0.4
    d, nq = fl.unit_mean(query, v)
    assert np.isclose(np.linalg.norm(d), 1) and d @ offset > 0.99 and nq > 0.9
    assert fl.unit_mean(mapw, v)[1] < 0.3
    proj_q = offset * 15 + rng.normal(size=(9, 9, D))     # |offset| 15 vs noise ~ sqrt(32)
    proj_m = rng.normal(size=(9, 9, D))
    assert fl.pre_norm_offset(proj_q, v) > 0.8 and fl.pre_norm_offset(proj_m, v) < 0.2
    assert np.isnan(fl.unit_mean(query, np.zeros((9, 9), bool))[1])


def test_random_window_and_direction_cos_and_top_share():
    rng = np.random.default_rng(1)
    F = _unit(rng.normal(size=(40, 50, 8))).astype(np.float32)
    V = np.ones((40, 50), bool)
    V[:, :30] = False
    f, v = fl.random_window(F, V, 7, rng, min_valid=1.0)
    assert f.shape == (7, 7, 8) and v.all()
    assert fl.random_window(F, np.zeros_like(V), 7, rng, tries=20) is None
    d = np.zeros(8, np.float32)
    d[0] = 1
    c = fl.direction_cos(F, V, d, chunk=7)
    assert np.isnan(c[:, :30]).all() and np.allclose(c[:, 30:], F[:, 30:, 0])
    mask = np.zeros((40, 50), bool)
    mask[c > np.nanquantile(c, 0.9)] = True                  # the mask is where the score is high
    share = fl.top_share(c, {"m": mask, "none": np.zeros_like(mask)}, V, frac=0.05)
    assert share["m"][0] == 1.0 and share["m"][1] == pytest.approx(0.1, abs=0.02)
    assert share["none"] == (0.0, 0.0)


# ---- B. rasters and windows ---------------------------------------------------------------------

def _map(H=80, W=120, gsd=2.0, cell=8.0):
    """Textured land with a flat uniform 'lake' (rows 20-40, cols 60-100) and a no-data wedge
    (cols 0-10)."""
    rng = np.random.default_rng(2)
    rgb = rng.integers(40, 220, (3, H, W)).astype(np.uint8)
    rgb[:, 20:40, 60:100] = np.array([30, 60, 80], np.uint8)[:, None, None]
    valid = np.ones((H, W), bool)
    valid[:, :10] = False
    rgb[:, ~valid] = 0
    return fl.build_rasters(rgb, valid, gsd, cell, 1000.0, 5000.0)


def test_build_rasters_water_and_distance():
    r = _map()
    assert r.texture_cell.shape == (20, 30) and r.water_cell.shape == (20, 30)
    lake = r.water_cell[6:9, 16:24]                          # cells fully inside the lake
    assert lake.all() and r.water_cell[:, 2:].sum() <= lake.size + 12
    assert not r.water[:, :10].any() and r.texture[23:37, 63:97].max() < 0.05   # interior
    assert r.dist_invalid_m[0, 9] == 0 and r.dist_invalid_m[0, 10] == pytest.approx(2.0)
    assert r.dist_invalid_m[0, 30] == pytest.approx(42.0)


def test_window_stats_and_classify():
    r = _map()
    e = r.left + np.array([160.0, 30.0, 200.0])             # lake centre / no-data edge / land
    n = r.top - np.array([60.0, 60.0, 130.0])
    s = fl.window_stats(r, e, n, np.array([8.0, 16.0, 16.0]))   # lake: inside its edge cells
    assert s.water_share[0] > 0.9 and s.invalid_share[0] == 0 and s.texture[0] < 0.05
    assert s.invalid_share[1] == pytest.approx(3 / 16) and s.dist_invalid_m[1] < 16   # cols 7-9 of 7-22
    assert s.water_share[2] < 0.2 and s.texture[2] > 0.1 and s.invalid_share[2] == 0   # proxy is relative
    off = fl.window_stats(r, r.left - 500.0, r.top + 500.0, 16.0)   # entirely off the raster
    assert off.invalid_share[0] == 1.0
    c = fl.classify(s, texture_lo=0.05)
    assert c.low_texture.tolist() == [True, False, False]
    assert c.touches_nodata.tolist() == [False, True, False]
    assert c.water.tolist() == [True, False, False] and c["any"].tolist() == [True, True, False]


def test_block_mean_and_gradient():
    a = np.arange(16, dtype=float).reshape(4, 4)
    assert fl.block_mean(a, 2).tolist() == [[2.5, 4.5], [10.5, 12.5]]
    flat = fl.gradient_magnitude(np.full((20, 20), 100.0))
    edge = np.zeros((20, 20))
    edge[:, 10:] = 255
    assert flat.max() < 1e-6 and fl.gradient_magnitude(edge)[:, 9:11].max() > 0.5


# ---- C. stripes -------------------------------------------------------------------------------------

def test_strongest_line_finds_the_period():
    rng = np.random.default_rng(3)
    rows, cols = 200, 360
    x = np.arange(cols)
    a = rng.normal(size=(rows, cols)) + 1.5 * np.sin(2 * np.pi * x / 18.0)[None, :]
    v = np.ones((rows, cols), bool)
    v[:20] = False
    f, P = fl.line_spectrum(a, v, axis=1)
    (period, rel), *_ = fl.strongest_lines(f, P)
    assert period == pytest.approx(18.0, abs=0.3) and rel > 20
    fy, Py = fl.line_spectrum(a, v, axis=0)
    assert fl.strongest_lines(fy, Py)[0][1] < 5               # nothing along y
    F = np.stack([a, rng.normal(size=a.shape)], axis=-1)
    fg, Pg = fl.grid_spectrum(F, v, axis=1)
    assert fl.strongest_lines(fg, Pg)[0][0] == pytest.approx(18.0, abs=0.3)
