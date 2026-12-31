"""Stage 6a coarse search on synthetic feature grids (no encoder, no map files)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rasterio import Affine

from geoloc.coarse.query import (QueryFeatures, canvas_cells, encode_canvases, fill_empty,
                                 footprint_size_m, normalise_rotations, query_cell_valid,
                                 rotation_offsets)
from geoloc.coarse.search import (coarse_search, correlate, nms_peaks, rotation_curve,
                                  weighted_spread_m)
from geoloc.coarse.window import (SearchWindow, allowed_mask, placement_centres,
                                  placement_of_centre, read_window)
from geoloc.offline.features import PCA

CELL = 16.0
TF = Affine(CELL, 0.0, 500_000.0, 0.0, -CELL, 3_300_000.0)   # grid cell (col, row) -> (E, N)
CCFG = {"cell_m": CELL, "rotation": {"max_deg": 30, "step_deg": 4}, "scales": [1.0],
        "query": {"fill": "mean", "min_valid_frac": 0.5, "erode_cells": 0, "max_batch": 0},
        "window": {"margin_m": 0.0, "min_map_overlap": 0.5}, "search": {"fp16": False},
        "nms": {"top_k": 5, "radius_frac": 0.5}, "spread_top_n": 5}


def unit(rng, *shape):
    v = rng.normal(size=shape).astype(np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def footprint_mask(n: int, angle_deg: float, w_frac=0.8, h_frac=0.5) -> np.ndarray:
    """(n, n) bool: a rotated rectangle around the centre cell (like a rotated photo)."""
    yy, xx = np.mgrid[0:n, 0:n] + 0.5 - n / 2
    a = np.radians(angle_deg)
    u = xx * np.cos(a) + yy * np.sin(a)
    v = -xx * np.sin(a) + yy * np.cos(a)
    return (np.abs(u) <= w_frac * n / 2) & (np.abs(v) <= h_frac * n / 2)


def make_grid(rng, rows=60, cols=70, dim=8, hole=None):
    f = unit(rng, rows, cols, dim)
    valid = np.ones((rows, cols), bool)
    if hole is not None:
        r0, r1, c0, c1 = hole
        valid[r0:r1, c0:c1] = False
    f[~valid] = 0
    return SimpleNamespace(features=f.astype(np.float16), valid=valid, transform=TF,
                           cell_m=CELL, epsg=32650)


def planted_query(grid, y0, x0, n, true_r, R, rng, angle=20.0):
    """R rotations of an n x n query; rotation true_r is the grid patch at (y0, x0) (top-left,
    grid cells, may hang off the grid), the others are random. Footprint-shaped masks."""
    D = grid.features.shape[2]
    feats = unit(rng, R, n, n, D)
    valid = np.stack([footprint_mask(n, angle + 7 * r) for r in range(R)])
    patch = np.zeros((n, n, D), np.float32)
    pv = np.zeros((n, n), bool)
    rows, cols = grid.valid.shape
    for i in range(n):
        for j in range(n):
            if 0 <= y0 + i < rows and 0 <= x0 + j < cols:
                patch[i, j] = grid.features[y0 + i, x0 + j]
                pv[i, j] = grid.valid[y0 + i, x0 + j]
    feats[true_r] = np.where(pv[..., None], patch, unit(rng, n, n, D))
    feats[~valid] = 0
    return QueryFeatures(feats, valid, rotation_offsets(CCFG["rotation"])[:R], np.zeros(0),
                         np.zeros(0), CELL, n, (n * CELL * 0.8, n * CELL * 0.5, n * CELL))


def centre_of_grid_placement(y0, x0, n):
    """UTM centre of the canvas whose top-left is grid cell (y0, x0)."""
    return TF @ (x0 + n / 2, y0 + n / 2)


# ---- query helpers -------------------------------------------------------------------------

def test_rotation_offsets_symmetric_with_zero():
    off = rotation_offsets({"max_deg": 30, "step_deg": 4})
    assert len(off) == 15 and off[0] == -28 and off[-1] == 28 and 0 in off
    assert np.allclose(np.diff(off), 4)
    # every heading error within +-30 is at most 2 deg from a tried offset
    errs = np.linspace(-30, 30, 601)
    assert np.abs(errs[:, None] - off[None]).min(axis=1).max() <= 2 + 1e-9


def test_canvas_cells_is_odd_and_covers_diagonal():
    for d in (100.0, 160.0, 161.0, 590.0):
        n = canvas_cells(d, CELL)
        assert n % 2 == 1 and n * CELL >= d and (n - 2) * CELL < d


@pytest.mark.parametrize("mode", ["zero", "mean", "pushpull"])
def test_fill_keeps_photo_pixels(mode):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (70, 90, 3), dtype=np.uint8)
    valid = footprint_mask(90, 30)[:70]
    out = fill_empty(img, valid, mode)
    assert np.array_equal(out[valid], img[valid])
    if mode == "zero":
        assert (out[~valid] == 0).all()


def test_pushpull_extends_constant_and_is_smooth():
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, :32] = (200, 100, 50)
    valid = np.zeros((64, 64), bool)
    valid[:, :32] = True
    out = fill_empty(img, valid, "pushpull")
    assert np.abs(out.astype(int) - [200, 100, 50]).max() <= 1   # constant photo -> constant


def test_query_cell_valid_threshold_and_erosion():
    vpx = np.zeros((14 * 5, 14 * 5), bool)
    vpx[:, :14 * 3 + 7] = True                       # 3 full columns + one half column
    ok = query_cell_valid(vpx, 14, 0.5)
    assert ok[:, :4].all() and not ok[:, 4:].any()   # half-covered cell counts at 0.5
    er = query_cell_valid(vpx, 14, 0.5, erode_cells=1)
    assert not er[0].any() and not er[:, 3].any() and er[1:4, 1:3].all()


class StubEncoder:
    """Token = linear function of the patch mean colour (no context)."""
    patch_px = 14

    def __init__(self):
        self.W = np.random.default_rng(3).normal(size=(3, 16)).astype(np.float32)
        self.calls = 0

    def __call__(self, tiles, masks=None, mask_mode="token"):
        self.calls += 1
        b, h, w, _ = tiles.shape
        x = tiles.reshape(b, h // 14, 14, w // 14, 14, 3).astype(np.float32).mean(axis=(2, 4))
        return (x / 255) @ self.W + 0.1


def test_encode_canvases_batched_unit_and_masked():
    rng = np.random.default_rng(1)
    n, R = 7, 3
    canv = rng.integers(0, 256, (R, n * 14, n * 14, 3), dtype=np.uint8)
    vpx = np.stack([np.repeat(np.repeat(footprint_mask(n, 10 * r), 14, 0), 14, 1)
                    for r in range(R)])
    pca = PCA(np.zeros(16, np.float32), np.eye(16, dtype=np.float32)[:6],
              np.ones(6, np.float32) / 6, 100)
    enc = StubEncoder()
    f, valid, filled = encode_canvases(canv, vpx, enc, pca, {"fill": "mean", "min_valid_frac": 0.5,
                                                            "max_batch": 0})
    assert enc.calls == 1                             # all rotations in one forward pass
    assert f.shape == (R, n, n, 6) and valid.shape == (R, n, n)
    assert np.allclose(np.linalg.norm(f[valid], axis=-1), 1, atol=1e-5)
    assert (f[~valid] == 0).all()
    assert np.array_equal(valid, np.stack([footprint_mask(n, 10 * r) for r in range(R)]))


def test_normalise_rotations_same_canvas_any_heading():
    cam = {"width_px": 600, "height_px": 400, "hfov_deg": 52.5, "calibrated": True}
    row = pd.Series({"lat": 29.8, "lon": 115.9, "agl": 400.0, "phi1": 37.0})
    img = np.full((400, 600, 3), 128, np.uint8)
    fw, fh, diag = footprint_size_m(row, cam, 32650)
    assert np.isclose(diag, np.hypot(fw, fh)) and fw > fh
    n = canvas_cells(diag, CELL)
    offs = [-28.0, 0.0, 53.0]
    canv, vpx = normalise_rotations(img, row, cam, CELL / 14, 32650, offs, n * 14,
                                    centre_en=(400_000.0, 3_300_000.0))
    assert canv.shape == (3, n * 14, n * 14, 3)
    area = vpx.sum(axis=(1, 2)) * (CELL / 14) ** 2
    assert np.allclose(area, fw * fh, rtol=0.03)      # the whole photo is on the canvas
    assert not vpx[:, 0].any() and not vpx[:, -1].any() and not vpx[:, :, 0].any()


# ---- correlation, masks, coordinates -------------------------------------------------------

def test_planted_query_found_exactly():
    rng = np.random.default_rng(2)
    grid = make_grid(rng, hole=(5, 15, 50, 65))
    n, R, true_r, y0, x0 = 21, 6, 4, 23, 31
    q = planted_query(grid, y0, x0, n, true_r, R, rng)
    e, nn = centre_of_grid_placement(y0, x0, n)
    win = read_window(grid, (e + 300.0, nn - 200.0), 5000.0, n, 0.0)
    res = coarse_search(win, q, CCFG, 5000.0, device="cpu")
    top = res.peaks[0]
    assert np.isclose(top["score"], 1.0, atol=1e-3)
    assert top["rotation_deg"] == q.offsets_deg[true_r]
    assert np.isclose(top["e"], e) and np.isclose(top["n"], nn)
    assert (top["y"] + win.row0, top["x"] + win.col0) == (y0, x0)
    assert res.signals["s1"] > res.signals["s2"] and res.signals["z"] > 5
    assert np.nanargmax(res.curve) == true_r


def test_counts_match_brute_force_at_map_edge():
    rng = np.random.default_rng(4)
    grid = make_grid(rng, rows=30, cols=40, dim=4, hole=(0, 8, 0, 10))
    n = 9
    win = read_window(grid, tuple(TF @ (1, 1)), 300.0, n, 0.0)   # prior at the grid corner
    assert win.row0 < 0 and win.col0 < 0                          # padded past the grid
    assert not win.valid[:-win.row0].any() and not win.valid[:, :-win.col0].any()
    qv = np.stack([footprint_mask(n, a) for a in (0, 33)])
    qf = unit(rng, 2, n, n, 4) * qv[..., None]
    scores, counts = correlate(win.features, win.valid, qf, qv, device="cpu")
    F = win.features.astype(np.float32)
    for r in range(2):
        for y, x in [(0, 0), (3, 5), (counts.shape[1] - 1, counts.shape[2] - 1), (7, 2)]:
            mv = win.valid[y:y + n, x:x + n]
            both = mv & qv[r]
            assert counts[r, y, x] == both.sum()
            ref = np.sum(F[y:y + n, x:x + n] * qf[r], axis=-1)[both].mean() if both.any() else 0
            assert np.isclose(scores[r, y, x], ref, atol=1e-4)


def test_query_hanging_off_the_map_is_found():
    rng = np.random.default_rng(5)
    grid = make_grid(rng)
    n, y0, x0 = 21, -6, 55                       # canvas sticks out of the top and right
    q = planted_query(grid, y0, x0, n, 2, 4, rng, angle=0.0)
    e, nn = centre_of_grid_placement(y0, x0, n)
    win = read_window(grid, (e - 500.0, nn - 400.0), 5000.0, n, 0.0)
    res = coarse_search(win, q, CCFG, 5000.0, device="cpu")
    assert np.isclose(res.peaks[0]["e"], e) and np.isclose(res.peaks[0]["n"], nn)
    assert np.isclose(res.peaks[0]["score"], 1.0, atol=1e-3)


def test_allowed_mask_disc_and_overlap():
    rng = np.random.default_rng(6)
    grid = make_grid(rng, rows=80, cols=80, dim=4, hole=(0, 80, 60, 80))
    n = 11
    prior = tuple(TF @ (40.5, 40.5))
    win = read_window(grid, prior, 320.0, n, 0.0)
    qv = np.ones((1, n, n), bool)
    _, counts = correlate(win.features, win.valid, np.zeros((1, n, n, 4), np.float32), qv,
                          device="cpu")
    ok = allowed_mask(win, counts, qv.sum(axis=(1, 2)), n, 320.0, 0.5)[0]
    ys, xs = np.mgrid[0:ok.shape[0], 0:ok.shape[1]]
    e, nn = placement_centres(win, ys, xs, n)
    d = np.hypot(e - prior[0], nn - prior[1])
    assert (d[ok] <= 320.0).all()
    on_map = counts[0] >= 0.5 * n * n
    assert np.array_equal(ok, (d <= 320.0) & on_map)
    assert ok.any() and (~ok & (d <= 320.0)).any()   # the hole on the right removes some


def test_placement_centre_round_trip():
    win = SearchWindow(np.zeros((5, 5, 1), np.float16), np.zeros((5, 5), bool), -7, 12, TF,
                       CELL, 32650, (0.0, 0.0))
    n = 13
    e, nn = placement_centres(win, 3, 4, n)
    # top-left of the canvas = grid cell (row -7 + 3, col 12 + 4); centre = +6.5 cells
    assert np.isclose(e, 500_000 + (16 + 6.5) * CELL)
    assert np.isclose(nn, 3_300_000 - (-4 + 6.5) * CELL)
    y, x = placement_of_centre(win, e, nn, n)
    assert np.isclose(y, 3) and np.isclose(x, 4)
    assert win.transform @ (0, 0) == TF @ (12, -7)


def test_nms_separation_and_spread():
    heat = np.full((50, 50), -np.inf, np.float32)
    heat[10:40, 10:40] = 0.1
    heat[20, 20], heat[21, 21], heat[35, 12] = 0.9, 0.85, 0.5
    pk = nms_peaks(heat, 4.0, 10)
    assert pk[0] == (20, 20) and (21, 21) not in pk and (35, 12) in pk
    for i in range(len(pk)):
        for j in range(i):
            assert np.hypot(pk[i][0] - pk[j][0], pk[i][1] - pk[j][1]) > 4.0
    assert weighted_spread_m(np.array([0.0]), np.array([0.0]), np.array([1.0])) == 0.0
    assert np.isclose(weighted_spread_m(np.array([0.0, 100.0]), np.zeros(2),
                                        np.array([1.0, 1.0])), 50.0)


def test_rotation_curve_picks_best_nearby():
    s = np.full((3, 20, 20), -np.inf, np.float32)
    s[0, 10, 10], s[1, 11, 10], s[2, 15, 15] = 0.5, 0.7, 0.9
    c = rotation_curve(s, (10, 10), 2.0)
    assert np.isclose(c[0], 0.5) and np.isclose(c[1], 0.7) and np.isnan(c[2])
