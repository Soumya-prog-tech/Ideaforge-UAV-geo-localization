"""Coarse CropTTA on synthetic feature grids (no GPU, no DINO): crops, cell vectors, batched
correlation, signals (geoloc/coarse/croptta.py)."""

import numpy as np
import pytest
from rasterio import Affine

from geoloc.coarse import croptta as C
from geoloc.coarse.query import center_cells
from geoloc.coarse.search import correlate, correlate_tiled
from geoloc.coarse.window import SearchWindow, placement_centres

D, N, H = 32, 9, 40
CELL = 8.0
CCFG = {"search": {"fp16": False, "max_window_cells": None}, "window": {"min_map_overlap": 0.5},
        "nms": {"radius_frac": 0.5, "top_k": 10}, "diag_max_peaks": 200}
CC = {"layouts": ["corners"], "keep_frac": 0.75, "min_cells_frac": 0.4, "min_cells": 20, "recenter": "none"}
P0 = (20, 15)                                   # true placement (y, x) of the canvas's top-left cell


def unit(rng, *shape):
    v = rng.normal(size=(*shape, D)).astype(np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def make_window(seed=0):
    rng = np.random.default_rng(seed)
    feat = unit(rng, H, H)
    win = SearchWindow(feat.astype(np.float16), np.ones((H, H), bool), 0, 0,
                       Affine(CELL, 0, 700000.0, 0, -CELL, 3000000.0), CELL, 32650,
                       (700000.0 + 20 * CELL, 3000000.0 - 20 * CELL), "whole_map")
    return win, rng


def p0_en(win):
    e, n = placement_centres(win, P0[0], P0[1], N)
    return float(e), float(n)


def query_from_window(win, region=None, seed=1):
    """Canvas cells equal to the window at P0 (a perfect match); outside `region` (a boolean n x n
    mask) they are independent random unit vectors instead."""
    rng = np.random.default_rng(seed)
    q = np.asarray(win.features[P0[0]:P0[0] + N, P0[1]:P0[1] + N], np.float32).copy()
    if region is not None:
        q = np.where(region[..., None], q, unit(rng, N, N))
    return q


def run_crops(win, raw, centred, valid, cc=CC, radius_cells=4.0):
    masks, names, _ = C.crop_masks(valid, cc)
    feats = C.crop_cells(raw, centred, masks, cc["recenter"])
    out = C.crop_search(win, feats, masks, N, radius_cells, CCFG, 5000.0, p0_en(win), "cpu")
    return out, masks, names


# ---- (a) a perfect match: every crop finds the same place ---------------------------------------

@pytest.mark.parametrize("recenter", ["none", "crop"])
def test_perfect_match_every_crop_finds_p0(recenter):
    win, _ = make_window()
    q = query_from_window(win)
    valid = np.ones((N, N), bool)
    centred = center_cells(q[None], valid[None])[0]
    cc = {**CC, "recenter": recenter, "layouts": ["corners", "centre", "halves"]}
    out, masks, names = run_crops(win, q, centred, valid, cc)
    assert len(names) == 9                                              # 4 corners + centre + 4 halves
    e0, n0 = p0_en(win)
    assert np.allclose(out["e"], e0) and np.allclose(out["n"], n0)
    sig = C.crop_signals(out["e"], out["n"], out["s1"], out["s2"], out["p0_rank"], (e0, n0),
                         [(e0, n0), (e0 + 500, n0)], sigma_m=8.0)
    assert sig["crop_dmax_sigma"] == 0 and sig["crop_agree_frac"] == 1 and sig["crop_dstd_sigma"] == 0
    assert sig["crop_rank_of_P0"] == 1 and sig["n_crops_used"] == 9
    assert sig["crop_votes"] == [9, 0] and sig["crop_votes_top1"] == 9


# ---- (b) a match carried by one sub-region: crops without it move away ----------------------------

def test_match_carried_by_one_subregion_moves_the_other_crops():
    win, _ = make_window(seed=3)
    region = np.zeros((N, N), bool)
    region[:3, :3] = True                                              # 9 cells in the top-left corner
    q = query_from_window(win, region)
    valid = np.ones((N, N), bool)
    out, masks, names = run_crops(win, q, q, valid)
    e0, n0 = p0_en(win)
    d = np.hypot(out["e"] - e0, out["n"] - n0)
    by = dict(zip(names, d))
    assert by["corner_tl"] == 0                                         # the crop that keeps the region
    assert by["corner_br"] > CELL and by["corner_tr"] > CELL and by["corner_bl"] > CELL
    sig = C.crop_signals(out["e"], out["n"], out["s1"], out["s2"], out["p0_rank"], (e0, n0),
                         [(e0, n0)], sigma_m=CELL)
    assert sig["crop_dmax_sigma"] > 1 and sig["crop_agree_frac"] == 0.25
    assert sig["crop_rank_of_P0"] > 1                                   # P0 is no longer the best place there
    assert sig["crop_votes_top1"] == 1


# ---- (c) masking keeps the canvas-centre meaning ------------------------------------------------

def test_crop_peak_equals_the_full_peak_for_a_perfect_match():
    win, _ = make_window(seed=5)
    q = query_from_window(win)
    valid = np.ones((N, N), bool)
    full = C.crop_search(win, q[None], valid[None], N, 4.0, CCFG, 5000.0, p0_en(win), "cpu")
    crops, _, _ = run_crops(win, q, q, valid)
    assert np.allclose(crops["e"], full["e"][0]) and np.allclose(crops["n"], full["n"][0])
    assert (full["e"][0], full["n"][0]) == pytest.approx(p0_en(win))     # the centre of the canvas at P0
    assert full["s1"][0] == pytest.approx(1.0, abs=2e-3)                  # fp16 window: mean cosine ~ 1
    assert full["p0_rank"][0] == 1


# ---- (d) batched correlation == per-crop correlation (and tiled) --------------------------------

def test_batched_crop_correlation_equals_per_crop_and_tiled():
    win, rng = make_window(seed=7)
    q = query_from_window(win, np.arange(N * N).reshape(N, N) % 3 == 0)
    valid = np.ones((N, N), bool)
    valid[:, -1] = False
    masks, _, _ = C.crop_masks(valid, {**CC, "layouts": ["corners", "centre"]})
    feats = C.crop_cells(q, q, masks, "none")
    s, c = correlate(win.features, win.valid, feats, masks, "cpu")
    for k in range(len(masks)):
        sk, ck = correlate(win.features, win.valid, feats[k:k + 1], masks[k:k + 1], "cpu")
        assert np.allclose(s[k], sk[0], atol=1e-6) and np.array_equal(c[k], ck[0])
    st, ct = correlate_tiled(win.features, win.valid, feats, masks, "cpu", False, max_cells=25 * 25)
    assert np.allclose(s, st, atol=1e-6) and np.array_equal(c, ct)
    cfg = {**CCFG, "search": {**CCFG["search"], "max_window_cells": 25 * 25}}
    a = C.crop_search(win, feats, masks, N, 4.0, CCFG, 5000.0, p0_en(win), "cpu")
    b = C.crop_search(win, feats, masks, N, 4.0, cfg, 5000.0, p0_en(win), "cpu")
    for k in ("e", "n", "s1", "s2", "p0_rank"):
        assert np.allclose(a[k], b[k], equal_nan=True), k


def test_crop_overlap_rule_uses_the_crops_own_cells():
    win, _ = make_window()
    block = np.zeros((H, H), bool)
    block[P0[0] + 1:P0[0] + 8, P0[1] + 1:P0[1] + 8] = True              # map only under the centre crop (7 x 7)
    win = SearchWindow(win.features, block, 0, 0, win.grid_transform, CELL, 32650, win.prior_en, "whole_map")
    valid = np.ones((N, N), bool)
    q = query_from_window(win)
    masks, names, _ = C.crop_masks(valid, {**CC, "layouts": ["centre"]})
    assert masks.sum() == 49
    strict = {**CCFG, "window": {"min_map_overlap": 0.9}}
    out = C.crop_search(win, C.crop_cells(q, q, masks, "none"), masks, N, 4.0, strict, 5000.0, p0_en(win), "cpu")
    # all 49 of the crop's cells have map: 49 >= 0.9 * 49. Measured against the full photo's 81 cells
    # (0.9 * 81 = 73) the placement would be refused.
    assert (out["e"][0], out["n"][0]) == pytest.approx(p0_en(win)) and out["p0_rank"][0] == 1
    full = C.crop_search(win, q[None], valid[None], N, 4.0, strict, 5000.0, p0_en(win), "cpu")
    assert np.isnan(full["e"][0]) and np.isnan(full["p0_rank"][0])        # the full photo has no allowed placement


# ---- (e) recentering ---------------------------------------------------------------------------

def test_recenter_crop_differs_from_none():
    rng = np.random.default_rng(11)
    raw = unit(rng, N, N) + 0.5                                         # a shared direction, as in a thermal photo
    raw = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
    valid = np.ones((N, N), bool)
    centred = center_cells(raw[None], valid[None])[0]
    masks, names, _ = C.crop_masks(valid, CC)
    a = C.crop_cells(raw, centred, masks, "crop")
    b = C.crop_cells(raw, centred, masks, "none")
    assert a.shape == b.shape == (4, N, N, D)
    for k, m in enumerate(masks):
        assert not a[k][~m].any() and not b[k][~m].any()                # nothing outside the crop
        assert np.array_equal(b[k][m], centred[m])                      # none: just masked
        assert not np.allclose(a[k][m], b[k][m], atol=1e-3)            # crop: its own mean
        cells = raw[m] - raw[m].mean(axis=0)
        want = cells / np.linalg.norm(cells, axis=-1, keepdims=True)
        assert np.allclose(a[k][m], want, atol=1e-5)
        assert np.allclose(np.linalg.norm(a[k][m], axis=-1), 1.0, atol=1e-5)
    with pytest.raises(ValueError):
        C.crop_cells(raw, centred, masks, "bogus")


# ---- crops, signals -----------------------------------------------------------------------------

def test_crop_masks_layouts_skip_rule_and_in_place():
    valid = np.zeros((N, N), bool)
    valid[1:8, 2:9] = True                                              # 7 x 7 box, bbox rows 1-7, cols 2-8
    for layout, k in (("corners", 4), ("centre", 1), ("halves", 4)):
        masks, names, req = C.crop_masks(valid, {**CC, "layouts": [layout], "min_cells": 1})
        assert (len(names), req) == (k, k) and masks.shape == (k, N, N)
        assert not (masks & ~valid).any()                               # box intersect V, nothing outside
    masks, names, _ = C.crop_masks(valid, {**CC, "layouts": ["halves"], "min_cells": 1})
    left = masks[names.index("half_left")]
    assert left.sum() == 7 * 4 and left[:, 2:6][1:8].all()              # 50 % rounded up of 7 columns
    corners, _, _ = C.crop_masks(valid, {**CC, "keep_frac": 0.5, "min_cells": 1, "min_cells_frac": 0.0})
    assert corners.sum(axis=(1, 2)).tolist() == [16] * 4                # round(0.5 * 7) = 4 -> 4 x 4
    # the skip rule: fewer than min_cells_frac * |V| cells or fewer than min_cells cells
    # 7 x 7 box, keep_frac 0.75 -> 5 x 5 = 25 cells per corner crop; min_cells_frac 0.4 * 49 = 19.6
    assert len(C.crop_masks(valid, {**CC, "min_cells": 25})[1]) == 4
    masks, names, req = C.crop_masks(valid, {**CC, "min_cells": 26})
    assert (len(names), req) == (0, 4) and masks.shape == (0, N, N)     # asked for 4, all skipped
    assert len(C.crop_masks(valid, {**CC, "min_cells": 1, "min_cells_frac": 0.6})[1]) == 0   # 25 < 29.4
    assert C.crop_masks(np.zeros((N, N), bool), CC)[0].shape == (0, N, N)


def test_settings_validation():
    assert C.settings({})["layouts"] == ["corners"] and C.settings({})["recenter"] == "crop"
    for bad in ({"layouts": ["diagonal"]}, {"layouts": []}, {"recenter": "x"}, {"keep_frac": 0}):
        with pytest.raises(ValueError):
            C.settings({"cropTTA": bad})


def test_crop_signals_values_and_edge_cases():
    e, n = np.array([0.0, 8.0, 40.0]), np.array([0.0, 0.0, 0.0])
    sig = C.crop_signals(e, n, [0.5, 0.3, 0.4], [0.2, 0.25, np.nan], [1, 3, 2], (0.0, 0.0),
                         [(0.0, 0.0), (40.0, 0.0), (400.0, 0.0)], sigma_m=8.0)
    assert sig["crop_d_sigma"] == [0.0, 1.0, 5.0] and sig["crop_d_m"] == [0.0, 8.0, 40.0]
    assert sig["crop_dmax_sigma"] == 5.0 and sig["crop_agree_frac"] == pytest.approx(2 / 3)   # 1 sigma counts
    assert sig["crop_dstd_sigma"] == pytest.approx(np.std([0, 1, 5]))
    assert sig["crop_s1_min"] == 0.3 and sig["crop_margin_min"] == pytest.approx(0.3 - 0.25)  # weakest crop = the 2nd
    assert sig["crop_rank_of_P0"] == 3.0
    assert sig["crop_votes"] == [2, 1, 0] and sig["crop_votes_top1"] == 2
    assert C.most_voted([1, 3, 3]) == 1 and C.most_voted([0, 0]) == 0 and C.most_voted([]) == 0
    empty = C.crop_signals([], [], [], [], [], (0.0, 0.0), [(0.0, 0.0)], 8.0)
    assert np.isnan(empty["crop_dmax_sigma"]) and empty["n_crops_used"] == 0 and empty["crop_votes"] == []


def test_peak_rank_at():
    win, _ = make_window(seed=2)
    heat = np.full((H - N + 1, H - N + 1), -np.inf, np.float32)
    heat[5, 5], heat[20, 20], heat[10, 25] = 0.9, 0.5, 0.7              # P0 = (20, 20); two better peaks
    e, n = placement_centres(win, 20, 20, N)
    assert C.peak_rank_at(heat, win, N, (float(e), float(n)), 2.0, 50) == (3.0, False)
    assert np.isnan(C.peak_rank_at(heat, win, N, (float(e) + 10 * CELL, float(n)), 2.0, 50)[0])  # -inf there
    assert C.peak_rank_at(heat, win, N, (float(e), float(n)), 2.0, 1)[1] is True                  # capped
