"""Coarse polarity hedge (coarse.query.polarity, coarse.search.polarity_merge): canvas inversion, the polarity
tags, the three merge rules on a planted search, and the default staying unchanged (no encoder, no map files)."""

import dataclasses

import numpy as np
import pytest

from geoloc.coarse.query import apply_polarity, invert_canvases
from geoloc.coarse.search import _union_peaks, _zscored, coarse_search
from geoloc.coarse.window import read_window
from geoloc.confidence.features import GROUPS
from tests.test_coarse import CCFG, centre_of_grid_placement, make_grid, planted_query, unit


def test_invert_canvases_flips_photo_pixels_only():
    c = np.array([[[[10, 10, 10], [200, 200, 200]]]], np.uint8)
    v = np.array([[[True, False]]])
    out = invert_canvases(c, v)
    assert out[0, 0, 0].tolist() == [245, 245, 245] and out[0, 0, 1].tolist() == [0, 0, 0]


def test_apply_polarity_modes():
    c = np.zeros((3, 4, 4, 3), np.uint8)
    v = np.ones((3, 4, 4), bool)
    off = np.array([-2.0, 0.0, 2.0])
    cc, vv, oo, pp = apply_polarity(c, v, off, "normal")
    assert cc is c and pp.tolist() == [0, 0, 0]
    cc, vv, oo, pp = apply_polarity(c, v, off, "inverted")
    assert (cc == 255).all() and pp.tolist() == [1, 1, 1]
    cc, vv, oo, pp = apply_polarity(c, v, off, "both")
    assert len(cc) == 6 and oo.tolist() == [-2, 0, 2, -2, 0, 2] and pp.tolist() == [0, 0, 0, 1, 1, 1]
    with pytest.raises(ValueError, match="polarity"):
        apply_polarity(c, v, off, "sideways")


def _hedged(q, rng, inverted_true: bool):
    """Append R decoy canvases as the 'inverted' half; if inverted_true, swap so the truth is in that half."""
    decoy = unit(rng, *q.features.shape)
    decoy[~q.valid] = 0
    halves = [q.features, decoy] if not inverted_true else [decoy, q.features]
    return dataclasses.replace(q, features=np.concatenate(halves), valid=np.concatenate([q.valid, q.valid]),
                               offsets_deg=np.concatenate([q.offsets_deg, q.offsets_deg]),
                               polarity=np.repeat(np.int8([0, 1]), len(q.offsets_deg)))


def _setup(seed=2):
    rng = np.random.default_rng(seed)
    grid = make_grid(rng)
    n, R, true_r, y0, x0 = 21, 4, 2, 23, 31
    q = planted_query(grid, y0, x0, n, true_r, R, rng)
    e, nn = centre_of_grid_placement(y0, x0, n)
    win = read_window(grid, (e + 300.0, nn - 200.0), 5000.0, n, 0.0)
    return rng, q, win, (e, nn), q.offsets_deg[true_r]


@pytest.mark.parametrize("merge", ["max", "zmax", "union"])
@pytest.mark.parametrize("inverted_true", [False, True])
def test_every_merge_finds_the_planted_query_in_either_polarity(merge, inverted_true):
    rng, q, win, (e, nn), rot = _setup()
    qh = _hedged(q, rng, inverted_true)
    res = coarse_search(win, qh, {**CCFG, "search": {**CCFG["search"], "polarity_merge": merge}}, 5000.0, "cpu")
    top = res.peaks[0]
    assert np.isclose(top["e"], e) and np.isclose(top["n"], nn) and np.isclose(top["score"], 1.0, atol=1e-3)
    assert top["polarity"] == int(inverted_true) and top["rotation_deg"] == rot
    assert res.signals["best_polarity"] == int(inverted_true)
    assert np.isclose(res.signals["pol_gap"], res.signals["s1_inverted"] - res.signals["s1_normal"])
    assert len(res.curve) == len(q.offsets_deg)                       # the winning polarity's rotations


def test_default_search_is_unchanged_and_has_no_polarity_signals():
    _, q, win, _, _ = _setup()
    res = coarse_search(win, q, CCFG, 5000.0, "cpu")
    assert all(p["polarity"] == 0 for p in res.peaks) and "pol_gap" not in res.signals
    assert np.isclose(res.peaks[0]["score"], 1.0, atol=1e-3)


def test_unknown_merge_is_rejected():
    _, q, win, _, _ = _setup()
    with pytest.raises(ValueError, match="polarity_merge"):
        coarse_search(win, q, {**CCFG, "search": {**CCFG["search"], "polarity_merge": "vote"}}, 5000.0, "cpu")


def test_zscore_is_per_polarity_and_keeps_minus_inf():
    s = np.array([[[1.0, 2.0, -np.inf]], [[11.0, 12.0, 13.0]]], np.float32)
    z = _zscored(s, np.array([0, 1]))
    assert np.isneginf(z[0, 0, 2]) and np.isclose(z[0, 0, :2].mean(), 0) and np.isclose(z[1, 0].mean(), 0)


def test_union_interleaves_and_respects_the_radius():
    s = np.full((2, 1, 20), -np.inf, np.float32)
    s[0, 0, [2, 10]] = [0.9, 0.8]                      # normal: two peaks
    s[1, 0, [3, 16]] = [0.5, 0.4]                      # inverted: one next to the normal top, one apart
    out = _union_peaks(s, np.array([0, 1]), radius_cells=2.0, k=3)
    assert [x for _, x, _ in out] == [2, 10, 16]       # x=3 is within 2 cells of x=2: skipped
    assert [c for *_, c in out] == [0, 0, 1]


def test_gate_group_lists_the_polarity_signals():
    assert GROUPS["coarse_polarity"] == ["best_polarity", "pol_gap"]
