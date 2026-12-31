"""The upsampling guard and the adaptive level rule on the ideaforge camera (320 x 256, f = 200.24 px).

No code was changed for these tests: `coarse.min_input_gsd_ratio` already is the guard's setting (max upsample =
1 / ratio) and `coarse.level_mode: fixed` + `coarse.cell_m` already forces one level. The tests pin the CURRENT
behaviour (the default config), then the arithmetic of the other settings, including the finding the canvas-size
experiment is built on: relaxing the guard alone does not change the chosen level on this camera, because the
`target_cells` rule, not the guard, picks 16 m at 130-260 m.
"""

import math

import pytest

from geoloc.coarse.levels import choose_cell, level_table, nadir_footprint

CAM = {"width_px": 320, "height_px": 256, "model": "pinhole", "hfov_deg": 77.2527}
F = 160 / math.tan(math.radians(77.2527 / 2))      # f in px from the HFOV above (200.24)
DEFAULT = {"level_mode": "adaptive", "levels_m": [4, 8, 16], "target_cells": 24, "min_input_gsd_ratio": 0.7, "cell_m": 16}


def cfg(**kw):
    return {**DEFAULT, **kw}


def allowed(agl, **kw):
    return {r["cell_m"]: r["allowed"] for r in level_table(agl, CAM, cfg(**kw))}


@pytest.mark.parametrize("agl, cell", [(100, 8), (120, 8), (130, 16), (150, 16), (200, 16), (300, 16), (350, 16)])
def test_default_behaviour_is_unchanged(agl, cell):
    """The levels the EXP-060 runs used: 8 m up to about 125 m, 16 m above, never 4 m."""
    assert choose_cell(agl, CAM, cfg()) == cell


def test_guard_boundaries_are_native_gsd_over_ratio():
    """A level is allowed while cell / 14 >= ratio x native GSD, i.e. while the photo is enlarged by at most 1 / ratio."""
    for level, top in ((4, 81.7), (8, 163.5), (16, 326.9)):
        assert allowed(top - 1.0)[level] and not allowed(top + 1.0)[level]
    assert nadir_footprint(100.0, CAM).native_gsd_m == pytest.approx(100.0 / F, rel=1e-3)


@pytest.mark.parametrize("ratio, max_upsample", [(0.7, 1 / 0.7), (0.5, 2.0), (0.4, 2.5)])
def test_max_upsample_is_one_over_ratio(ratio, max_upsample):
    agl = 200.0
    up = (nadir_footprint(agl, CAM).native_gsd_m) / (8 / 14)            # how much an 8 m canvas enlarges the photo
    assert allowed(agl, min_input_gsd_ratio=ratio)[8] == (up <= max_upsample + 1e-9)


@pytest.mark.parametrize("ratio", [0.7, 0.5, 0.4])
@pytest.mark.parametrize("agl", [100, 120, 150, 200, 250, 300, 350])
def test_relaxing_the_guard_alone_changes_nothing_here(ratio, agl):
    """V1 / V2 of the experiment: with target_cells 24 the larger canvas of the finer level is farther from the target
    than the coarser level's, wherever the finer level is allowed, so the guard is not what decides."""
    assert choose_cell(agl, CAM, cfg(min_input_gsd_ratio=ratio)) == choose_cell(agl, CAM, cfg())


def test_target_cells_flips_130_to_150_m_without_touching_the_guard():
    """target 32: 8 m (n about 39-47) beats 16 m (n about 21-25) at 150 m, where the default guard already allows 8 m."""
    assert allowed(150)[8]
    assert choose_cell(150, CAM, cfg()) == 16
    assert choose_cell(150, CAM, cfg(target_cells=32)) == 8


def test_above_the_guard_a_larger_target_needs_a_relaxed_guard():
    """At 200 m the default guard rejects 8 m; ratio 0.5 allows it and a larger target then takes it."""
    assert not allowed(200)[8] and allowed(200, min_input_gsd_ratio=0.5)[8]
    assert choose_cell(200, CAM, cfg(target_cells=40)) == 16
    assert choose_cell(200, CAM, cfg(target_cells=40, min_input_gsd_ratio=0.5)) == 8


@pytest.mark.parametrize("agl", [100, 200, 350])
def test_fixed_mode_forces_one_level(agl):
    assert choose_cell(agl, CAM, cfg(level_mode="fixed", cell_m=8.0)) == 8.0


def test_nothing_allowed_falls_back_to_the_coarsest_level():
    assert choose_cell(500, CAM, cfg()) == 16
