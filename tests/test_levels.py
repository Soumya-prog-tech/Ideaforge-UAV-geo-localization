"""Coarse feature level per image (geoloc/coarse/levels.py) and its use by the Pipeline."""

import math

import numpy as np
import pandas as pd
import pytest

from geoloc.coarse import levels
from geoloc.coarse.levels import encoding_levels
from geoloc.coarse.query import canvas_cells

CAM = {"width_px": 3976, "height_px": 2652, "hfov_deg": 52.5}      # UAV-VisLoc camera A
ADAPT = {"cell_m": 16, "level_mode": "adaptive", "levels_m": [8, 16, 32], "target_cells": 24,
         "min_input_gsd_ratio": 0.7}


def test_nadir_footprint():
    fp = levels.nadir_footprint(400.0, CAM)
    f = 3976 / 2 / math.tan(math.radians(52.5 / 2))
    assert fp.native_gsd_m == pytest.approx(400 / f)
    assert fp.width_m == pytest.approx(3976 * 400 / f) and fp.height_m == pytest.approx(2652 * 400 / f)
    assert fp.diag_m == pytest.approx(math.hypot(fp.width_m, fp.height_m))
    assert fp.area_km2 == pytest.approx(fp.width_m * fp.height_m / 1e6)


def test_fixed_mode_returns_cell_m():
    for agl in (150, 400, 900):
        assert levels.choose_cell(agl, CAM, {"cell_m": 16}) == 16.0
        assert levels.choose_cell(agl, CAM, {**ADAPT, "level_mode": "fixed", "cell_m": 32}) == 32.0
    assert levels.levels_needed({"cell_m": 16}) == [16.0]
    assert levels.levels_needed(ADAPT) == [8.0, 16.0, 32.0]


@pytest.mark.parametrize("agl,cell", [(190, 8.0), (400, 16.0), (552, 32.0), (840, 32.0)])
def test_adaptive_picks_n_closest_to_target(agl, cell):
    assert levels.choose_cell(agl, CAM, ADAPT) == cell
    rows = levels.level_table(agl, CAM, ADAPT)
    best = min(rows, key=lambda r: r["log_dist"])
    assert best["cell_m"] == cell
    assert best["n"] == canvas_cells(levels.nadir_footprint(agl, CAM).diag_m, cell)


def test_upsampling_guard():
    # a small (thermal-like) sensor: 160 px wide -> native GSD 1.23 m at 200 m AGL;
    # 0.7 x 1.23 = 0.86 m > 8 / 14 = 0.57 m, so 8 m (best for n) is excluded -> 16 m
    small = {"width_px": 160, "height_px": 120, "hfov_deg": 52.5}
    rows = {r["cell_m"]: r for r in levels.level_table(200, small, ADAPT)}
    assert not rows[8.0]["allowed"] and rows[16.0]["allowed"]
    assert rows[8.0]["log_dist"] < rows[16.0]["log_dist"]     # 8 m would have been closer to 24
    assert levels.choose_cell(200, small, ADAPT) == 16.0
    # no level is coarse enough -> the coarsest
    tiny = {"width_px": 40, "height_px": 30, "hfov_deg": 52.5}
    assert not any(r["allowed"] for r in levels.level_table(200, tiny, ADAPT))
    assert levels.choose_cell(200, tiny, ADAPT) == 32.0


def test_bad_mode():
    with pytest.raises(ValueError):
        levels.choose_cell(400, CAM, {**ADAPT, "level_mode": "auto"})


class FakeGrid:
    def __init__(self, cell):
        self.cell_m, self.epsg = cell, 32650


def _pipe(ccfg, grids, monkeypatch, seen):
    from geoloc import pipeline
    from geoloc.eval.benchmark import load_config
    cfg = load_config("configs/default.yaml")
    cfg["coarse"] = {**cfg["coarse"], **ccfg}

    def fake_locate(img, row, cam, grid, prior_en, ccfg_, enc, radius):
        seen.append((grid, ccfg_))
        return "q", None
    monkeypatch.setattr(pipeline, "coarse_locate", fake_locate)
    return pipeline.Pipeline(cfg, grids, None, None, None), cfg


def test_pipeline_fixed_mode_passes_the_config_unchanged(monkeypatch):
    seen = []
    g = FakeGrid(16)
    p, cfg = _pipe({"level_mode": "fixed"}, g, monkeypatch, seen)
    row = pd.Series({"agl": 552.0})
    assert p.cell_for(row, CAM) == 16.0 and p.grid is g
    p.coarse(np.zeros((4, 4, 3), np.uint8), row, CAM, 30.0, 120.0)
    assert seen[0][0] is g and seen[0][1] is cfg["coarse"]          # same object: today's path
    assert p.out_gsd(16.0, row, CAM) == min(cfg["verify"]["gsd_m"], 16 / 14)


def test_pipeline_adaptive_mode_uses_the_chosen_grid(monkeypatch):
    seen = []
    grids = {8: FakeGrid(8), 16: FakeGrid(16), 32: FakeGrid(32)}
    p, cfg = _pipe(ADAPT, grids, monkeypatch, seen)
    for agl, cell in ((190.0, 8.0), (552.0, 32.0)):
        row = pd.Series({"agl": agl})
        assert p.cell_for(row, CAM) == cell
        p.coarse(np.zeros((4, 4, 3), np.uint8), row, CAM, 30.0, 120.0)
        grid, ccfg = seen[-1]
        assert grid is grids[int(cell)] and ccfg["cell_m"] == cell
    assert p.out_gsd(8.0, row, CAM) == pytest.approx(8 / 14)         # finer than verify's 0.6
    with pytest.raises(KeyError):
        p2, _ = _pipe(ADAPT, {16: FakeGrid(16)}, monkeypatch, seen)
        p2.coarse(np.zeros((4, 4, 3), np.uint8), pd.Series({"agl": 552.0}), CAM, 30.0, 120.0)


def test_pipeline_decode_gsd_follows_adaptive_verify_gsd(monkeypatch):
    """Decode GSD = min(per-image verify GSD, cell / 14): coarser at high AGL, the map floor
    (0.3 m) at low AGL."""
    from geoloc.verify.verify import verify_gsd
    p, cfg = _pipe({"level_mode": "fixed"}, FakeGrid(16), monkeypatch, [])
    p.vcfg = {**cfg["verify"], "gsd_mode": "adaptive"}
    for agl in (190.0, 552.0, 840.0):
        row = pd.Series({"agl": agl})
        assert p.out_gsd(16.0, row, CAM) == pytest.approx(
            min(verify_gsd(agl, CAM, p.vcfg), 16 / 14))
    assert p.out_gsd(16.0, pd.Series({"agl": 190.0}), CAM) == pytest.approx(0.3)


def test_encoding_levels_one_list_and_override_warning():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # no warning in these cases
        assert encoding_levels({"features": {"cell_sizes_m": None},
                                "coarse": {"levels_m": [16, 8]}}) == [8.0, 16.0]
        assert encoding_levels({"features": {"cell_sizes_m": [8, 16]},
                                "coarse": {"levels_m": [16, 8]}}) == [8.0, 16.0]
    with pytest.warns(UserWarning, match="explicit override"):
        assert encoding_levels({"features": {"cell_sizes_m": [4]},
                                "coarse": {"levels_m": [8, 16]}}) == [4.0]
    msgs = []
    encoding_levels({"features": {"cell_sizes_m": [4]}, "coarse": {"levels_m": [8]}}, warn=msgs.append)
    assert "features.cell_sizes_m [4]" in msgs[0] and "coarse.levels_m [8]" in msgs[0]


def test_pipeline_missing_level_error_lists_loaded_levels(monkeypatch):
    p, _ = _pipe(ADAPT, {16: FakeGrid(16)}, monkeypatch, [])
    with pytest.raises(KeyError, match=r"loaded levels \[16.0\]"):
        p.coarse(np.zeros((4, 4, 3), np.uint8), pd.Series({"agl": 552.0}), CAM, 30.0, 120.0)
