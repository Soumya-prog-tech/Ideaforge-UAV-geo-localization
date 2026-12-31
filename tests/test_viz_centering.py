"""geoloc.viz.centering and coarse_replay.pick_centering_frames on synthetic data."""

import matplotlib

matplotlib.use("Agg")

import dataclasses

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from geoloc.coarse.query import center_cells
from geoloc.eval.coarse_replay import CITY2_NIGHT, pick_centering_frames
from geoloc.viz import centering as vcen
from test_viz_coarse import frame  # noqa: F401  (pytest fixture)


def test_toy_example_numbers():
    t = vcen.toy_centering()
    assert t["scores"]["before"]["lake"] == pytest.approx(0.958, abs=1e-3)
    assert t["scores"]["before"]["truth"] == pytest.approx(0.470, abs=1e-3)
    assert t["scores"]["after"]["lake"] == pytest.approx(0.0, abs=1e-9)
    assert t["scores"]["after"]["truth"] == pytest.approx(0.981, abs=1e-3)
    np.testing.assert_allclose(t["query_centred"], [[0, 1], [0, -1]], atol=1e-6)
    fig, axes = plt.subplots(1, 2)
    vcen.plot_toy(*axes, t)
    assert "0.958" in axes[0].get_title() and "0.981" in axes[1].get_title()
    plt.close(fig)


def test_centred_cells_before_after(frame):  # noqa: F811
    q = frame.q
    fr_self = dataclasses.replace(
        frame, q=dataclasses.replace(q, features=center_cells(q.features, q.valid)))
    cells = vcen.centred_cells(frame, fr_self)
    assert cells["rgb_before"].shape == cells["rgb_after"].shape == cells["rgb_map"].shape
    assert np.nanmin(cells["cos_before"]) > 0.999          # planted: query = map under the truth
    assert np.nanmean(cells["cos_after"]) < np.nanmean(cells["cos_before"])
    fig, axes = plt.subplots(1, 5)
    vcen.plot_centred_cells(axes, cells)
    assert "centred" in axes[1].get_title() and "after" in axes[4].get_title()
    plt.close(fig)


def test_pick_centering_frames():
    names = [f"f{i:02d}" for i in range(12)] + [CITY2_NIGHT]
    df = pd.DataFrame({"name": names,
                       "gt_peak_rank": [1, 1, 1, 1, 200, 300, 400, 500, 5, 6, 7, 900, 392],
                       "coarse_err_m": [10, 20, 30, 40, 3000, 4000, 5000, 6000, 300, 400, 500,
                                        7000, 3483]})
    p = pick_centering_frames(df, water_top1={"f05", "f11", "f00"})
    assert p.case.tolist() == ["city2 night", "success", "success", "deep miss", "deep miss",
                               "lake decoy"]
    assert p.name.iloc[0] == CITY2_NIGHT
    assert set(p[p.case == "success"].name) <= {"f00", "f01", "f02", "f03"}
    assert p[p.case == "lake decoy"].name.iloc[0] in {"f05", "f11"}   # f00 is a success
    assert p.name.is_unique
    assert pick_centering_frames(df.iloc[:12]).case.iloc[0] == "success"   # named frame absent
