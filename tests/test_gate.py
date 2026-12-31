"""Gate v0: coarse-only confidence + decide, image features, feature groups, cache keys, helpers,
modules and the paired comparison (synthetic, no GPU). CropTTA itself: tests/test_croptta.py."""

import numpy as np
import pandas as pd
import pytest
import yaml

from geoloc.confidence.features import GROUPS, band_points, error_bands, feature_columns, feature_frame
from geoloc.decide.decide import decide, expected_score
from geoloc.eval import score as S


@pytest.fixture
def scoring():
    """The sigma scoring block of the shipped serve config (configs/serve/r3.yaml)."""
    return yaml.safe_load(open("configs/serve/r3.yaml"))["scoring"]


# ---- stages -------------------------------------------------------------------------------------


# ---- (f) coarse-only decide: labels, E, the answer rule with the sigma points ---------------------

def test_labels_expected_score_and_answer_rule_in_sigma(scoring):
    pts = band_points(scoring)
    assert pts.tolist() == [10, 6, 3, 0, -20]
    err = np.array([0.5, 1.0, 1.5, 3.0, 6.0, 8.0, 8.5, np.nan])       # sigma; the upper edge is closed
    assert error_bands(err, scoring).tolist() == [0, 0, 1, 2, 3, 3, 4, 4]
    P = np.array([[.7, 0, 0, 0, .3],            # E = 7 - 6 = +1 -> answer
                  [2 / 3, 0, 0, 0, 1 / 3],      # E = 0 exactly (p = 2/3) -> no match (E > 0 is strict)
                  [.5, .2, .1, .2, 0],          # E = 5 + 1.2 + .3 = 6.5 -> answer
                  [0, 0, 0, .4, .6],            # E = -12 -> no match
                  [np.nan] * 5])                # no confidence -> no match
    E = expected_score(P, scoring)
    assert E[:4] == pytest.approx([1.0, 0.0, 6.5, -12.0], abs=1e-9) and np.isnan(E[4])
    d = decide(P, None, {"min_expected_score": 0.0}, scoring)
    assert d.answer.tolist() == [True, False, True, False, False]
    assert "no confidence" in d.reason.iloc[4]
    # the answer is the coarse top-1, so its points are the band points of its own error
    ans = d.answer.to_numpy()
    assert S.policy_points(ans, np.array([0.5, 1.0, 1.5, 9.0, 0.5]), scoring).tolist() == [10, 0, 6, 0, 0]


# ---- features: groups, sigma-normalised spread, image features ------------------------------------

def test_new_groups_keep_the_default_groups_untouched():
    assert {"coarse_v0", "image", "croptta"} <= set(GROUPS)
    assert feature_columns(["coarse", "verify", "context"]) == feature_columns(["coarse", "verify", "context"])
    cols = feature_columns(["coarse_v0", "image", "croptta"])
    assert len(cols) == len(set(cols)) and "crop_dmax_sigma" in cols and "img_entropy" in cols
    assert not any("agl" in c or "alt" in c for c in cols)           # no raw altitude


def test_feature_frame_normalises_the_spread_by_sigma():
    df = pd.DataFrame({"spread_top_m": [10.0, 20.0], "sigma_m": [5.0, 10.0]})
    X = feature_frame(df, ["coarse_v0"])
    assert X.spread_top_sigma.tolist() == [2.0, 2.0]
    assert X.s1.isna().all()                                         # absent signal -> NaN column
    with pytest.raises(ValueError, match="sigma_m"):
        feature_frame(df[["spread_top_m"]], ["coarse_v0"])


# ---- cache: the coarse key and code version ignore the gate code and CropTTA settings --------------


# ---- gate helpers --------------------------------------------------------------------------------


def _gate_frame(n=240, seed=0):
    """Synthetic coarse-only run: s1 and the crop disagreement carry the label."""
    rng = np.random.default_rng(seed)
    sub = np.repeat(np.arange(n // 8), 8)
    area = (np.arange(n) // (n // 4)).astype(str)
    right = rng.random(n) < 0.5
    err = np.where(right, rng.uniform(0.1, 0.9, n), rng.uniform(9, 30, n))
    df = pd.DataFrame({"name": [f"f{i}" for i in range(n)], "region_group": area,
                       "sub_flight": sub.astype(str), "err_score": err, "has_pos": True,
                       "s1": np.where(right, 0.7, 0.5) + rng.normal(0, 0.05, n),
                       "crop_dmax_sigma": np.where(right, 0.2, 6.0) * rng.uniform(0.5, 1.5, n),
                       "sigma_m": 8.0, "spread_top_m": rng.uniform(10, 200, n)})
    return df


# ---- modules on a synthetic coarse-only run --------------------------------------------------------


# ---- the paired comparison -----------------------------------------------------------------------


# ---- the stage tables survive the cache (parquet list columns, empty lists) -------------------------


# ---- viz helpers ---------------------------------------------------------------------------------

def test_pick_frames_is_fixed_and_respects_the_labels():
    from geoloc.viz.croptta import pick_frames
    err = np.r_[np.full(10, 0.5), np.full(10, 12.0), np.full(10, 3.0)]
    df = pd.DataFrame({"name": [f"n{i:02d}" for i in range(30)], "err_score": err})
    a = pick_frames(df)
    assert a == pick_frames(df.sample(frac=1, random_state=3))           # row order does not matter
    assert len(a["right"]) == 2 and len(a["wrong"]) == 2
    assert all(int(n[1:]) < 10 for n in a["right"]) and all(10 <= int(n[1:]) < 20 for n in a["wrong"])
    assert pick_frames(df.iloc[10:20])["right"] == []


def test_crop_heatmaps_and_figure_on_a_synthetic_window():
    import matplotlib
    matplotlib.use("Agg")
    from test_croptta import CCFG, N, make_window, p0_en, query_from_window
    from geoloc.coarse.query import center_cells
    from geoloc.viz.croptta import crop_heatmaps, plot_crop_heats
    win, _ = make_window()
    q = query_from_window(win)
    valid = np.ones((N, N), bool)
    centred = center_cells(q[None], valid[None])[0]
    ccfg = {**CCFG, "cropTTA": {"layouts": ["corners"], "keep_frac": 0.75, "min_cells_frac": 0.0,
                                "min_cells": 10, "recenter": "none"}}
    res = crop_heatmaps(win, q, centred, valid, N, ccfg, 5000.0, p0_en(win), "cpu")
    assert res.names == ["full", "corner_tl", "corner_tr", "corner_bl", "corner_br"]
    assert res.heats.shape[0] == 5
    e0, n0 = p0_en(win)
    for peaks in res.peaks:                                            # a perfect match: every panel peaks at P0
        assert peaks[0][0] == pytest.approx(e0) and peaks[0][1] == pytest.approx(n0)
    fig = plot_crop_heats(res, truth_en=(e0, n0), title="synthetic")
    assert len(fig.axes) >= 5
