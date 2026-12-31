"""scripts/gate2_from_map.py: the fit stage (the t8k hgb/bands recipe) on a toy table. CPU."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gate2_from_map as M  # noqa: E402


def toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    good = x + rng.normal(0, 0.5, n) > 0
    return pd.DataFrame({"x": x, "E": x * 3, "v_n_checked": 1.0, "p_pos": 0.5, "_alt": rng.uniform(100, 2500, n),
                         "_pts": np.where(good, 10.0, -20.0), "_blk": [f"b{i % 40}" for i in range(n)]})


def test_overrides_in_the_rule():
    df = pd.DataFrame({"_alt": [100, 2100, 2100, 300], "p_pos": [0.5, 0.1, 0.5, 0.5], "v_n_checked": [1, 1, 1, 0], "_pts": [10, 10, 10, 10]})
    assert M.answers(df, np.ones(4), lambda a: 0.5).tolist() == [True, False, True, False]
    assert M.points(df, np.ones(4), lambda a: 0.5) == (20.0, 2, 0)


def test_fit_learns_and_picks_thresholds_in_range():
    g = M.fit(toy(), ["E", "x"])
    assert g["t"] in M.THS and [lo for lo, _ in g["t_bands"]] == [0.0, 600.0, 1000.0, 2000.0]
    assert all(t in M.THS for _, t in g["t_bands"])
    allrow = g["table"][-1]
    assert allrow["oof_bands"][0] > 0 and allrow["oof_bands"][2] < 0.2 * allrow["oof_bands"][1]     # few wrong among answered
    assert M.band_t(g["t_bands"])(650) == g["t_bands"][1][1]


def test_rows_of_blocks_and_columns():
    pi = pd.DataFrame({"filename": ["a", "b", "c"], "E": [1.0, np.nan, -2.0], "has_position": [True, True, True], "confidence": [0.6, 0.1, 0.3],
                       "sigma_m": 8.0, "alt": [120.0, 130.0, 140.0], "points_if_answered": [10.0, 0.0, -20.0],
                       "lat_true": [19.10, 19.10, 19.12], "lon_true": [73.0, 73.0, 73.0], "sig_v_n_checked": [1.0, 1.0, 1.0]})
    r = M.rows_of(pi, 32643)
    assert list(r._f) == ["a", "c"] and r.v_n_checked.tolist() == [1.0, 1.0] and r._blk.nunique() == 2 and r.p_pos.tolist() == [0.6, 0.3]
