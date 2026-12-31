"""Unit tests for scripts/map_bias.py (pure functions, synthetic data)."""

import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "scripts")
import map_bias as mb  # noqa: E402


def test_to_camera_heading_conventions():
    # image top towards north (phi1 = 0): right = east, up = north
    r, u = mb.to_camera(3.0, 1.0, 0.0)
    assert (r, u) == pytest.approx((3.0, 1.0))
    # image top towards east (phi1 = 90): up = east, right = south
    r, u = mb.to_camera(3.0, 1.0, 90.0)
    assert (r, u) == pytest.approx((-1.0, 3.0))


def test_heading_quadrant():
    q = mb.heading_quadrant([0, 89.9, 90, -10, -100, 359, 180]).tolist()
    assert q == ["0-90", "0-90", "90-180", "270-360", "180-270", "270-360", "180-270"]


def test_selected_uses_the_sigma_column():
    df = pd.DataFrame({"name": list("abc"), "sigma_m": 8.0, "alt_band": "<=125", "sub_flight": [1, 1, 2], "phi1": 0.0,
                       "answer|dE": [1.0, 20.0, -2.0], "answer|dN": [0.0, 0.0, 1.0], "answer|sig": [0.1, 2.5, 2.0]})
    s = mb.selected(df, "answer")
    assert s.dE.tolist() == [1.0, -2.0]


def test_boot_ci_covers_a_constant_offset_and_widens_with_group_noise():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(20), 10)
    const = np.full(200, 3.0) + rng.normal(0, 0.01, 200)
    lo, hi = mb.boot_ci(const, g, np.mean, 500)
    assert lo == pytest.approx(3.0, abs=0.05) and hi == pytest.approx(3.0, abs=0.05)
    noisy = np.repeat(rng.normal(3.0, 2.0, 20), 10)                  # a whole block shares its offset: the CI must be wide
    lo2, hi2 = mb.boot_ci(noisy, g, np.mean, 500)
    assert hi2 - lo2 > 1.0 and lo2 < noisy.mean() < hi2


def test_split_table_camera_frame_is_constant_for_a_boresight_bias():
    # a bias fixed in the camera frame (right +2, up 0) shows on the ground as a vector that rotates with the heading
    phi = np.repeat([0.0, 90.0, 180.0, 270.0], 20) + 10
    a = np.radians(phi)
    dE, dN = 2.0 * np.cos(a), -2.0 * np.sin(a)                       # right = (cos a, -sin a)
    s = pd.DataFrame({"dE": dE, "dN": dN, "phi1": phi, "sigma_m": 8.0, "alt_band": "x", "sub_flight": 0})
    t = mb.split_table(s, mb.heading_quadrant(s.phi1), ["0-90", "90-180", "180-270", "270-360"])
    assert t["mean right"].tolist() == pytest.approx([2.0] * 4) and t["mean up"].tolist() == pytest.approx([0.0] * 4, abs=1e-9)
    assert t["mean dE"].std() > 1.0                                  # while the ground-frame mean changes with the heading
