"""scripts/analysis/refiner_landscape.py: grid poses, the true / start poses and the landscape metrics. CPU, no data."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import refiner_landscape as RL  # noqa: E402


def bowl(cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    """(yaw, dh, y, x) landscape with its minimum at (cx, cy) sigma, yaw 0, dh 0."""
    X, Y = np.meshgrid(RL.XY, RL.XY)
    L = (X - cx) ** 2 + (Y - cy) ** 2 + 1.0
    yaw = (RL.YAW[:, None, None, None] / 4.0) ** 2
    dh = (RL.DH[None, :, None, None] / 0.03) ** 2
    return L[None, None] + yaw + dh


def test_truth_pose_is_above_the_label():
    assert np.allclose(RL.truth_pose(100.0, 200.0, 350.0), [100.0, 200.0, 350.0])


def test_grid_contains_the_centre_pose_at_the_truth_index():
    R_cw = RL.rot_z_deg(30.0) @ np.diag([1.0, -1.0, -1.0])            # nadir camera, heading 30 deg
    C = np.array([10.0, -5.0, 400.0])
    R, t = RL.grid_poses(R_cw, C, 8.0)
    assert len(R) == len(RL.YAW) * len(RL.DH) * len(RL.XY) ** 2
    i = np.ravel_multi_index((list(RL.YAW).index(0.0), list(RL.DH).index(0.0), len(RL.XY) // 2, len(RL.XY) // 2),
                             (len(RL.YAW), len(RL.DH), len(RL.XY), len(RL.XY)))
    assert np.allclose(R[i], R_cw.T) and np.allclose(-R[i].T @ t[i], C)
    j = np.ravel_multi_index((list(RL.YAW).index(0.0), list(RL.DH).index(0.0), len(RL.XY) // 2, len(RL.XY) // 2 + 4),
                             (len(RL.YAW), len(RL.DH), len(RL.XY), len(RL.XY)))
    assert np.allclose(-R[j].T @ t[j], C + [8.0, 0.0, 0.0])           # x index = east, 4 steps of 0.25 sigma = 1 sigma


def test_start_offset_is_seeded_and_2_sigma():
    a, b = RL.start_offset("f.png"), RL.start_offset("f.png")
    assert a == b and math.isclose(math.hypot(a[0], a[1]), 2.0) and abs(a[2]) <= 2 and abs(a[3]) <= 0.015


def test_metrics_on_a_bowl():
    m = RL.metrics(bowl(1.0, -0.5), c_start=9.0, start_xy=(-2.0, 0.0))
    assert m["ok"] and (m["min_dx_sigma"], m["min_dy_sigma"]) == (1.0, -0.5)
    assert math.isclose(m["d_min_sigma"], math.hypot(1.0, 0.5))
    assert m["descent_ok"] is False and math.isclose(m["descent_end_sigma"], math.hypot(1.0, 0.5))
    assert m["basin_sigma"] >= 1.5 and m["contrast_rel"] > 0


def test_descent_stops_in_a_local_minimum():
    L = np.zeros((5, 5)) + 5.0
    L[0, 0], L[4, 4], L[2, 2] = 1.0, 0.0, 4.0
    assert RL.descend(L, 1, 1) == (0, 0)


def test_plot_frames_by_agl_not_name():
    import pandas as pd
    lo = pd.DataFrame({"filename": [f"f{i}" for i in range(20)], "alt": np.linspace(100, 350, 20)})
    assert len(RL.plot_frames(lo, "d1_e92ce3")) == 6                      # no 600-2000 m frames: 6 spread over all
    hi = pd.DataFrame({"filename": [f"f{i}" for i in range(20)], "alt": np.r_[np.full(10, 800.0), np.full(10, 1500.0)]})
    got = RL.plot_frames(hi, "anything")
    assert len(got) == 6 and sum(f in set(hi.filename[:10]) for f in got) == 3
