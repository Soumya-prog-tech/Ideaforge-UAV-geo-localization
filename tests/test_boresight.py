"""Boresight fit (geoloc/geometry/boresight.py): recovers a known mount offset from synthetic correspondences."""

import numpy as np

from geoloc.geometry.attitude import rotation_world_to_camera_official
from geoloc.geometry.boresight import FitFrame, fit_boresight
from geoloc.geometry.camera import intrinsics_from_focal

K = intrinsics_from_focal(200.0, 320, 256)


def _frames(bs, n_frames=12, scale_err=0.0, noise=0.3, seed=0, outliers=0.0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_frames):
        yaw, pitch, roll, h = rng.uniform(-180, 180), rng.uniform(-14, 14), rng.uniform(-8, 8), rng.uniform(110, 340)
        R = rotation_world_to_camera_official(yaw, pitch, roll, bs, 0.0)
        uv = np.c_[rng.uniform(5, 315, 80), rng.uniform(5, 251, 80)]
        d = (np.c_[uv, np.ones(80)] - [K[0, 2], K[1, 2], 0]) / [K[0, 0], K[1, 1], 1.0] @ R
        h_true = h * (1 + scale_err)
        X = np.array([0.0, 0.0, h_true]) + d * (h_true / -d[:, 2:3])
        X[:, 2] = 0.0
        uvn = uv + rng.normal(0, noise, uv.shape)
        bad = rng.random(80) < outliers
        uvn[bad] += rng.uniform(-40, 40, (bad.sum(), 2))
        out.append(FitFrame(uvn, X, h, yaw, pitch, roll, block=f"b{i % 3}"))
    return out


def test_recovers_a_known_boresight():
    r = fit_boresight(_frames((0.4, 1.3, -0.8)), K)
    np.testing.assert_allclose(r["boresight"], (0.4, 1.3, -0.8), atol=0.08)
    assert r["rmse_px"] < 0.6


def test_zero_boresight_stays_zero_and_huber_resists_outliers():
    r = fit_boresight(_frames((0.0, 0.0, 0.0), outliers=0.15, seed=3), K)
    np.testing.assert_allclose(r["boresight"], (0, 0, 0), atol=0.15)


def test_free_scale_separates_a_height_error_from_tilt():
    frames = _frames((0.0, 1.0, 0.0), scale_err=0.06, seed=5)
    plain = fit_boresight(frames, K)
    free = fit_boresight(frames, K, free_scale=True)
    assert free["rmse_px"] <= plain["rmse_px"] + 1e-9
    np.testing.assert_allclose(free["boresight"], (0.0, 1.0, 0.0), atol=0.15)
    assert abs(np.mean(free["scale"]) - np.log(1.06)) < 0.02        # the fitted per-frame log-scale is the injected 6 % (h_i = h exp(s_i))
