"""fine.position pnp (geoloc/verify/pnp.py): the camera centre from inlier correspondences, with weak priors and fixed rejection rules."""

from types import SimpleNamespace

import numpy as np
import pytest
from rasterio import Affine

from geoloc.geometry.attitude import rotation_world_to_camera_official
from geoloc.geometry.camera import intrinsics_from_focal
from geoloc.geometry.homography import apply_homography, normalisation_homography
from geoloc.verify.pnp import correspondences, solve_pnp

K = intrinsics_from_focal(200.0, 320, 256)


def _scene(h=250.0, att=(20.0, 8.0, -5.0), bs=(0.0, 1.5, 0.0), n=120, noise=0.3, z_amp=0.0, seed=0):
    """True pose = attitude + boresight; points on the ground (optionally rough); returns what the solver gets."""
    rng = np.random.default_rng(seed)
    R_true = rotation_world_to_camera_official(att[0], att[1], att[2], bs)
    R_prior = rotation_world_to_camera_official(att[0], att[1], att[2], None)
    C = np.array([30.0, -20.0, h])
    # ground points that the true camera sees: pick pixels, intersect with the plane z = z_ground(x, y) ~ planar or rough
    uv = np.c_[rng.uniform(5, 315, n), rng.uniform(5, 251, n)]
    d = (np.c_[uv, np.ones(n)] - [K[0, 2], K[1, 2], 0]) / [K[0, 0], K[1, 1], 1.0] @ R_true          # rays in the world
    X = C + d * (-C[2] / d[:, 2:3])
    if z_amp:
        X[:, 2] = z_amp * np.sin(X[:, 0] / 40.0) * np.cos(X[:, 1] / 55.0)
    uv_exact = ((X - C) @ R_true.T)[:, :2] / ((X - C) @ R_true.T)[:, 2:3] * K[0, 0] + K[:2, 2]
    return uv_exact + rng.normal(0, noise, uv.shape), X, R_prior, C


def test_recovers_the_camera_centre_where_the_prior_attitude_is_wrong():
    uv, X, R_prior, C = _scene()
    r = solve_pnp(uv, X, K, R_prior, (C[0] + 12.0, C[1] - 9.0), 250.0, (0.0, 0.0))     # start 15 m off, attitude prior 1.5 deg off
    assert r.status == "ok"
    assert np.hypot(r.e - C[0], r.n - C[1]) < 3.0                                       # anchor-style error here: 250 tan(1.5 deg) = 6.5 m
    assert r.rmse_px < 1.0
    assert r.d_body[1] == pytest.approx(1.5, abs=0.7)                                   # finds the boresight pitch (body frame)


def test_rough_ground_with_known_heights():
    uv, X, R_prior, C = _scene(z_amp=15.0, noise=0.2)
    r = solve_pnp(uv, X, K, R_prior, (C[0], C[1]), 250.0, (0.0, 0.0))
    assert r.status == "ok" and np.hypot(r.e - C[0], r.n - C[1]) < 3.0


def test_rejection_rules_fall_back():
    uv, X, R_prior, C = _scene()
    assert solve_pnp(uv[:8], X[:8], K, R_prior, (C[0], C[1]), 250.0, (0, 0)).status == "few_inliers"
    # a big attitude error in the prior: the data wins against the 3 deg prior only partly, the change exceeds 10 deg or the fit is poor
    bad = rotation_world_to_camera_official(35.0, 20.0, 12.0)
    assert solve_pnp(uv, X, K, bad, (C[0], C[1]), 250.0, (0, 0)).status in ("attitude", "rmse")
    # a height prior 40 % off: the solved height stays within the prior's pull of the data, rule fires or the rmse does
    assert solve_pnp(uv, X, K, R_prior, (C[0], C[1]), 400.0, (0, 0)).status in ("height", "rmse")
    # noisy matches
    uvn, Xn, Rp, Cn = _scene(noise=6.0)
    assert solve_pnp(uvn, Xn, K, Rp, (Cn[0], Cn[1]), 250.0, (0, 0)).status == "rmse"


def test_correspondences_undo_the_normalisation_and_the_prescale():
    """tile pixel -> original photo pixel through H^-1 and the pre-scale; map pixel -> UTM through the map tile transform."""
    w0, h0, s = 320, 256, 0.5
    w1, h1 = round(w0 * s), round(h0 * s)
    K1 = np.diag([w1 / w0, h1 / h0, 1.0]) @ K
    R = rotation_world_to_camera_official(40.0, 6.0, -4.0)
    C = np.array([5000.0, 7000.0, 220.0])
    view = normalisation_homography(K1, R, C, w1, h1, gsd_m=1.2, anchor="nadir")
    pre_pts = np.array([[10.5, 20.5], [70.0, 50.0], [150.25, 100.5]])                 # pre-scaled photo pixels (corner origin)
    q = apply_homography(view.H, pre_pts)
    tf = Affine(1.2, 0, 4000.0, 0, -1.2, 8000.0)
    en_true = np.array([[tf.c + 1.2 * 300.0, tf.f - 1.2 * 200.0], [tf.c + 5.0, tf.f - 17.0], [tf.c + 100.0, tf.f - 90.0]])
    pm = np.c_[(en_true[:, 0] - tf.c) / 1.2, (tf.f - en_true[:, 1]) / 1.2]
    nv = SimpleNamespace(view=view, src_size=(w0, h0), pre_size=(w1, h1))
    img, en = correspondences({"pts_q": q, "pts_m": pm, "inliers": np.array([True, True, True])}, nv, tf)
    np.testing.assert_allclose(img, pre_pts / s, atol=1e-6)
    np.testing.assert_allclose(en, en_true, atol=1e-9)


def test_height_prior_is_the_altitude_above_the_datum_when_the_ground_is_raised():
    """Ground 50 m above the take-off datum: camera z = alt, the 5 % prior is relative to the height above the ground there."""
    uv, X, R_prior, C = _scene(h=100.0, bs=(0, 0, 0))                    # camera 100 m above the (raised) ground
    X = X + np.array([0.0, 0.0, 50.0])
    alt = 150.0                                                            # metadata altitude above the take-off datum
    r = solve_pnp(uv, X, K, R_prior, (C[0] + 5.0, C[1]), alt, (0.0, 0.0), h_ref=100.0)
    assert r.status == "ok" and np.hypot(r.e - C[0], r.n - C[1]) < 1.5 and abs(r.h - 150.0) < 3.0


# ---- fix/pnp-centre-ippe: the IPPE starts never raise; the principal-point switch ----------------------------------------------------

def _flat_scene():
    uv, X, R_prior, C = _scene(noise=0.0)
    return uv, X, R_prior, C


@pytest.mark.parametrize("exc", [RuntimeError("boom"), ValueError("bad"), np.linalg.LinAlgError("SVD did not converge")])
def test_ippe_failure_of_any_kind_drops_the_start(monkeypatch, exc):
    from geoloc.verify import pnp as P

    def fail(*a, **k):
        raise exc
    monkeypatch.setattr(P.cv2, "solvePnPGeneric", fail)
    uv, X, R_prior, C = _flat_scene()
    assert P._ippe_starts(X, uv, K, R_prior) == []
    r = solve_pnp(uv, X, K, R_prior, (C[0] + 12.0, C[1] - 9.0), 250.0, (0.0, 0.0))
    assert r.status == "ok" and np.hypot(r.e - C[0], r.n - C[1]) < 3.0


def test_ippe_nonfinite_solution_is_dropped_and_the_finite_one_kept(monkeypatch):
    from geoloc.verify import pnp as P
    orig = P.cv2.solvePnPGeneric

    def half_nan(*a, **k):
        n, rv, tv, err = orig(*a, **k)
        return n, (rv[0], np.full((3, 1), np.nan)), (tv[0], np.full((3, 1), np.nan)), err
    monkeypatch.setattr(P.cv2, "solvePnPGeneric", half_nan)
    uv, X, R_prior, C = _flat_scene()
    starts = P._ippe_starts(X, uv, K, R_prior)
    assert len(starts) <= 1 and all(np.all(np.isfinite(d)) and np.all(np.isfinite(c)) for d, c in starts)
    assert solve_pnp(uv, X, K, R_prior, (C[0], C[1]), 250.0, (0.0, 0.0)).status == "ok"


def test_pnp_intrinsics_switch():
    from geoloc.verify.pnp import pnp_intrinsics
    Kc = intrinsics_from_focal(200.0, 320, 256)
    assert pnp_intrinsics(Kc, (320, 256), "legacy") is Kc
    Kp = pnp_intrinsics(Kc, (320, 256), "prepared")
    np.testing.assert_array_equal(Kp, [[200.0, 0, 159.5], [0, 200.0, 127.5], [0, 0, 1]])
    np.testing.assert_array_equal(Kc[:2, 2], [160.0, 128.0])                            # the input is not modified
    with pytest.raises(ValueError):
        pnp_intrinsics(Kc, (320, 256), "centre")


def test_principal_point_is_checked_at_config_load():
    from geoloc.geometry.attitude import geometry_settings
    assert geometry_settings({"fine": {"position": "pnp", "pnp": {"principal_point": "prepared"}}})["fine"]["pnp"]["principal_point"] == "prepared"
    assert geometry_settings({}) is None                                               # nothing set: config hash and cache keys unchanged
    with pytest.raises(ValueError):
        geometry_settings({"fine": {"position": "pnp", "pnp": {"principal_point": "w/2"}}})
