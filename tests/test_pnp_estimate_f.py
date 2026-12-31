"""fine.pnp.estimate_f (default off) and serve.camera_f_scale, on the self-test frames of scripts/analysis/geometry_selftest.py.

The frames are exact (flat ground, true pose, exact metadata attitude and altitude). "Stated" = the calibration the serve path is given; a
focal error means the stated f is the true f / 0.985 (the real-data refit, docs/analysis/calib_residuals.md, found f about 1.5 % short).
What is pinned down:
- off is the solver as before (f_frac 0, the same pose); on, an exact camera stays exact;
- with a distortion-free lens and a tilted frame the 1.5 % error is recovered (to 0.1 % at 25 deg) and the position error shrinks;
- at nadir f and the height are interchangeable: the error splits by the priors' variances (sigma_f 3 % vs sigma_h 5 %: f takes 26 %);
- with the real lens (k1 -0.28) the recovery overshoots: PnP rescales f after the frame was undistorted with the stated f. Pinned as is.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from geoloc.eval.overrides import apply_changes
from geoloc.geometry.attitude import geometry_settings
from geoloc.serve import row as R
from geoloc.verify.pnp import DEFAULTS

SPEC = importlib.util.spec_from_file_location("geometry_selftest", Path(__file__).resolve().parents[1] / "scripts/analysis/geometry_selftest.py")
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)

TRUE_RATIO = 0.985                      # true f / stated f


def _solve(camname, alt, pitch, roll, yaw=30.0, ratio=1.0, estimate=False, distortion=True):
    true = dict(G.CAMERAS[camname])
    if not distortion:
        true.update(cam_k1=0.0, cam_k2=0.0, cam_p1=0.0, cam_p2=0.0)
    e0, n0, _, _, X, uv, _ = G.scene(true, alt, yaw, pitch, roll)
    stated = {**true, "cam_fx": true["cam_fx"] / ratio, "cam_fy": true["cam_fy"] / ratio}
    res, *_ = G.serve_solve(stated, alt, yaw, pitch, roll, X, uv, (e0, n0), pnp_cfg={"estimate_f": True} if estimate else None)
    return res, float(np.hypot(res.e - e0, res.n - n0))


def test_defaults_off():
    assert DEFAULTS["estimate_f"] is False and DEFAULTS["sigma_f_frac"] == 0.03


@pytest.mark.parametrize("cam", list(G.CAMERAS))
@pytest.mark.parametrize("alt,pitch,roll", [(150.0, 0.0, 0.0), (500.0, 15.0, 0.0), (2000.0, 25.0, 25.0)])
def test_exact_camera_stays_exact(cam, alt, pitch, roll):
    off, d_off = _solve(cam, alt, pitch, roll)
    on, d_on = _solve(cam, alt, pitch, roll, estimate=True)
    assert off.f_frac == 0.0
    assert on.status == "ok" and abs(on.f_frac) < 1e-6 and d_on < 0.01 and abs(on.dh_frac) < 1e-5 and on.rmse_px < 1e-4
    assert abs(on.e - off.e) < 0.01 and abs(on.n - off.n) < 0.01


@pytest.mark.parametrize("cam", list(G.CAMERAS))
@pytest.mark.parametrize("alt,pitch,roll,tol", [(150.0, 25.0, 25.0, 0.001), (2000.0, 25.0, 0.0, 0.001), (500.0, 15.0, 15.0, 0.002)])
def test_focal_error_recovered_on_tilted_frames(cam, alt, pitch, roll, tol):
    off, d_off = _solve(cam, alt, pitch, roll, ratio=TRUE_RATIO, distortion=False)
    on, d_on = _solve(cam, alt, pitch, roll, ratio=TRUE_RATIO, estimate=True, distortion=False)
    assert on.status == "ok"
    assert abs(on.f_frac - (TRUE_RATIO - 1)) < tol, on.f_frac
    assert d_on < 0.3 * d_off, (d_on, d_off)
    assert abs(on.dh_frac) < abs(off.dh_frac)


def test_nadir_splits_the_error_by_the_priors():
    on, _ = _solve("pokhran", 500.0, 0.0, 0.0, ratio=TRUE_RATIO, estimate=True, distortion=False)
    share = DEFAULTS["sigma_f_frac"] ** 2 / (DEFAULTS["sigma_f_frac"] ** 2 + DEFAULTS["sigma_h_frac"] ** 2)
    assert on.f_frac == pytest.approx((TRUE_RATIO - 1) * share, rel=0.1)


def test_real_lens_overshoots_as_documented():
    on, _ = _solve("pokhran", 500.0, 15.0, 15.0, ratio=TRUE_RATIO, estimate=True)
    assert -0.03 < on.f_frac < TRUE_RATIO - 1 - 0.002          # more than the true 1.5 % (about 2 %)


def test_config_checks():
    base = {"fine": {"position": "pnp", "pnp": {}}}
    assert geometry_settings({"fine": {"position": "pnp", "pnp": {"estimate_f": True, "sigma_f_frac": 0.03}}})["fine"]["pnp"]["estimate_f"] is True
    with pytest.raises(ValueError):
        geometry_settings({**base, "fine": {"position": "pnp", "pnp": {"estimate_f": "yes"}}})
    with pytest.raises(ValueError):
        geometry_settings({**base, "fine": {"position": "pnp", "pnp": {"sigma_f_frac": 0}}})


def test_camera_f_scale_row_and_config_key():
    r = R.parse_row({k: str(v) for k, v in {"filename": "a.png", "lat_sc": 1, "lon_sc": 2, "alt": 500, "yaw": 0, "pitch": 0, "roll": 0,
                                             "cam_fx": 200.0, "cam_fy": 202.0, "cam_cx": 160, "cam_cy": 128}.items()})
    assert R.scale_focal(r, 1.0) is r
    s = R.scale_focal(r, 0.985)
    assert s["cam_fx"] == pytest.approx(197.0) and s["cam_fy"] == pytest.approx(198.97) and r["cam_fx"] == 200.0
    K, _, K_new = R.lens_model(s, 320, 256)
    assert K[0, 0] == pytest.approx(197.0) and K_new[0, 0] == pytest.approx((197.0 + 198.97) / 2)
    with pytest.raises(ValueError):
        R.scale_focal(r, 0.0)
    cfg, applied = apply_changes({"serve": {"per_candidate_s": 2.5}}, {"serve.camera_f_scale": 0.985})
    assert cfg["serve"]["camera_f_scale"] == 0.985 and applied == [("serve.camera_f_scale", 0.985)]


def test_locator_camera_row_reads_the_config():
    from geoloc.serve.locator import Locator

    class Stub:
        serve = {"camera_f_scale": 0.985}
    r = {"cam_fx": 200.0, "cam_fy": 200.0}
    assert Locator.camera_row(Stub(), r)["cam_fx"] == pytest.approx(197.0)
    Stub.serve = {}
    assert Locator.camera_row(Stub(), r) is r
