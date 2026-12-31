"""verify.frame_f: per-frame focal length from the chosen check's own inliers (shrunk toward the stated f), fallbacks, the camera with that
f, and the redo of the chosen check + the chain at that f. CPU only; exact synthetic correspondences."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from geoloc.geometry.camera import intrinsics_from_config
from geoloc.verify import verify as V
from geoloc.verify.pnp import _project
from geoloc.verify.verify import (
    CandidateCheck,
    estimate_frame_f,
    frame_f_settings,
    scaled_camera,
)

CAM = {"width_px": 640, "height_px": 512, "hfov_deg": 32.0, "calibrated": True}
H = 1500.0
R_NADIR = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])        # world (E, N, U) -> camera looking straight down


def _pnp_in(true_ratio=0.975, tilt_deg=20.0, n=12, spread=1.0):
    """Exact correspondences of a camera at H whose TRUE f = stated f x true_ratio; pnp_in carries the STATED K (as the pipeline's)."""
    K = intrinsics_from_config(CAM)
    Kt = K.copy()
    Kt[0, 0] *= true_ratio
    Kt[1, 1] *= true_ratio
    R = Rotation.from_euler("x", tilt_deg, degrees=True).as_matrix() @ R_NADIR
    C = np.array([0.0, 0.0, H])
    w, h = CAM["width_px"], CAM["height_px"]
    us, vs = np.meshgrid(np.linspace(w / 2 - spread * w * 0.45, w / 2 + spread * w * 0.45, n),
                         np.linspace(h / 2 - spread * h * 0.45, h / 2 + spread * h * 0.45, n))
    uv = np.c_[us.ravel(), vs.ravel()]
    d = (R.T @ np.linalg.solve(Kt, np.c_[uv, np.ones(len(uv))].T)).T
    X = C + (-C[2] / d[:, 2])[:, None] * d
    assert np.allclose(_project(R, C, X, Kt), uv, atol=1e-6)
    return {"uv": uv, "X": X, "sel": np.ones(len(uv), bool), "conf": None, "K": K, "R0": R, "anchor": (0.0, 0.0), "h0": H,
            "origin": (0.0, 0.0), "cfg": {}, "h_ref": H, "src_size": (w, h)}


def test_settings():
    assert frame_f_settings({}) is None and frame_f_settings({"frame_f": {"enabled": False}}) is None
    s = frame_f_settings({"frame_f": {"enabled": True}})
    assert s["sigma_f_frac"] == 0.02 and s["min_inliers"] == 30 and s["min_spread"] == 0.15
    with pytest.raises(ValueError):
        frame_f_settings({"frame_f": {"enabled": True, "sigma": 0.02}})


def test_tilted_frame_recovers_f_with_a_weak_prior():
    s, h, sig = estimate_frame_f(_pnp_in(), {**frame_f_settings({"frame_f": {"enabled": True}}), "sigma_f_frac": 0.5})
    assert sig["v_ff_why"] == 0 and s == pytest.approx(-0.025, abs=0.002) and h == pytest.approx(H, rel=0.003)


def test_nadir_frame_is_shrunk_toward_the_stated_f():
    """At nadir only f / h is observed: the 2.5 % splits by the priors' variances (sigma_f 2 % vs sigma_h 5 %: f takes ~14 %)."""
    s, h, sig = estimate_frame_f(_pnp_in(tilt_deg=0.0), frame_f_settings({"frame_f": {"enabled": True}}))
    assert sig["v_ff_why"] == 0 and -0.025 < s < 0 and abs(s) < 0.3 * 0.025
    assert (1 + s) * H / h == pytest.approx(0.975, rel=1e-3)                # the ratio the data fix is met exactly


@pytest.mark.parametrize("kw, why", [({"n": 5}, "few_inliers"), ({"spread": 0.2}, "spread")])
def test_fallbacks(kw, why):
    s, h, sig = estimate_frame_f(_pnp_in(**kw), frame_f_settings({"frame_f": {"enabled": True}}))
    assert math.isnan(s) and math.isnan(h) and sig["v_ff_why"] == V.FRAME_F_WHY[why]
    s, _, sig = estimate_frame_f(None, frame_f_settings({"frame_f": {"enabled": True}}))
    assert math.isnan(s) and sig["v_ff_why"] == V.FRAME_F_WHY["no_inputs"]


def test_scaled_camera():
    K0, K1 = intrinsics_from_config(CAM), intrinsics_from_config(scaled_camera(CAM, -0.025))
    assert K1[0, 0] == pytest.approx(K0[0, 0] * 0.975) and K1[1, 1] == pytest.approx(K0[1, 1] * 0.975)
    assert K1[0, 2] == K0[0, 2] and K1[1, 2] == K0[1, 2]


def test_redo_and_chain_use_the_frame_f(monkeypatch):
    """The chosen check is redone with the estimated f and the solve's height; the chain gets the redone check and passes use that camera."""
    import geoloc.verify.precision as P
    best = CandidateCheck(0, 10.0, 20.0, 1.0, 0.0)
    best.verified, best.n_inliers, best.e_ref, best.n_ref = True, 50, 10.0, 20.0
    best.pnp = {"status": "ok", "h": H}
    best.pnp_in = _pnp_in()
    redo = CandidateCheck(0, 10.0, 20.0, 1.0, 0.0)
    redo.verified, redo.n_inliers, redo.e_ref, redo.n_ref = True, 60, 11.0, 21.0
    redo.pnp = {"status": "ok", "h": H}
    calls = []

    def fake_check(image, row, cam, pmap, pk, matcher, vcfg, gsd, margin, debug=False):
        calls.append((float(row["agl"]), intrinsics_from_config(cam)[0, 0], pk["e"], pk["n"]))
        return redo
    monkeypatch.setattr(V, "_check_peaks", lambda *a, **k: [best])
    monkeypatch.setattr(V, "select_best", lambda checks, vcfg=None: 0)
    monkeypatch.setattr(V, "verify_signals", lambda checks, b: {})
    monkeypatch.setattr(V, "check_candidate", fake_check)
    monkeypatch.setattr(P, "chain_active", lambda vcfg, pnp: True)
    seen = {}

    def fake_chain(b, row, pass_fn, vcfg, pnp, gsd, limit, t0, log_view=False):
        seen["b"] = b
        pass_fn({"e": 1.0, "n": 2.0}, gsd)
        return float(b.e_ref), float(b.n_ref), {}
    monkeypatch.setattr(P, "run_chain", fake_chain)
    vcfg = {"gsd_mode": "floor", "gsd_m": 1.2, "max_upsample": 1.5, "margin_min_m": 150.0, "margin_cells": 4,
            "frame_f": {"enabled": True, "sigma_f_frac": 0.5}, "scale_from_solve": {"enabled": True}}
    meta = pd.Series({"agl": H * 1.02, "sigma_m": 20.0})
    v = V.verify_candidates(None, meta, {**CAM, "_geometry": {"fine": {"pnp": {}}}}, None, [{"rank": 0, "e": 10.0, "n": 20.0}], None, vcfg, 16.0)
    f0 = intrinsics_from_config(CAM)[0, 0]
    assert seen["b"] is redo and v.signals["v_ff_redo"] == 1.0
    (h_redo, f_redo, e_redo, n_redo), (h_pass, f_pass, _, _) = calls
    assert (e_redo, n_redo) == (10.0, 20.0)                                # the redo checks the candidate's own peak
    assert f_redo == pytest.approx(f0 * (1 + v.signals["v_ff_s"])) and v.signals["v_ff_s"] == pytest.approx(-0.025, abs=0.003)
    assert h_redo == pytest.approx(v.signals["v_ff_h"]) and f_pass == pytest.approx(f_redo) and h_pass == pytest.approx(H)
