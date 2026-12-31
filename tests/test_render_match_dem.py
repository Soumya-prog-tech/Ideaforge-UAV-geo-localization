"""Render-match PnP with geometry.height dem_agl (geoloc/verify/render_match.py _apply_pnp_render_match): the matched map points get their DEM
heights above the rendering's ground level; flat ground is unchanged. A fake rendering whose ground() returns the true (E, N) of each match
and a planar DEM (1 degree slope); no GPU, no files."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import geoloc.geometry.dem_height as DH
from geoloc.geometry.attitude import rotation_world_to_camera_official
from geoloc.geometry.camera import intrinsics_from_focal
from geoloc.geometry.dem_height import DemSurface
from geoloc.serve.row import parse_row
from geoloc.verify.render_match import _apply_pnp_render_match
from geoloc.verify.verify import CandidateCheck

F, W, H = 199.3, 320, 256
K = intrinsics_from_focal(F, W, H)
H_TAKEOFF, SLOPE_DEG, AGL_ABOVE_GROUND = 191.0, 1.0, 800.0


def _dem():
    res, half = 30.0, 4000.0
    e = np.arange(-half, half + res, res)
    n = e[::-1]
    E, N = np.meshgrid(e, n)
    data = H_TAKEOFF + 6.0 + np.tan(np.radians(SLOPE_DEG)) * E                  # ground 6 m above take-off at the camera, rising east
    return DemSurface(data, SimpleNamespace(a=res, c=e[0] - res / 2, e=-res, f=n[0] + res / 2))


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    dem = _dem()
    g0 = float(dem.height(0.0, 0.0))
    Cw = np.array([0.0, 0.0, g0 + AGL_ABOVE_GROUND])                           # absolute camera position
    R_true = rotation_world_to_camera_official(30.0, 2.0, -1.5)
    R_prior = rotation_world_to_camera_official(30.3, 2.4, -1.2)
    uv = np.c_[rng.uniform(5, W - 5, 60), rng.uniform(5, H - 5, 60)]
    d = np.c_[(uv - K[:2, 2]) / F, np.ones(len(uv))] @ R_true
    t = (Cw[2] - g0) / -d[:, 2]
    for _ in range(30):
        P = Cw + d * t[:, None]
        t = (Cw[2] - dem.height(P[:, 0], P[:, 1])) / -d[:, 2]
    P = Cw + d * t[:, None]
    uv = uv + rng.normal(0, 0.3, uv.shape)
    alt = Cw[2] - H_TAKEOFF                                                     # metadata altitude above take-off
    row = pd.Series({"agl": alt, "alt_takeoff_pt_dem": H_TAKEOFF})
    return dem, Cw, R_prior, uv, P, row, g0


def _run(monkeypatch, dem_on: bool):
    dem, Cw, R_prior, uv, P, row, g0 = _scene()
    monkeypatch.setattr(DH, "load_dem", lambda path=None: dem)
    h_render = Cw[2] - g0 if dem_on else float(row["agl"])                      # camera_pose: height above the DEM there, or alt
    rd = SimpleNamespace(C=np.array([25.0, -15.0, h_render]), ground=lambda pm: (pm[:, 0], pm[:, 1], np.ones(len(pm), bool)))
    c = CandidateCheck(1, 25.0, -15.0, 0.5, 0.0)
    c.e_ref, c.n_ref, c.verified = 25.0, -15.0, True                            # the anchor answer, 29 m off
    geo = {"height": "dem_agl", "dem": "fake"} if dem_on else None
    _apply_pnp_render_match(c, K, R_prior, rd, uv, P[:, :2].copy(), None, np.ones(len(uv), bool), row, (W, H), {"pnp": {}}, geo=geo)
    return c, Cw


def test_dem_removes_the_slope_bias(monkeypatch):
    flat, Cw = _run(monkeypatch, dem_on=False)
    dem, _ = _run(monkeypatch, dem_on=True)
    assert flat.pnp["status"] == "ok" and dem.pnp["status"] == "ok"
    e_flat = np.hypot(flat.e_ref - Cw[0], flat.n_ref - Cw[1])
    e_dem = np.hypot(dem.e_ref - Cw[0], dem.n_ref - Cw[1])
    assert e_flat > 8.0                                                         # about h sin(1 deg) = 14 m
    assert e_dem < 3.0


def test_flat_ground_path_unchanged(monkeypatch):
    """geo None and geo without dem_agl give the same answer (the default path is untouched)."""
    a, _ = _run(monkeypatch, dem_on=False)
    dem, Cw, R_prior, uv, P, row, g0 = _scene()
    rd = SimpleNamespace(C=np.array([25.0, -15.0, float(row["agl"])]), ground=lambda pm: (pm[:, 0], pm[:, 1], np.ones(len(pm), bool)))
    b = CandidateCheck(1, 25.0, -15.0, 0.5, 0.0)
    b.e_ref, b.n_ref, b.verified = 25.0, -15.0, True
    _apply_pnp_render_match(b, K, R_prior, rd, uv, P[:, :2].copy(), None, np.ones(len(uv), bool), row, (W, H), {"pnp": {}},
                            geo={"attitude_model": "official"})
    assert (a.e_ref, a.n_ref) == (b.e_ref, b.n_ref)


def test_parse_row_takeoff_height():
    base = {"filename": "x.png", "lat_sc": "27", "lon_sc": "71", "alt": "800", "yaw": "0", "pitch": "0", "roll": "0",
            "cam_fx": "202", "cam_fy": "202", "cam_cx": "160", "cam_cy": "128"}
    assert parse_row({**base, "alt_takeoff_pt_dem": "191"})["alt_takeoff_pt_dem"] == 191.0
    assert np.isnan(parse_row(base)["alt_takeoff_pt_dem"])
    assert np.isnan(parse_row({**base, "alt_takeoff_pt_dem": ""})["alt_takeoff_pt_dem"])


def test_takeoff_height_falls_back_when_nan():
    assert DH.takeoff_height(pd.Series({"alt_takeoff_pt_dem": np.nan}), {"takeoff_height_m": 5.0}) == 5.0
    with pytest.raises(ValueError):
        DH.takeoff_height(pd.Series({"alt_takeoff_pt_dem": np.nan}), {})


# ---- geometry.dem_scope pnp: the DEM only in the PnP solves, the camera heights of retrieval / verify / the rendering = the take-off height ----
def _run_scope_pnp(monkeypatch):
    dem, Cw, R_prior, uv, P, row, g0 = _scene()
    monkeypatch.setattr(DH, "load_dem", lambda path=None: dem)
    rd = SimpleNamespace(C=np.array([25.0, -15.0, float(row["agl"])]), ground=lambda pm: (pm[:, 0], pm[:, 1], np.ones(len(pm), bool)))
    c = CandidateCheck(1, 25.0, -15.0, 0.5, 0.0)
    c.e_ref, c.n_ref, c.verified = 25.0, -15.0, True
    geo = {"height": "dem_agl", "dem": "fake", "dem_scope": "pnp"}
    _apply_pnp_render_match(c, K, R_prior, rd, uv, P[:, :2].copy(), None, np.ones(len(uv), bool), row, (W, H), {"pnp": {}}, geo=geo, keep=True)
    return c, Cw


def test_scope_pnp_removes_the_slope_bias_too(monkeypatch):
    c, Cw = _run_scope_pnp(monkeypatch)
    full, _ = _run(monkeypatch, dem_on=True)
    assert c.pnp["status"] == "ok"
    assert np.hypot(c.e_ref - Cw[0], c.n_ref - Cw[1]) < 3.0
    assert np.hypot(c.e_ref - full.e_ref, c.n_ref - full.n_ref) < 0.5            # the same solve, in another height datum
    assert c.pnp_in["h_ref"] == pytest.approx(DH.height_above_ground(pd.Series({"agl": c.pnp_in["h0"], "alt_takeoff_pt_dem": H_TAKEOFF}),
                                                                      {"height": "dem_agl"}, 25.0, -15.0, dem=_dem()))


def test_scope_pnp_camera_pose_uses_takeoff_height(monkeypatch):
    from geoloc.normalize import camera_pose
    dem = _dem()
    monkeypatch.setattr(DH, "load_dem", lambda path=None: dem)
    row = SimpleNamespace(agl=800.0, alt_takeoff_pt_dem=H_TAKEOFF, phi1=0.0, lat=0.0, lon=0.0)
    cam = {"width_px": W, "height_px": H, "hfov_deg": 77.0}
    geo_all = {"height": "dem_agl", "dem": "fake"}
    _, _, C_all = camera_pose(row, {**cam, "_geometry": geo_all}, 32643, centre_en=(0.0, 0.0))
    _, _, C_pnp = camera_pose(row, {**cam, "_geometry": {**geo_all, "dem_scope": "pnp"}}, 32643, centre_en=(0.0, 0.0))
    assert C_pnp[2] == 800.0
    assert C_all[2] == pytest.approx(800.0 - 6.0)                                # ground 6 m above take-off under the camera


def test_dem_scope_settings():
    from geoloc.geometry.attitude import geometry_settings
    assert "dem_scope" not in geometry_settings({"geometry": {"height": "dem_agl", "dem": "x", "dem_scope": "all"}})
    assert geometry_settings({"geometry": {"height": "dem_agl", "dem": "x", "dem_scope": "pnp"}})["dem_scope"] == "pnp"
    with pytest.raises(ValueError):
        geometry_settings({"geometry": {"height": "dem_agl", "dem": "x", "dem_scope": "coarse"}})
    with pytest.raises(ValueError):
        geometry_settings({"geometry": {"dem_scope": "pnp"}})
