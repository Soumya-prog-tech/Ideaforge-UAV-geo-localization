"""verify.scale_from_solve: after the first PnP the precision chain (recentre, consensus, their renders and PnP priors, the verify GSD) uses
the solved camera height instead of the metadata AGL; the bands keep the metadata AGL. CPU only."""

import numpy as np
import pandas as pd
import pytest

from geoloc.geometry.camera import intrinsics_from_config
from geoloc.geometry.crs import utm_to_latlon, utm_to_pixel
from geoloc.geometry.homography import apply_homography, image_to_ground_homography
from geoloc.geometry.pose import nadir_rotation
from geoloc.normalize import camera_pose, normalize_image
from geoloc.verify import verify as V
from geoloc.verify.verify import (
    CandidateCheck,
    scale_from_solve_settings,
    solved_scale_row,
    verify_gsd,
)

CAM = {"width_px": 1200, "height_px": 800, "hfov_deg": 52.5, "calibrated": True}
EPSG = 32650
C = np.array([400123.4, 3300567.8, 300.0])          # TRUE camera: 300 m above flat ground
SPOTS = np.array([(60, 0), (0, 70), (-80, -40), (50, -60)])   # metres from the camera's nadir point
VCFG = {"gsd_mode": "floor", "gsd_m": 1.2, "max_upsample": 1.5, "high_alt": {"above_m": 600, "gsd_mode": "adaptive"},
        "gsd_min_m": 0.3, "target_px": 512, "scale_from_solve": {"enabled": True}}


def _meta(agl):
    lat, lon = utm_to_latlon(C[0], C[1], EPSG)
    return pd.Series({"lat": float(lat), "lon": float(lon), "agl": float(agl), "phi1": 0.0, "sigma_m": 8.0})


def _render():
    """Nadir photo of Gaussian spots (sigma 3 m) seen from the TRUE camera."""
    K = intrinsics_from_config(CAM)
    Hgi = image_to_ground_homography(K, nadir_rotation(0.0), C)
    yy, xx = np.mgrid[0:CAM["height_px"], 0:CAM["width_px"]]
    g = apply_homography(Hgi, np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5])
    v = sum(np.exp(-((g[:, 0] - C[0] - de) ** 2 + (g[:, 1] - C[1] - dn) ** 2) / 18.0) for de, dn in SPOTS)
    return (np.clip(v.reshape(CAM["height_px"], CAM["width_px"]), 0, 1) * 250).astype(np.uint8)


def _spot_error_m(nv) -> float:
    """Largest distance (m) between where the canvas shows each spot (intensity centroid) and where its ground position maps."""
    worst = 0.0
    for de, dn in SPOTS:
        x, y = utm_to_pixel(C[0] + de, C[1] + dn, nv.transform)
        x0, y0 = int(x) - 12, int(y) - 12
        w = nv.image[y0:y0 + 25, x0:x0 + 25].astype(float)
        yy, xx = np.mgrid[y0:y0 + 25, x0:x0 + 25]
        cx, cy = (w * (xx + 0.5)).sum() / w.sum(), (w * (yy + 0.5)).sum() / w.sum()
        worst = max(worst, float(np.hypot(cx - x, cy - y)) * nv.gsd_m)
    return worst


def _check(h, status="ok"):
    c = CandidateCheck(0, C[0], C[1], 1.0, 0.0)
    c.pnp = {"status": status, "h": h}
    return c


@pytest.mark.parametrize("off", [1.05, 0.95])
def test_later_stages_render_at_the_true_scale(off):
    """Metadata AGL 5 % off: the canvas at the metadata AGL misplaces the spots by ~5 % of their distance (3.5-4.5 m here); the row from
    the solved height (= the truth) renders them where they are."""
    meta = _meta(C[2] * off)
    img = _render()
    wrong = _spot_error_m(normalize_image(img, meta, CAM, 0.6, EPSG))
    row, _, sig = solved_scale_row(meta, _check(C[2]), CAM, VCFG, 1.2)
    right = _spot_error_m(normalize_image(img, row, CAM, 0.6, EPSG))
    assert sig["v_sfs_used"] == 1.0 and sig["v_sfs_ratio"] == pytest.approx(1 / off)
    assert wrong > 2.5 and right < 0.6
    assert camera_pose(row, CAM, EPSG)[2][2] == pytest.approx(C[2])      # render-match renders and the PnP prior read the same height
    assert meta["agl"] == pytest.approx(C[2] * off)                       # the caller's row is not changed


def test_bands_stay_with_the_metadata_agl():
    """Metadata 620 m (high_alt band: adaptive), solve 580 m: the GSD uses the adaptive rule (the metadata's band) at the solved height."""
    row, g, _ = solved_scale_row(_meta(620.0), _check(580.0), CAM, VCFG, 99.0)
    assert row["agl"] == 580.0
    assert g == pytest.approx(verify_gsd(580.0, CAM, {**VCFG, "gsd_mode": "adaptive"}))
    assert g != pytest.approx(verify_gsd(580.0, CAM, VCFG))               # the solved height alone would pick the floor rule


@pytest.mark.parametrize("check, why", [(_check(300.0, "height"), "solve rejected"), (_check(np.nan), "no height"),
                                        (_check(390.0), "beyond max_dev 0.2")])
def test_unused_without_a_good_solve(check, why):
    meta = _meta(300.0)
    row, g, sig = solved_scale_row(meta, check, CAM, VCFG, 1.23)
    assert row is meta and g == 1.23 and sig["v_sfs_used"] == 0.0, why


def test_off_by_default():
    assert scale_from_solve_settings({}) is None and scale_from_solve_settings({"scale_from_solve": {"enabled": False}}) is None
    meta = _meta(300.0)
    assert solved_scale_row(meta, _check(280.0), CAM, {}, 1.2) == (meta, 1.2, {})
    with pytest.raises(ValueError):
        scale_from_solve_settings({"scale_from_solve": {"enabled": True, "max_dev": 1.5}})


def test_verify_candidates_hands_the_solved_row_to_the_chain(monkeypatch):
    """The chain (run_chain) and its passes get the solved row and GSD; the checks the gate reads were made at the metadata AGL."""
    import geoloc.verify.precision as P
    got = {}
    best = _check(300.0)
    best.verified, best.n_inliers, best.e_ref, best.n_ref = True, 50, C[0], C[1]
    def fake_checks(image, meta_row, *a, **k):
        got["check_row"] = meta_row
        return [best]
    monkeypatch.setattr(V, "_check_peaks", fake_checks)
    monkeypatch.setattr(V, "select_best", lambda checks, vcfg=None: 0)
    monkeypatch.setattr(V, "verify_signals", lambda checks, b: {})
    monkeypatch.setattr(P, "chain_active", lambda vcfg, pnp: True)

    def fake_chain(b, row, pass_fn, vcfg, pnp, gsd, limit, t0, log_view=False):
        got.update(chain_row=row, chain_gsd=gsd)
        return float(b.e_ref), float(b.n_ref), {}
    monkeypatch.setattr(P, "run_chain", fake_chain)
    cam = {**CAM, "_geometry": {"fine": {"pnp": {}}}}
    vcfg = {**VCFG, "margin_min_m": 150.0, "margin_cells": 4}
    v = V.verify_candidates(None, _meta(315.0), cam, None, [{"rank": 0, "e": C[0], "n": C[1]}], None, vcfg, 16.0)
    assert got["check_row"]["agl"] == 315.0 and got["chain_row"]["agl"] == 300.0
    assert got["chain_gsd"] == pytest.approx(verify_gsd(300.0, CAM, VCFG, band_agl=315.0))
    assert v.signals["v_sfs_used"] == 1.0
