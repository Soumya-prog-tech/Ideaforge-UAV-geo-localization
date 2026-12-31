"""verify.render_match (geoloc/verify/render_match.py): the map drawn in the photo's own view, matched against the untouched photo."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rasterio import Affine

from geoloc.normalize import camera_pose, normalize_image
from geoloc.verify import render_match as RM
from geoloc.verify.matchers import SiftMatcher
from geoloc.verify.verify import verify_candidates

EPSG = 32642
CAM = {"width_px": 320, "height_px": 256, "hfov_deg": 77.2527, "_geometry": {"attitude_model": "official", "fine": {"position": "pnp", "pnp": {}}}}


def texture(E, N):
    """A deterministic, textured 'satellite map' as a function of ground position (metres)."""
    rng = np.random.default_rng(3)
    out = 120 + 25 * np.sin(E / 37.0) * np.cos(N / 23.0)
    for fx, fy, ph, a in rng.uniform([5, 5, 0, 8], [60, 60, 6.28, 25], (24, 4)):
        out = out + a * np.sin(E / fx + N / fy + ph)
    blobs = rng.uniform([-3000, -3000, 15, 20], [3000, 3000, 120, 60], (900, 4))
    for bx, by, r, a in blobs:
        out = out + a * np.exp(-((E - bx) ** 2 + (N - by) ** 2) / (2 * r * r))
    return np.clip(out, 1, 255).astype(np.uint8)


class FakeMap:
    """PreparedMap stand-in: read() samples `texture` at the window's pixel centres."""
    epsg = EPSG

    def read(self, bounds, gsd, resampling="bilinear"):
        left, bottom, right, top = bounds
        w, h = round((right - left) / gsd), round((top - bottom) / gsd)
        t = Affine(gsd, 0, left, 0, -gsd, top)
        xx, yy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        E, N = left + xx * gsd, top - yy * gsd
        return SimpleNamespace(data=texture(E, N)[None], transform=t, valid=np.ones((h, w), bool), gsd_m=gsd, epsg=EPSG, level=-1)


def meta(agl=1500.0, phi1=37.0, pitch=4.0, roll=-3.0):
    return pd.Series({"agl": agl, "phi1": phi1, "yaw_dji": phi1 - 180.0, "pitch_dji": pitch, "roll_dji": roll,
                      "tilt_pitch_deg": -pitch, "tilt_roll_deg": roll, "lat": np.nan, "lon": np.nan})


def vcfg(mode="replace", **rm):
    return {"matcher": "sift", "sift": {"max_keypoints": 4000, "ratio": 0.8}, "mask_erode_px": 2, "min_matches": 8, "min_inliers": 15,
            "model": "similarity", "contrast": "none", "polarity": "normal", "gsd_m": 1.2, "gsd_mode": "floor", "max_upsample": 1.5,
            "margin_min_m": 150, "margin_cells": 4, "top_k": 3, "rerank": "inliers",
            "ransac": {"thresh_px": 3.0, "max_iters": 5000, "confidence": 0.999},
            "plausible": {"max_rotation_deg": 8, "max_log_scale": 0.15, "max_anisotropy": 0.1, "max_shear": 0.1, "max_perspective": 0.15},
            "render_match": {"mode": mode, **rm}}


def photo_at(m, e, n):
    """The 'photo': the map seen by the true camera at (e, n) (no pad)."""
    K, R, C = camera_pose(m, CAM, EPSG, (320, 256), centre_en=(e, n))
    return RM.Rendering(K, R, C, (320, 256), 0, FakeMap(), max(1.2, C[2] / K[0, 0]), 75.0).image


def test_rays_hit_the_ground_below_a_nadir_camera():
    K, R, C = camera_pose(meta(agl=1000.0, pitch=0.0, roll=0.0), CAM, EPSG, (320, 256), centre_en=(100.0, 200.0))
    E, N, ok = RM.ray_ground(C, RM.pixel_rays(K, R, np.array([160.0]), np.array([128.0])))
    assert ok[0] and E[0] == pytest.approx(100.0, abs=1e-6) and N[0] == pytest.approx(200.0, abs=1e-6)
    np.testing.assert_allclose(RM.project(K, R, C, np.c_[E, N]), [[160.0, 128.0]], atol=1e-6)


def test_rendering_is_consistent_with_the_canvas_warp():
    """Render match and the shipped canvas warp use the same camera model: warping the rendering top-down reproduces the map."""
    m = meta(agl=800.0)
    img = photo_at(m, 0.0, 0.0)
    nv = normalize_image(img, m, CAM, 4.0, EPSG, centre_en=(0.0, 0.0))
    t = nv.transform
    yy, xx = np.nonzero(nv.valid)
    sel = slice(None, None, 7)
    E, N = t.c + (xx[sel] + 0.5) * t.a, t.f + (yy[sel] + 0.5) * t.e
    ref = texture(E, N).astype(float)
    got = nv.image[yy[sel], xx[sel]].astype(float)
    assert np.corrcoef(ref, got)[0, 1] > 0.9


@pytest.mark.parametrize("agl", [300.0, 1500.0])
def test_a_candidate_off_by_tens_of_metres_is_verified_and_moved_to_the_truth(agl):
    m = meta(agl=agl)
    photo = photo_at(m, 0.0, 0.0)
    off = 0.03 * agl + 10.0
    peak = {"rank": 1, "e": off, "n": -0.7 * off, "score": 1.0, "rotation_deg": 0.0}
    c = RM.check_candidate_render_match(photo, m, CAM, FakeMap(), peak, SiftMatcher(vcfg()), vcfg(), margin_m=200.0, debug=True)
    assert c.view == "render_match" and c.verified and c.n_inliers >= 30
    assert np.hypot(c.e_anchor, c.n_anchor) < 0.01 * agl + 2.0          # the similarity's nadir answer
    assert c.pnp["status"] == "ok" and np.hypot(c.e_ref, c.n_ref) < 0.01 * agl + 2.0


def test_wrong_place_does_not_verify():
    m = meta(agl=1200.0)
    photo = photo_at(m, 0.0, 0.0)
    peak = {"rank": 1, "e": 2500.0, "n": -1800.0, "score": 1.0, "rotation_deg": 0.0}
    c = RM.check_candidate_render_match(photo, m, CAM, FakeMap(), peak, SiftMatcher(vcfg()), vcfg(), margin_m=200.0)
    assert not c.verified


def test_modes_in_verify_candidates():
    m = meta(agl=1500.0)
    photo = photo_at(m, 0.0, 0.0)
    peaks = [{"rank": 1, "e": 2500.0, "n": 2500.0, "score": 2.0, "rotation_deg": 0.0},
             {"rank": 2, "e": 40.0, "n": -25.0, "score": 1.0, "rotation_deg": 0.0}]
    for mode in ("replace", "best", "fallback"):
        cfg = vcfg(mode)
        r = verify_candidates(photo, m, CAM, FakeMap(), peaks, SiftMatcher(cfg), cfg, cell_m=64.0)
        assert r.best is not None and r.checks[r.best].rank == 2, mode
        assert np.hypot(r.e, r.n) < 20.0, mode
        assert r.signals["v_render_match_ran"] == (0.0 if mode == "fallback" else 1.0), mode   # fallback: the canvas path verified this clean photo
    blank = np.zeros_like(photo)                                  # nothing to match in either view: fallback runs render match, verifies none
    cfg = vcfg("fallback")
    r = verify_candidates(blank, m, CAM, FakeMap(), peaks, SiftMatcher(cfg), cfg, cell_m=64.0)
    assert r.best is None and r.signals["v_render_match_ran"] == 1.0
    off = vcfg("replace", min_agl_m=2000.0)                      # below the gate: the canvas path, no render-match signals
    r = verify_candidates(photo, m, CAM, FakeMap(), peaks, SiftMatcher(off), off, cell_m=64.0)
    assert "v_render_match_mode" not in r.signals and all(c.view == "canvas" for c in r.checks)


def test_settings_refuse_an_unknown_mode():
    with pytest.raises(ValueError):
        RM.settings({"render_match": {"mode": "sometimes"}})
    assert RM.active({"render_match": {"mode": "replace", "min_agl_m": 800}}, 500.0) == "off"
    assert RM.active({}, 1500.0) == "off"
