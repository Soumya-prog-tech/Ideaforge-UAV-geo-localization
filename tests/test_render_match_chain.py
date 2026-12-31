"""Render match (geoloc/verify/render_match.py) inside P'(high): the precision chain in render match, mode off = the shipped path, and
serve.camera_f_scale reaching the render-match camera. Synthetic scene and SIFT, CPU (the fixtures of tests/test_render_match.py)."""

import copy
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from rasterio import Affine

from geoloc.normalize import camera_pose
from geoloc.serve import row as R  # noqa: N812
from geoloc.verify import render_match as RM
from geoloc.verify.matchers import SiftMatcher
from geoloc.verify.verify import verify_candidates
from tests.test_render_match import CAM, EPSG, meta, vcfg

HALF_M, RES_M = 4000.0, 2.0                  # the raster: +-4 km around (0, 0) at 2 m


def _raster() -> np.ndarray:
    """Multi-scale smoothed noise (deterministic), uint8 1..255."""
    rng = np.random.default_rng(7)
    n = int(2 * HALF_M / RES_M)
    out = np.zeros((n, n), np.float32)
    for k, a in ((3, 40.0), (9, 30.0), (25, 25.0), (61, 20.0)):
        out += a * cv2.GaussianBlur(rng.standard_normal((n, n)).astype(np.float32), (0, 0), k / 3.0)
    return np.clip(128 + out * 2.0, 1, 255).astype(np.uint8)


RASTER = _raster()


class FastMap:
    """PreparedMap stand-in like tests/test_render_match.FakeMap, but read() samples one precomputed raster (bilinear): fast enough for
    the precision chain's extra passes."""
    epsg = EPSG

    def read(self, bounds, gsd, resampling="bilinear"):
        left, bottom, right, top = bounds
        w, h = round((right - left) / gsd), round((top - bottom) / gsd)
        xx, yy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        E, N = left + xx * gsd, top - yy * gsd
        mx = ((E + HALF_M) / RES_M - 0.5).astype(np.float32)
        my = ((HALF_M - N) / RES_M - 0.5).astype(np.float32)
        img = cv2.remap(RASTER, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return SimpleNamespace(data=img[None], transform=Affine(gsd, 0, left, 0, -gsd, top), valid=np.ones((h, w), bool), gsd_m=gsd,
                               epsg=EPSG, level=-1)


def photo_at(m, e, n, cam=CAM):
    """The 'photo': the map seen by the true camera at (e, n)."""
    K, R_, C = camera_pose(m, cam, EPSG, (320, 256), centre_en=(e, n))
    return RM.Rendering(K, R_, C, (320, 256), 0, FastMap(), max(1.2, C[2] / K[0, 0]), 75.0).image


FakeMap = FastMap

REFINE = {"huber_px": 1.5, "rounds": 2, "reselect_px": 3.0, "max_move_sigma": 0.5, "weights": "conf"}
PEAKS = [{"rank": 1, "e": 2500.0, "n": 2500.0, "score": 2.0, "rotation_deg": 0.0},
         {"rank": 2, "e": 40.0, "n": -25.0, "score": 1.0, "rotation_deg": 0.0}]


def chain_cam():
    cam = copy.deepcopy(CAM)
    cam["_geometry"]["fine"]["pnp"] = {"refine": dict(REFINE)}
    return cam


def chain_cfg(mode=None):
    """P'(high)'s precision chain (experiments/pprime_f985_high.yaml) on the synthetic matcher settings; mode None = no render_match key."""
    cfg = vcfg(mode or "off")
    if mode is None:
        del cfg["render_match"]
    cfg["recentre"] = {"max_shift_frac": 0.2, "rule": "keep_better"}
    cfg["consensus"] = {"passes": 3, "offset_frac": 0.1, "scales": [0.95, 1.05], "max_elapsed_s": 600.0}
    return cfg


def frame(agl=1500.0):
    m = meta(agl=agl)
    m["sigma_m"] = 0.0118 * agl + 6.0        # roughly the high-altitude sigma; refine keeps a move only within max_move_sigma x sigma
    return m, photo_at(m, 0.0, 0.0)


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return a == b


def test_chain_in_render_match_runs_every_pass_in_render_match_with_refine():
    m, photo = frame()
    cfg = chain_cfg("replace")
    r = verify_candidates(photo, m, chain_cam(), FakeMap(), PEAKS, SiftMatcher(cfg), cfg, cell_m=64.0)
    b = r.checks[r.best]
    assert b.view == "render_match" and b.rank == 2
    # refine has what it needs: every match with a ground point, its confidence and the inlier mask (apply_pnp(keep=True)'s layout)
    p = b.pnp_in
    assert p is not None and len(p["uv"]) == len(p["X"]) == len(p["sel"]) == len(p["conf"]) and p["sel"].sum() >= 15
    assert p["src_size"] == (320, 256) and p["K"].shape == (3, 3)
    s = r.signals
    assert s["v_prec_raw_view"] == 1.0 and s["v_prec_rc_view"] == 1.0
    assert s["v_prec_cs1_view"] == 1.0 and s["v_prec_cs2_view"] == 1.0 and s["v_prec_cs_skipped"] == 0.0
    assert np.isfinite(s["v_prec_ref_n_sel"]) and s["v_prec_raw_pnp_ok"] == 1.0      # refine ran on the render-match solve
    assert s["v_prec_cs1_scale"] == 1.05 and s["v_prec_cs2_scale"] == 0.95           # the GSD jitter reaches the render-match passes
    assert s["v_render_match"] == 1.0 and s["v_render_match_mode"] == 1.0
    assert np.hypot(r.e, r.n) < 0.01 * 1500.0                                       # truth at (0, 0); the render pixel is ~7.4 m


def test_gsd_scale_changes_the_rendering_gsd_only():
    m, photo = frame()
    cfg = vcfg("replace", min_inliers=15)
    pk = PEAKS[1]
    a = RM.check_candidate_render_match(photo, m, CAM, FakeMap(), pk, SiftMatcher(cfg), cfg, 200.0, debug=True)
    b = RM.check_candidate_render_match(photo, m, CAM, FakeMap(), pk, SiftMatcher(cfg), cfg, 200.0, debug=True, gsd_scale=1.05)
    assert b.debug["render_gsd"] == pytest.approx(1.05 * a.debug["render_gsd"])
    assert a.verified and b.verified and np.hypot(a.e_ref - b.e_ref, a.n_ref - b.n_ref) < 1.5 * a.debug["render_gsd"]   # under 1.5 render px


def test_mode_off_is_the_shipped_path():
    """verify.render_match {mode: off} and no render_match key give the same checks, position and signals, and no render-match signal."""
    m, photo = frame()
    out = []
    for cfg in (chain_cfg(None), chain_cfg("off")):
        r = verify_candidates(photo, m, chain_cam(), FakeMap(), PEAKS, SiftMatcher(cfg), cfg, cell_m=64.0)
        out.append(r)
    a, b = out
    assert a.best == b.best and a.e == b.e and a.n == b.n
    assert set(a.signals) == set(b.signals)
    assert all(same(a.signals[k], b.signals[k]) for k in a.signals if not k.endswith("_s"))      # every non-timing signal identical
    assert [(c.rank, c.e_ref, c.n_ref, c.n_inliers, c.view) for c in a.checks] == [(c.rank, c.e_ref, c.n_ref, c.n_inliers, c.view) for c in b.checks]
    assert all(c.view == "canvas" for c in a.checks)
    assert not any(k.startswith("v_render_match") or k == "v_render_match" or k.endswith("_view") for k in a.signals)


def test_camera_f_scale_reaches_the_render_match_camera():
    """serve.camera_f_scale scales the row the camera entry is built from (Locator.camera_row); render match uses that entry, as canvas does."""
    raw = {"cam_fx": 202.4, "cam_fy": 202.4}
    cams = {}
    for scale in (1.0, 0.985):
        cam = R.camera_cfg(R.scale_focal(raw, scale), 320, 256)
        cam["_geometry"] = copy.deepcopy(CAM["_geometry"])
        cams[scale] = cam
    m, photo = frame()
    K1 = camera_pose(m, cams[1.0], EPSG, (320, 256), centre_en=(0.0, 0.0))[0]
    K2 = camera_pose(m, cams[0.985], EPSG, (320, 256), centre_en=(0.0, 0.0))[0]
    assert K2[0, 0] == pytest.approx(0.985 * K1[0, 0], rel=1e-9)
    cfg = vcfg("replace")
    c = RM.check_candidate_render_match(photo, m, cams[0.985], FakeMap(), PEAKS[1], SiftMatcher(cfg), cfg, 200.0)
    assert c.verified and c.pnp["fx"] == pytest.approx(K2[0, 0], rel=1e-9)      # the solve's K (pose_log) is the scaled one


HIGH_ALT = {"high_alt": {"above_m": 600, "gsd_mode": "adaptive"}, "very_high_alt": {"above_m": 2000, "max_upsample": 0.7},
            "gsd_min_m": 0.3, "target_px": 640}


def test_gsd_native_is_the_default_bit_for_bit():
    m, photo = frame()
    out = []
    for rm in ({}, {"gsd": "native"}):
        cfg = chain_cfg("replace")
        cfg["render_match"].update(rm)
        out.append(verify_candidates(photo, m, chain_cam(), FakeMap(), PEAKS, SiftMatcher(cfg), cfg, cell_m=64.0))
    a, b = out
    assert (a.best, a.e, a.n) == (b.best, b.e, b.n)
    assert all(same(a.signals[k], b.signals[k]) for k in a.signals if not k.endswith("_s"))


@pytest.mark.parametrize("agl, very_high_above, scale", [(1500.0, 2000.0, 1.5), (900.0, 800.0, 0.7)])
def test_gsd_verify_matches_at_the_canvas_verify_gsd(agl, very_high_above, scale):
    """gsd verify: the map is read at verify_gsd (high_alt adaptive: native / 1.5; very_high_alt: native / 0.7), the photo is resized by
    native / verify GSD, and the answer, PnP and pnp_in stay in the photo's own pixels. The synthetic raster has no texture SIFT finds at
    ~10 m pixels (in native mode too), so the 0.7 case is a 900 m frame with very_high_alt's threshold moved below it."""
    from geoloc.verify.verify import verify_gsd
    m, photo = frame(agl)
    cfg = {**chain_cfg("replace"), **HIGH_ALT}
    cfg["very_high_alt"] = {**HIGH_ALT["very_high_alt"], "above_m": very_high_above}
    cfg["render_match"]["gsd"] = "verify"
    c = RM.check_candidate_render_match(photo, m, chain_cam(), FakeMap(), PEAKS[1], SiftMatcher(cfg), cfg, 400.0, debug=True)
    assert c.debug["render_gsd"] == pytest.approx(verify_gsd(agl, chain_cam(), cfg))
    assert c.debug["match_scale"] == pytest.approx(scale, rel=1e-6)
    assert c.debug["query_size"] == (round(320 * scale), round(256 * scale))
    assert c.verified and c.pnp["status"] == "ok" and c.pnp["width"] == 320.0 and c.pnp["height"] == 256.0
    assert np.hypot(c.e_ref, c.n_ref) < 0.01 * agl                                       # truth at (0, 0)
    r = verify_candidates(photo, m, chain_cam(), FakeMap(), PEAKS, SiftMatcher(cfg), cfg, cell_m=64.0)
    p = r.checks[r.best].pnp_in
    assert r.checks[r.best].view == "render_match" and p["src_size"] == (320, 256)
    uv = p["uv"][p["sel"]]
    assert uv[:, 0].min() >= 0 and uv[:, 0].max() <= 320 and uv[:, 1].min() >= 0 and uv[:, 1].max() <= 256
    assert np.hypot(r.e, r.n) < 0.01 * agl


def test_gsd_verify_pnp_equals_native_on_the_same_matches():
    """The scale is undone exactly before PnP: matches made at scale s and divided by s give the photo-pixel matches (corner origin)."""
    K = np.array([[200.0, 0, 160.0], [0, 200.0, 128.0], [0, 0, 1.0]])
    img = (np.arange(256 * 320) % 251).astype(np.uint8).reshape(256, 320)
    for sc in (0.7, 1.5):
        out, Kq, (sx, sy) = RM.scaled_view(img, K, sc)
        assert out.shape == (round(256 * sc), round(320 * sc))
        u = np.array([[10.0, 20.0], [300.0, 200.0]])
        np.testing.assert_allclose((u * [sx, sy]) / [sx, sy], u)
        X = np.array([[0.3, -0.2, 1.0]])
        p, pq = (K @ X.T).T, (Kq @ X.T).T
        np.testing.assert_allclose(pq[:, :2] / pq[:, 2:] / [sx, sy], p[:, :2] / p[:, 2:])
    assert RM.scaled_view(img, K, 1.0)[0] is img


def test_settings_refuse_an_unknown_gsd():
    with pytest.raises(ValueError):
        RM.settings({"render_match": {"mode": "best", "gsd": "fine"}})
