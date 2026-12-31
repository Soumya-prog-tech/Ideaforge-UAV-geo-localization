"""Step 4 verification on synthetic textures (SIFT matcher: no network, no GPU)."""

import cv2
import numpy as np
import pytest
from rasterio import Affine

from geoloc.geometry.crs import pixel_to_utm
from geoloc.verify.matchers import SiftMatcher, _inside, make_matcher
from geoloc.verify.verify import (CandidateCheck, check_tile, homography_checks, select_best,
                                  verify_gsd, verify_margin, verify_signals)

GSD = 0.6
VCFG = {"matcher": "sift", "top_k": 5, "gsd_m": GSD, "margin_min_m": 60.0, "margin_cells": 4,
        "mask_erode_px": 2,
        "min_matches": 8, "sift": {"max_keypoints": 3000, "ratio": 0.8},
        "ransac": {"thresh_px": 3.0, "max_iters": 5000, "confidence": 0.999},
        "plausible": {"max_rotation_deg": 8, "max_log_scale": 0.15, "max_anisotropy": 0.1,
                      "max_shear": 0.1, "max_perspective": 0.15},
        "min_inliers": 15, "early_exit_inliers": None}


def texture(h, w, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.float32)
    for sigma, wt in ((1.5, 0.4), (4, 0.35), (12, 0.25)):
        img += wt * cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), sigma)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def map_tile(e0=500_000.0, n0=3_300_000.0, size=700, seed=0):
    """Map tile (gray, valid, transform): pixel (x, y) -> (e0 + x * GSD, n0 - y * GSD)."""
    return texture(size, size, seed), np.ones((size, size), bool), Affine(GSD, 0, e0, 0, -GSD, n0)


def check(rank=1, e=0.0, n=0.0):
    return CandidateCheck(rank, e, n, 0.5, 0.0)


def test_inside_uses_corner_origin():
    valid = np.zeros((4, 4), bool)
    valid[1, 2] = True                      # pixel x = 2, y = 1 covers [2, 3) x [1, 2)
    pts = np.array([[2.0, 1.0], [2.99, 1.99], [3.0, 1.5], [1.99, 1.5]])
    assert _inside(pts, valid).tolist() == [True, True, False, False]


def test_refines_shifted_candidate_to_truth():
    """Query = map crop at a known place; the candidate claims a position 30 m off.
    Verification must recover the true centre (sub-metre) with a near-identity H."""
    m_gray, m_valid, m_tf = map_tile()
    x0, y0, w, h = 180, 220, 300, 200                      # true crop in the map tile
    q = m_gray[y0:y0 + h, x0:x0 + w].copy()
    q_valid = np.ones_like(q, bool)
    centre_px = (w / 2, h / 2)
    true_e, true_n = pixel_to_utm(x0 + w / 2, y0 + h / 2, m_tf)
    c = check(e=true_e + 30.0, n=true_n - 20.0)            # wrong coarse hypothesis
    check_tile(q, q_valid, centre_px, m_gray, m_valid, m_tf, SiftMatcher(VCFG), VCFG, c)
    assert c.verified and c.plausible
    assert c.n_inliers >= 50 and c.inlier_ratio > 0.8
    assert np.hypot(c.e_ref - true_e, c.n_ref - true_n) < 1.0
    assert abs(c.shift_m - np.hypot(30.0, 20.0)) < 1.0
    assert abs(c.parts["rotation_deg"]) < 0.5 and abs(c.parts["log_scale"]) < 0.01


def test_unrelated_texture_is_not_verified():
    m_gray, m_valid, m_tf = map_tile(seed=0)
    q = texture(200, 300, seed=7)
    c = check()
    check_tile(q, np.ones_like(q, bool), (150, 100), m_gray, m_valid, m_tf, SiftMatcher(VCFG),
               VCFG, c)
    assert not c.verified


def test_invalid_query_pixels_give_no_matches():
    m_gray, m_valid, m_tf = map_tile()
    q = m_gray[100:300, 100:400].copy()
    c = check()
    check_tile(q, np.zeros_like(q, bool), (150, 100), m_gray, m_valid, m_tf, SiftMatcher(VCFG),
               VCFG, c)
    assert c.n_matches == 0 and not c.verified


@pytest.mark.parametrize("H,ok", [
    (np.array([[1, 0, 40], [0, 1, -25], [0, 0, 1.0]]), True),            # pure shift
    (np.array([[1.3, 0, 0], [0, 1.3, 0], [0, 0, 1.0]]), False),          # 30 % scale
    (np.array([[np.cos(0.4), -np.sin(0.4), 0], [np.sin(0.4), np.cos(0.4), 0], [0, 0, 1.0]]),
     False),                                                              # 23 deg rotation
    (np.array([[1, 0.3, 0], [0, 1, 0], [0, 0, 1.0]]), False),            # shear
    (np.array([[1, 0, 0], [0, 1, 0], [1e-3, 0, 1.0]]), False),           # strong perspective
    (np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1.0]]), False),             # reflection
])
def test_homography_checks(H, ok):
    _, plausible = homography_checks(H, 400, VCFG["plausible"])
    assert plausible is ok


def test_select_best_prefers_inliers_then_rank():
    a, b, c = check(1), check(2), check(3)
    a.verified, a.n_inliers = True, 40
    b.verified, b.n_inliers = True, 90
    c.verified, c.n_inliers = False, 300                  # not plausible: never chosen
    assert select_best([a, b, c]) == 1
    b.n_inliers = 40
    assert select_best([a, b, c]) == 0                    # tie -> better coarse rank
    assert select_best([check(1), check(2)]) is None


def test_signals():
    a, b = check(1, 0, 0), check(2, 100, 0)
    for ck, inl in ((a, 80), (b, 20)):
        ck.verified, ck.n_inliers, ck.n_matches = True, inl, 100
        ck.e_ref, ck.n_ref = ck.e, ck.n
    s = verify_signals([a, b], 0)
    assert s["v_verified"] == 1 and s["v_n_verified"] == 2 and s["v_inliers"] == 80
    assert s["v_inliers_2nd"] == 20 and s["v_agree_m"] == pytest.approx(100.0)
    assert s["v_inlier_margin"] == pytest.approx(60 / 81)
    assert verify_signals([], None) == {"v_verified": 0.0, "v_n_checked": 0, "v_n_verified": 0}


def test_make_matcher_rejects_unknown():
    with pytest.raises(ValueError):
        make_matcher({**VCFG, "matcher": "nope"})


def test_to_full_res_inverts_a_resize():
    from geoloc.verify.matchers import to_full_res
    # OpenCV convention: a full-res pixel centre x maps to (x + 0.5) * s - 0.5 after resizing
    x = np.array([[0.0, 0.0], [99.0, 49.0], [37.25, 12.5]])
    s = 0.37
    assert np.allclose(to_full_res((x + 0.5) * s - 0.5, s), x)
    assert np.allclose(to_full_res(x, 1.0), x)


def _loftr_weights_available() -> bool:
    try:
        import torch
        from pathlib import Path
        import kornia  # noqa: F401
        return (Path(torch.hub.get_dir()) / "checkpoints" / "loftr_outdoor.ckpt").exists()
    except ImportError:
        return False


@pytest.mark.skipif(not _loftr_weights_available(), reason="kornia LoFTR weights not cached")
@pytest.mark.parametrize("max_side", [1024, 256])            # 256: exercises the resize path
def test_loftr_refines_shifted_candidate(max_side):
    from geoloc.verify.matchers import LoftrMatcher
    cfg = {**VCFG, "matcher": "loftr", "loftr": {"max_side": max_side}}
    m_gray, m_valid, m_tf = map_tile(size=480)
    x0, y0, w, h = 120, 140, 240, 160
    q = m_gray[y0:y0 + h, x0:x0 + w].copy()
    q_valid = np.ones_like(q, bool)
    q_valid[:, :20] = False                                  # an invalid strip is filled, not matched
    true_e, true_n = pixel_to_utm(x0 + w / 2, y0 + h / 2, m_tf)
    c = check(e=true_e + 20.0, n=true_n + 10.0)
    check_tile(q, q_valid, (w / 2, h / 2), m_gray, m_valid, m_tf, LoftrMatcher(cfg), cfg, c)
    assert c.verified
    assert np.hypot(c.e_ref - true_e, c.n_ref - true_n) < (1.0 if max_side >= 480 else 3.0)


# ---- tile GSD and map margin (verify_gsd, verify_margin) --------------------------------------

CAM_A = {"width_px": 3976, "height_px": 2652, "hfov_deg": 52.5}   # f ~ 4031.6 px
ADAPTIVE = {"gsd_mode": "adaptive", "gsd_m": 0.6, "gsd_min_m": 0.3, "max_upsample": 1.5,
            "target_px": 640}
F_A = 3976 / (2 * np.tan(np.radians(52.5 / 2)))


@pytest.mark.parametrize("agl", [190.0, 552.0, 840.0])
def test_verify_gsd_fixed_ignores_altitude(agl):
    assert verify_gsd(agl, CAM_A, {**ADAPTIVE, "gsd_mode": "fixed"}) == 0.6
    assert verify_gsd(agl, CAM_A, {"gsd_m": 0.6}) == 0.6           # mode defaults to fixed


def test_verify_gsd_low_agl_map_floor_binds():
    """190 m: footprint 187 m / 640 = 0.29 m < 0.3 m -> the map raster's GSD."""
    g = verify_gsd(190.0, CAM_A, ADAPTIVE)
    assert g == pytest.approx(0.3)
    assert 190.0 * 3976 / F_A / 640 < 0.3                          # footprint term is lower


@pytest.mark.parametrize("agl,gsd", [(552.0, 0.8506), (840.0, 1.2944)])
def test_verify_gsd_high_agl_footprint_binds(agl, gsd):
    """Footprint width / 640: the query tile is 640 px wide."""
    g = verify_gsd(agl, CAM_A, ADAPTIVE)
    assert g == pytest.approx(gsd, abs=1e-3)
    assert agl * 3976 / F_A / g == pytest.approx(640.0)


def test_verify_gsd_small_sensor_upsample_binds():
    """A 320 px wide (thermal-like) photo: footprint / 640 would upsample it 2x; the
    max_upsample term caps that at 1.5x (GSD = native / 1.5)."""
    cam = {"width_px": 320, "height_px": 256, "hfov_deg": 30.0}
    native = 400.0 / (320 / (2 * np.tan(np.radians(15.0))))      # 0.67 m at 400 m AGL
    g = verify_gsd(400.0, cam, ADAPTIVE)
    assert g == pytest.approx(native / 1.5)
    assert g > native * 320 / 640 and g > 0.3


THERMAL = {"width_px": 320, "height_px": 256, "hfov_deg": float(np.degrees(2 * np.arctan(160 / 202.35)))}   # ideaforge, f ~ 202 px
FLOOR = {"gsd_mode": "floor", "gsd_m": 1.2, "max_upsample": 1.5}


@pytest.mark.parametrize("agl", [100.0, 200.0, 351.0, 360.0])
def test_verify_gsd_floor_is_fixed_below_the_switch(agl):
    """Below ~364 m (1.2 x 1.5 x f) the photo is enlarged at most 1.5x at 1.2 m/px: exactly the fixed mode."""
    assert verify_gsd(agl, THERMAL, FLOOR) == verify_gsd(agl, THERMAL, {**FLOOR, "gsd_mode": "fixed"}) == 1.2


@pytest.mark.parametrize("agl", [500.0, 1000.0, 2017.0])
def test_verify_gsd_floor_never_enlarges_more_than_max_upsample(agl):
    native = agl / 202.35
    g = verify_gsd(agl, THERMAL, FLOOR)
    assert g == pytest.approx(native / 1.5, rel=1e-6) and g > 1.2


def test_verify_gsd_rejects_unknown_mode():
    with pytest.raises(ValueError):
        verify_gsd(300.0, CAM_A, {**ADAPTIVE, "gsd_mode": "auto"})


@pytest.mark.parametrize("cell,margin", [(8.0, 150.0), (16.0, 150.0), (32.0, 150.0),
                                         (37.5, 150.0), (64.0, 256.0), (None, 150.0)])
def test_verify_margin(cell, margin):
    """max(150, 4 x cell): the floor for every UAV-VisLoc level (<= 32 m), cells beyond it
    for coarse levels above 37.5 m; no cell known -> the floor."""
    assert verify_margin(cell, {"margin_min_m": 150, "margin_cells": 4}) == margin


def _lightglue_pair():
    """Two LightGlue networks with different random weights (no download: features=None)."""
    pytest.importorskip("lightglue")
    import torch
    from lightglue import LightGlue
    torch.manual_seed(0)
    return LightGlue(features=None), LightGlue(features=None)


def test_load_lightglue_weights_handles_old_names_and_prefix(tmp_path):
    """A MINIMA-style checkpoint (layer names self_attn.<i>, 'matcher.' prefix) loads into the
    current LightGlue: every tensor ends up equal to the checkpoint's."""
    import torch
    from geoloc.verify.matchers import load_lightglue_weights
    target, source = _lightglue_pair()
    old = {}
    for k, v in source.state_dict().items():
        for i in range(source.conf.n_layers):
            k = k.replace(f"transformers.{i}.self_attn", f"self_attn.{i}")
            k = k.replace(f"transformers.{i}.cross_attn", f"cross_attn.{i}")
        old["matcher." + k] = v
    assert any(k.startswith("matcher.self_attn.0") for k in old)
    path = tmp_path / "ckpt.pth"
    torch.save(old, path)
    assert not torch.equal(target.transformers[0].self_attn.Wqkv.weight,
                           source.transformers[0].self_attn.Wqkv.weight)
    load_lightglue_weights(target, str(path))
    for (k, a), (_, b) in zip(target.state_dict().items(), source.state_dict().items()):
        assert torch.equal(a, b), k


def test_load_lightglue_weights_rejects_incomplete_checkpoint(tmp_path):
    import torch
    from geoloc.verify.matchers import load_lightglue_weights
    target, source = _lightglue_pair()
    partial = {k: v for k, v in source.state_dict().items() if "log_assignment" not in k}
    path = tmp_path / "partial.pth"
    torch.save(partial, path)
    with pytest.raises(RuntimeError, match="miss"):
        load_lightglue_weights(target, str(path))


# ---- verify.high_alt / verify.very_high_alt (nano_t8k's per-altitude verify keys, default off) ------------------------

T8K_HI = {"high_alt": {"above_m": 600, "gsd_mode": "adaptive"}, "very_high_alt": {"above_m": 2000, "max_upsample": 0.7}}
FLOOR_FULL = {**FLOOR, "gsd_min_m": 0.3, "target_px": 640}


@pytest.mark.parametrize("agl", [100.0, 599.0, 600.0, 1500.0, 2000.0, 2017.0])
def test_verify_gsd_without_high_alt_keys_is_unchanged(agl):
    assert verify_gsd(agl, THERMAL, {**FLOOR_FULL, "high_alt": None, "very_high_alt": None}) == verify_gsd(agl, THERMAL, FLOOR_FULL)


@pytest.mark.parametrize("agl", [100.0, 400.0, 599.9])
def test_verify_gsd_high_alt_below_threshold_keeps_base_mode(agl):
    assert verify_gsd(agl, THERMAL, {**FLOOR_FULL, **T8K_HI}) == verify_gsd(agl, THERMAL, FLOOR_FULL)


@pytest.mark.parametrize("agl", [600.0, 1000.0, 1999.0])
def test_verify_gsd_high_alt_switches_to_adaptive(agl):
    cfg = {**FLOOR_FULL, **T8K_HI}
    assert verify_gsd(agl, THERMAL, cfg) == verify_gsd(agl, THERMAL, {**FLOOR_FULL, "gsd_mode": "adaptive"})


@pytest.mark.parametrize("agl", [2000.0, 2017.0])
def test_verify_gsd_very_high_alt_applies_after_high_alt(agl):
    """Both apply: adaptive mode with max_upsample 0.7 (the photo is shrunk to 0.7 x its native size)."""
    g = verify_gsd(agl, THERMAL, {**FLOOR_FULL, **T8K_HI})
    assert g == verify_gsd(agl, THERMAL, {**FLOOR_FULL, "gsd_mode": "adaptive", "max_upsample": 0.7})
    assert g == pytest.approx(agl / 202.35 / 0.7, rel=1e-6)


def test_verify_gsd_very_high_alt_alone_uses_the_base_mode():
    cfg = {**FLOOR_FULL, "very_high_alt": T8K_HI["very_high_alt"]}
    assert verify_gsd(2017.0, THERMAL, cfg) == pytest.approx(2017.0 / 202.35 / 0.7, rel=1e-6)       # floor with 0.7
    assert verify_gsd(1999.0, THERMAL, cfg) == verify_gsd(1999.0, THERMAL, FLOOR_FULL)


def test_verify_gsd_high_alt_does_not_mutate_the_config():
    cfg = {**FLOOR_FULL, **T8K_HI}
    before = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    verify_gsd(2017.0, THERMAL, cfg)
    assert cfg == before
