"""Orientation / alignment check on a synthetic scene (no dataset needed).

The scene is an analytic texture f(E, N) (random Gaussian blobs). The fake map returns f at its
pixel centres; the UAV photo is rendered through the real camera model (geoloc.normalize's
camera_pose + image_to_ground_homography) at a known pose, so the right variant and shift are
known exactly.
"""

import importlib.util
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from rasterio import Affine

from geoloc.eval import alignment
from geoloc.eval.alignment import CONVENTION_VARIANTS, ncc_shift_map, score_field, shift_scores
from geoloc.eval.orientation import (VARIANTS, blur_sigma_for, check_frame, check_orientation,
                                     heading_sweep_best, rank_variants, spread_rows,
                                     summarise_orientation)
from geoloc.geometry.crs import utm_to_latlon
from geoloc.geometry.homography import apply_homography, image_to_ground_homography
from geoloc.normalize import camera_pose, normalize_image
from geoloc.offline.map_store import MapWindow
from geoloc.viz.align import checker, checkerboard, panels, variant_grid

EPSG, E0, N0 = 32649, 697_000.0, 3_126_000.0
CAM = {"width_px": 320, "height_px": 240, "hfov_deg": 60.0}       # 100 m AGL -> 0.36 m/px
RNG = np.random.default_rng(3)
BLOBS = np.column_stack([RNG.uniform(-150, 150, 400), RNG.uniform(-150, 150, 400),
                         RNG.uniform(1.5, 5.0, 400), RNG.uniform(-1, 1, 400)])


def texture(e, n):
    """uint8 texture at UTM (e, n): random blobs, never 0 (no black 'nodata')."""
    e, n = np.asarray(e, float) - E0, np.asarray(n, float) - N0
    v = np.zeros(e.shape)
    for bx, by, s, a in BLOBS:
        v += a * np.exp(-((e - bx) ** 2 + (n - by) ** 2) / (2 * s * s))
    return np.clip(128 + 90 * np.tanh(v), 1, 255).astype(np.uint8)


class FakeMap:
    """PreparedMap stand-in: texture at the requested grid's pixel centres, 3 bands, all valid."""
    epsg = EPSG

    def read(self, bounds, gsd_m, resampling="bilinear"):
        left, bottom, right, top = bounds
        w, h = round((right - left) / gsd_m), round((top - bottom) / gsd_m)
        ee, nn = np.meshgrid(left + (np.arange(w) + 0.5) * gsd_m,
                             top - (np.arange(h) + 0.5) * gsd_m)
        g = texture(ee, nn)
        return MapWindow(np.stack([g, g, g]), Affine(gsd_m, 0, left, 0, -gsd_m, top),
                         np.ones((h, w), bool), gsd_m, EPSG, -1)


def meta_row(e, n, phi1, agl=100.0, **extra):
    lat, lon = utm_to_latlon(e, n, EPSG)
    return pd.Series({"lat": float(lat), "lon": float(lon), "agl": agl, "phi1": phi1,
                      "phi2": phi1, **extra})


def render(e, n, heading, agl=100.0):
    """The photo a nadir camera at (e, n, agl) with this heading sees: (H, W, 3) uint8."""
    K, R, C = camera_pose(meta_row(e, n, heading, agl), CAM, EPSG)
    H = image_to_ground_homography(K, R, C)
    w, h = CAM["width_px"], CAM["height_px"]
    xx, yy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    en = apply_homography(H, np.column_stack([xx.ravel(), yy.ravel()]))
    g = texture(en[:, 0], en[:, 1]).reshape(h, w)
    return np.ascontiguousarray(np.stack([g, g, g], -1))


TRUE_E, TRUE_N, HEADING = E0 + 10.0, N0 - 20.0, 30.0
PHOTO = render(TRUE_E, TRUE_N, HEADING)


def best(rows, kind):
    r = [x for x in rows if x["kind"] == kind and np.isfinite(x["peak"])]
    return max(r, key=lambda x: x["peak"])


@pytest.mark.parametrize("case", ["rot0", "rot180", "flip_rot0", "rot90"])
def test_check_frame_recovers_variant_and_shift(case):
    """The meta pose is off by (+6 m E, -4.2 m N) and, for rot180 / rot90 / flip_rot0, its
    heading or the image is wrong in that variant's way: the variant that undoes it must win and
    the shift (truth - meta) must come out within 1 px (0.6 m)."""
    image, phi1 = PHOTO, HEADING
    if case == "rot180":
        phi1 = HEADING - 180.0
    elif case == "rot90":
        phi1 = HEADING - 90.0
    elif case == "flip_rot0":
        image = np.ascontiguousarray(PHOTO[:, ::-1])
    row = meta_row(TRUE_E + 6.0, TRUE_N - 4.2, phi1)
    rows, vis = check_frame(image, row, CAM, FakeMap(), 0.6, 12.0, keep_visuals=True)
    assert len(rows) == 16 and vis["variant"] == "rot0"
    for kind in ("grad_mag", "orient2"):
        b = best(rows, kind)
        assert b["variant"] == case, (kind, b)
        assert b["shift_e_m"] == pytest.approx(-6.0, abs=0.6)
        assert b["shift_n_m"] == pytest.approx(4.2, abs=0.6)
        assert not b["at_margin"]


def test_orient2_is_contrast_flip_invariant():
    ee, nn = np.meshgrid(E0 + (np.arange(240) + 0.5) * 0.6, N0 - (np.arange(240) + 0.5) * 0.6)
    mp = texture(ee, nn).astype(np.uint8)
    m, valid = 20, np.ones((200, 200), bool)
    uav = mp[m:m + 200, m:m + 200]
    map_f = score_field(mp, np.ones(mp.shape, bool), "orient2")
    r1, _ = shift_scores(score_field(uav, valid, "orient2"), valid, (100, 100), map_f, m, "orient2")
    r2, _ = shift_scores(score_field(255 - uav, valid, "orient2"), valid, (100, 100), map_f, m,
                         "orient2")
    assert np.max(np.abs(r1 - r2)) < 1e-6
    # peak at zero shift; < 1 only because the crop's own gradients differ at its border
    assert np.unravel_index(np.argmax(r1), r1.shape) == (m, m) and r1.max() > 0.95
    rg, _ = ncc_shift_map(score_field(255 - uav, valid), valid, (100, 100),
                          score_field(mp, np.ones(mp.shape, bool)), m)
    assert np.unravel_index(np.argmax(rg), rg.shape) == (m, m)         # grad_mag: also unsigned


def test_check_orientation_table_guard_and_agl_column():
    meta = pd.DataFrame([{**meta_row(TRUE_E, TRUE_N, HEADING).to_dict(), "filename": "a.jpg",
                          "split": "dev", "day_night": "day", "area": "city2",
                          "agl_laser": 100.0, "agl_dsm": 100.0}])
    load, cam, mp = (lambda r: PHOTO), (lambda r: CAM), (lambda r: FakeMap())
    with pytest.raises(ValueError):
        check_orientation(meta.assign(split="test"), load, cam, mp, 0.6, 12.0)
    res = check_orientation(meta, load, cam, mp, 0.6, 12.0, agl_column="agl_laser",
                            blur_for=lambda r: (1.5, 1.5))
    assert len(res) == 16 and set(res.variant) == set(VARIANTS)
    assert (res.agl_column == "agl_laser").all() and (res.blur_uav == 1.5).all()
    assert set(res[res.is_best].variant) == {"rot0"} and (res.winner == "rot0").all()
    assert (res.groupby("kind").margin.first() > 0).all()
    s = summarise_orientation(res)
    assert s["n_frames"] == 1 and s["win_rate"] == {"grad_mag": 1.0, "orient2": 1.0}
    assert s["variant_share"].loc["rot0"].tolist() == [1.0, 1.0]
    assert set(s["win_rate_by"]) == {"day_night", "area_type"}
    assert s["win_rate_by"]["area_type"].loc["city"].tolist() == [1.0, 1.0]
    assert (s["shift"][["e_p90", "n_p90"]] <= 0.6).all().all() and s["at_margin"]["orient2"] == 0
    fig, ax = plt.subplots()
    variant_grid(res, ax=ax)
    assert len(ax.patches) == 16
    plt.close(fig)


def test_rank_variants_margin_and_nan():
    df = pd.DataFrame({"name": ["a"] * 3 + ["b"] * 2, "kind": ["k"] * 5,
                       "variant": ["rot0", "rot90", "rot180", "rot0", "rot90"],
                       "peak": [0.5, 0.7, 0.1, np.nan, np.nan]})
    r = rank_variants(df)
    assert r.winner.tolist()[:3] == ["rot90"] * 3 and r.margin.iloc[0] == pytest.approx(0.2)
    assert pd.isna(r.winner.iloc[3]) and not r.is_best.iloc[3:].any()


def test_blur_sigma_for():
    cfg = {"EO": [1.0, 1.0], "IR": [1.5, 1.5], "IR_night": [2.0, 2.0]}
    assert blur_sigma_for({}, cfg) == (1.0, 1.0)                                  # VisLoc rows
    assert blur_sigma_for({"modality": "EO", "day_night": "night"}, cfg) == (1.0, 1.0)
    assert blur_sigma_for({"modality": "IR", "day_night": "day"}, cfg) == (1.5, 1.5)
    assert blur_sigma_for(pd.Series({"modality": "IR", "day_night": "night"}), cfg) == (2.0, 2.0)
    assert blur_sigma_for({"modality": "IR", "day_night": "night"},
                          {"EO": [1, 1], "IR": [3, 3]}) == (3.0, 3.0)            # no IR_night
    assert blur_sigma_for({"modality": np.nan}, cfg) == (1.0, 1.0)


def test_spread_rows():
    df = pd.DataFrame({"g": list("aaaaabbb"), "i": range(8)})
    assert spread_rows(df, 3).i.tolist() == [0, 4, 7]
    assert spread_rows(df, 2, by="g").i.tolist() == [0, 4, 5, 7]
    assert spread_rows(df, 10, by="g").i.tolist() == list(range(8))           # small groups: all


# ---- the UAV-VisLoc path (scripts/check_normalisation.py) is unchanged ----------------------

def _old_gradient_magnitude(img, blur_sigma_px=1.0):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g = cv2.GaussianBlur(g, (0, 0), blur_sigma_px)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3),
                    cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))


def _old_align(nv, pm, margin_m):
    """align_with_map as it was before geoloc.eval.orientation (copied)."""
    gsd = nv.gsd_m
    m = round(margin_m / gsd)
    tf, (h, w) = nv.transform, nv.valid.shape
    left, top = tf.c - m * gsd, tf.f + m * gsd
    win = pm.read((left, top - (h + 2 * m) * gsd, left + (w + 2 * m) * gsd, top), gsd_m=gsd)
    map_rgb = np.transpose(win.data, (1, 2, 0))
    r, _ = ncc_shift_map(_old_gradient_magnitude(nv.image) * nv.valid, nv.valid, nv.centre_px,
                         _old_gradient_magnitude(map_rgb) * win.valid, m)
    if r is None:
        return map_rgb[m:m + h, m:m + w], win.valid[m:m + h, m:m + w], (float("nan"), 0, 0)
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    return map_rgb[m:m + h, m:m + w], win.valid[m:m + h, m:m + w], \
        (float(r[iy, ix]), int(ix - m), int(iy - m))


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_normalisation.py"
    spec = importlib.util.spec_from_file_location("check_normalisation", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_visloc_script_path_unchanged():
    script, gsd, margin = _script(), 0.6, 12.0
    r = meta_row(TRUE_E + 3.0, TRUE_N + 1.8, HEADING, filename="x.JPG", texture_tag="high")
    pm = FakeMap()
    # the old score loop (copied from the script before the refactor)
    old = {}
    for var, (fh, flip) in CONVENTION_VARIANTS.items():
        rv = r.copy()
        rv["phi1"] = fh(r.phi1)
        im = np.ascontiguousarray(PHOTO[:, ::-1]) if flip else PHOTO
        nv = normalize_image(im, rv, CAM, gsd, pm.epsg)
        map_rgb, map_valid, (ncc, dx, dy) = _old_align(nv, pm, margin)
        old[f"ncc_{var}"] = ncc
        if var == "correct":
            old.update(shift_e_m=dx * gsd, shift_n_m=-dy * gsd, shift_m=np.hypot(dx, dy) * gsd,
                       at_margin=max(abs(dx), abs(dy)) >= round(margin / gsd))
            uav, both = nv.image.copy(), nv.valid & map_valid
            blend = np.where(both[..., None], (0.5 * uav + 0.5 * map_rgb).astype(np.uint8), 0)
            old_panels = np.hstack([uav, map_rgb, blend])
            old_chk = checkerboard(map_rgb, uav, max(4, round(30.0 / gsd)))
            old_chk[~both] = 0
    new, vis = script.score_image(PHOTO, r, CAM, gsd, pm, margin)
    assert list(new) == list(old)                                       # same CSV column order
    assert new == pytest.approx(old) and new["at_margin"] == old["at_margin"]
    assert np.array_equal(panels(vis["nv"], vis["map_rgb"], vis["map_valid"]), old_panels)
    assert np.array_equal(checker(vis, 30.0), old_chk)
    # heading sweep: the old function (copied) vs heading_sweep_best
    small = cv2.resize(PHOTO, (PHOTO.shape[1] // 4, PHOTO.shape[0] // 4),
                       interpolation=cv2.INTER_AREA)
    best_old = (-np.inf, 0.0, 0, 0)
    for p in alignment.heading_sweep_curve(small, r, CAM, gsd, pm, margin,
                                           np.arange(-4, 4 + 1e-9, 2.0)):
        if np.isfinite(p["ncc"]) and p["ncc"] > best_old[0]:
            best_old = (p["ncc"], p["offset_deg"], p["dx"], p["dy"])
    hs = heading_sweep_best(PHOTO, r, CAM, pm, gsd, margin, 4.0)
    assert (hs["sweep_offset_deg"], hs["sweep_ncc"]) == (best_old[1], best_old[0])
    assert hs["leg"] == f"{int(round(r.phi2 / 90.0)) * 90 % 360:03d}"
    # image picking
    meta = pd.DataFrame({"site": ["01"] * 7, "filename": [f"{i}.JPG" for i in range(7)],
                         "texture_tag": ["low", "high"] * 3 + ["medium"]})
    g = meta.sort_values("filename")
    g = g[g.texture_tag != "low"]
    old_pick = g.iloc[np.unique(np.linspace(0, len(g) - 1, 3).round().astype(int))]
    assert script.pick_images(meta, "01", 3, False).equals(old_pick)
