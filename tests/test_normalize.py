"""Step-1 normalisation on a synthetic camera image rendered from a known ground pattern."""

import cv2
import numpy as np
import pandas as pd
import pytest

from geoloc.eval.alignment import best_shift_ncc, gradient_magnitude, inscribed_square
from geoloc.geometry.camera import intrinsics_from_config
from geoloc.geometry.crs import pixel_to_utm, utm_to_latlon, utm_to_pixel
from geoloc.geometry.homography import apply_homography, image_to_ground_homography
from geoloc.geometry.pose import nadir_rotation
from geoloc.normalize import normalize_image

CAM = {"width_px": 1200, "height_px": 800, "hfov_deg": 52.5, "calibrated": True}
EPSG = 32650
C = np.array([400123.4, 3300567.8, 300.0])        # camera above the image centre; AGL 300 m
OFFSETS = np.array([(0, 0), (40, 0), (0, 50), (-60, -30), (35, -45), (-50, 40)])  # metres
SIGMA_M = 3.0


def _ground(e, n, landmarks):
    """The known ground pattern: Gaussian spots (sigma 3 m) at the landmarks."""
    v = np.zeros_like(e)
    for le, ln in landmarks:
        v += np.exp(-((e - le) ** 2 + (n - ln) ** 2) / (2 * SIGMA_M**2))
    return v


def _render(heading, landmarks, scale=1.0):
    """Camera image (at `scale` x native size) of the pattern, sampled at pixel centres."""
    K = intrinsics_from_config(CAM)
    w, h = round(CAM["width_px"] * scale), round(CAM["height_px"] * scale)
    K = np.diag([w / CAM["width_px"], h / CAM["height_px"], 1.0]) @ K
    Hgi = image_to_ground_homography(K, nadir_rotation(heading), C)
    yy, xx = np.mgrid[0:h, 0:w]
    g = apply_homography(Hgi, np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5])
    img = _ground(g[:, 0], g[:, 1], landmarks).reshape(h, w)
    return (np.clip(img, 0, 1) * 250).astype(np.uint8)


def _meta(heading):
    lat, lon = utm_to_latlon(C[0], C[1], EPSG)
    return pd.Series({"lat": float(lat), "lon": float(lon), "agl": C[2], "phi1": heading})


def _centroid(img, x, y, r):
    x0, y0 = int(x) - r, int(y) - r
    win = img[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1].astype(float)
    yy, xx = np.mgrid[y0:y0 + win.shape[0], x0:x0 + win.shape[1]]
    return np.sum(win * (xx + 0.5)) / win.sum(), np.sum(win * (yy + 0.5)) / win.sum()


@pytest.mark.parametrize("heading, gsd, scale", [
    (37.0, 0.6, 1.0),     # INTER_AREA pre-downscale path (native GSD ~0.25 m)
    (-120.0, 1.2, 1.0),   # stronger pre-downscale
    (210.0, 0.2, 1.0),    # output finer than native: no pre-downscale
    (37.0, 0.6, 0.5),     # image decoded at half size: K must be rescaled
])
def test_normalisation_recovers_ground_patch(heading, gsd, scale):
    landmarks = C[:2] + OFFSETS
    nv = normalize_image(_render(heading, landmarks, scale), _meta(heading), CAM, gsd, EPSG)
    native = C[2] / intrinsics_from_config(CAM)[0, 0] / scale
    assert nv.pre_scale == pytest.approx(min(1.0, native / gsd))

    # image-centre point lands at centre_px; north up; requested GSD
    assert np.allclose(utm_to_pixel(C[0], C[1], nv.transform), nv.centre_px)
    assert nv.transform.a == pytest.approx(gsd) and nv.transform.e == pytest.approx(-gsd)

    # each landmark appears where the transform says it should (within 0.5 px)
    r = max(3, int(round(3 * SIGMA_M / gsd)))
    for (de, dn), (le, ln) in zip(OFFSETS, landmarks):
        x, y = utm_to_pixel(le, ln, nv.transform)
        assert np.isclose(x, nv.centre_px[0] + de / gsd) and np.isclose(y, nv.centre_px[1] - dn / gsd)
        cx, cy = _centroid(nv.image, x, y, r)
        assert np.hypot(cx - x, cy - y) < 0.5, (de, dn, cx - x, cy - y)

    # whole patch: compare with the pattern rendered directly on the output grid
    h, w = nv.valid.shape
    yy, xx = np.mgrid[0:h, 0:w]
    e, n = pixel_to_utm(xx + 0.5, yy + 0.5, nv.transform)
    truth = np.clip(_ground(e, n, landmarks), 0, 1) * 250
    a, b = nv.image[nv.valid].astype(float), truth[nv.valid]
    assert np.corrcoef(a, b)[0, 1] > 0.97


def test_valid_mask_is_the_rotated_footprint():
    nv = normalize_image(_render(45.0, C[:2] + OFFSETS), _meta(45.0), CAM, 0.6, EPSG)
    K = intrinsics_from_config(CAM)
    w_m, h_m = C[2] * CAM["width_px"] / K[0, 0], C[2] * CAM["height_px"] / K[0, 0]
    assert nv.valid.sum() * 0.36 == pytest.approx(w_m * h_m, rel=0.02)
    assert not nv.valid[0, 0] and nv.valid[int(nv.centre_px[1]), int(nv.centre_px[0])]


def test_best_shift_finds_known_offset():
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.random((400, 400)).astype(np.float32), (0, 0), 2)
    m, dx, dy = 30, 7, -11
    # UAV grid = map grid without the margin, content shifted by (dx, dy)
    uav = big[m + dy:m + dy + 340, m + dx:m + dx + 340]
    valid = np.ones_like(uav, bool)
    ncc, sx, sy = best_shift_ncc(uav, valid, (170, 170), big, m)
    assert (sx, sy) == (dx, dy) and ncc > 0.99
    assert inscribed_square(valid, (170, 170)) == 170
    assert gradient_magnitude(np.zeros((10, 10), np.uint8)).max() == 0


# ---- tilted camera: rectified, centred on the point below the camera --------------------------

def _render_tilted(heading, pitch, roll, landmarks):
    from geoloc.geometry.pose import rotation_world_to_camera
    K = intrinsics_from_config(CAM)
    Hgi = image_to_ground_homography(K, rotation_world_to_camera(heading, pitch, roll), C)
    yy, xx = np.mgrid[0:CAM["height_px"], 0:CAM["width_px"]]
    g = apply_homography(Hgi, np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5])
    img = _ground(g[:, 0], g[:, 1], landmarks).reshape(CAM["height_px"], CAM["width_px"])
    return (np.clip(img, 0, 1) * 250).astype(np.uint8)


@pytest.mark.parametrize("heading, pitch, roll", [(37.0, 8.0, 0.0), (-120.0, -6.0, 5.0), (200.0, 0.0, -7.0)])
def test_tilted_photo_is_rectified_and_centred_on_the_point_below_the_camera(heading, pitch, roll):
    from geoloc.geometry.homography import image_centre_ground_point
    from geoloc.geometry.pose import rotation_world_to_camera
    K = intrinsics_from_config(CAM)
    R = rotation_world_to_camera(heading, pitch, roll)
    look = np.asarray(image_centre_ground_point(K, R, C, CAM["width_px"], CAM["height_px"]))
    assert np.hypot(*(look - C[:2])) == pytest.approx(C[2] * np.tan(np.radians(np.hypot(pitch, roll))), rel=0.05)
    landmarks = look + OFFSETS
    row = _meta(heading)
    row["tilt_pitch_deg"], row["tilt_roll_deg"] = pitch, roll          # read from the meta row
    gsd = 0.6
    nv = normalize_image(_render_tilted(heading, pitch, roll, landmarks), row, CAM, gsd, EPSG)
    assert np.allclose((nv.transform * nv.centre_px), C[:2], atol=1e-6)    # the centre is the camera's ground point
    lx, ly = utm_to_pixel(look[0], look[1], nv.transform)                   # the look point is off-centre by the tilt shift
    assert np.hypot(lx - nv.centre_px[0], ly - nv.centre_px[1]) * gsd == pytest.approx(np.hypot(*(look - C[:2])), rel=1e-6)
    for (e, n) in landmarks:
        x_exp, y_exp = utm_to_pixel(e, n, nv.transform)
        x, y = _centroid(nv.image, x_exp, y_exp, r=8)
        assert np.hypot(x - x_exp, y - y_exp) < 0.3, (e, n, x, y, x_exp, y_exp)


def test_row_without_tilt_is_nadir_and_nan_tilt_counts_as_zero():
    from geoloc.normalize import row_tilt
    assert row_tilt(_meta(10.0)) == (0.0, 0.0)
    r = _meta(10.0)
    r["tilt_pitch_deg"], r["tilt_roll_deg"] = np.nan, 3.0
    assert row_tilt(r) == (0.0, 3.0)
    heading, gsd = 37.0, 0.6
    img = _render(heading, C[:2] + OFFSETS)
    a = normalize_image(img, _meta(heading), CAM, gsd, EPSG)
    zero = _meta(heading)
    zero["tilt_pitch_deg"], zero["tilt_roll_deg"] = 0.0, 0.0
    b = normalize_image(img, zero, CAM, gsd, EPSG)
    assert np.array_equal(a.image, b.image) and a.centre_px == b.centre_px
