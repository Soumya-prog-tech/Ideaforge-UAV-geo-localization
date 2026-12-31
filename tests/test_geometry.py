"""Synthetic tests pinning the conventions in docs/GEOMETRY.md. No dataset needed."""

import cv2
import numpy as np
import pytest
from rasterio import Affine

from geoloc.geometry.camera import focal_from_hfov, footprint, gsd, intrinsics_from_hfov
from geoloc.geometry.crs import latlon_to_utm, pixel_to_utm, utm_epsg, utm_to_latlon, utm_to_pixel
from geoloc.geometry.homography import (apply_homography, decompose_homography,
                                        ground_to_image_homography, image_centre_ground_point,
                                        image_to_ground_homography, normalisation_homography,
                                        to_cv2)
from geoloc.geometry.pose import nadir_rotation, rotation_world_to_camera

W, H = 600, 400
C = np.array([500123.4, 3400567.8, 500.0])  # UTM E, N, AGL: realistic magnitudes
K = intrinsics_from_hfov(52.5, W, H)


# ---- crs ----------------------------------------------------------------------------------

def test_utm_epsg():
    assert utm_epsg(120.1, 30.9) == 32651
    assert utm_epsg(101.0, 38.8) == 32647
    assert utm_epsg(-70.0, -33.0) == 32719


@pytest.mark.parametrize("lat, lon", [(30.92, 120.14), (38.8, 101.05), (-33.4, -70.6), (0.1, 6.2)])
def test_latlon_utm_round_trip_below_1mm(lat, lon):
    rng = np.random.default_rng(0)
    la, lo = lat + rng.uniform(-0.1, 0.1, 50), lon + rng.uniform(-0.1, 0.1, 50)
    e, n, epsg = latlon_to_utm(la, lo)
    assert epsg == utm_epsg(lon, lat)
    la2, lo2 = utm_to_latlon(e, n, epsg)
    err_m = np.hypot((la2 - la) * 111e3, (lo2 - lo) * 111e3 * np.cos(np.radians(la)))
    assert err_m.max() < 1e-3


def test_fixed_epsg_is_respected():
    e, n, epsg = latlon_to_utm(30.9, 120.1, epsg=32650)  # force the neighbouring zone
    assert epsg == 32650 and e > 750_000  # ~297 km east of zone 50's meridian (117E)


def test_utm_pixel_round_trip():
    tf = Affine(0.3, 0.0, 500_000.0, 0.0, -0.3, 3_400_000.0)
    x, y = np.array([0.0, 10.5, 1234.25]), np.array([0.0, 7.75, 999.0])
    e, n = pixel_to_utm(x, y, tf)
    assert np.allclose([e[1], n[1]], [500_000 + 10.5 * 0.3, 3_400_000 - 7.75 * 0.3])
    x2, y2 = utm_to_pixel(e, n, tf)
    assert np.allclose(x2, x, atol=1e-6) and np.allclose(y2, y, atol=1e-6)


# ---- camera -------------------------------------------------------------------------------

def test_gsd_and_footprint():
    Kd = intrinsics_from_hfov(52.5, 3976, 2652)
    assert np.isclose(Kd[0, 0], focal_from_hfov(52.5, 3976))
    assert np.isclose(gsd(500.0, Kd), 500.0 / Kd[0, 0])
    w, h = footprint(500.0, Kd, 3976, 2652)
    assert abs(w - 493.0) < 1.0              # 2 * 500 * tan(26.25 deg) = 493.1 m
    assert np.isclose(h, w * 2652 / 3976)


# ---- pose ---------------------------------------------------------------------------------

def _image_top_world(R):
    return -R[1]  # -y_cam in world coordinates


def test_rotation_is_proper():
    for R in (nadir_rotation(37.0), rotation_world_to_camera(-120.0, 7.0, -4.0)):
        assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)


@pytest.mark.parametrize("heading, top, right", [(0, (0, 1, 0), (1, 0, 0)),     # north / east
                                                 (90, (1, 0, 0), (0, -1, 0)),   # east / south
                                                 (180, (0, -1, 0), (-1, 0, 0))])
def test_nadir_heading_image_top(heading, top, right):
    R = nadir_rotation(heading)
    assert np.allclose(_image_top_world(R), top, atol=1e-12)
    assert np.allclose(R[0], right, atol=1e-12)          # image right (not mirrored)
    assert np.allclose(R[2], (0, 0, -1))                 # looking straight down


def test_heading_0_projects_north_up_east_right():
    Hig = ground_to_image_homography(K, nadir_rotation(0.0), C)
    cx, cy = apply_homography(Hig, [C[:2]])[0]
    north = apply_homography(Hig, [C[:2] + (0, 50)])[0]
    east = apply_homography(Hig, [C[:2] + (50, 0)])[0]
    assert np.allclose((cx, cy), (W / 2, H / 2))
    assert north[1] < cy and np.isclose(north[0], cx)    # north is up in the image
    assert east[0] > cx and np.isclose(east[1], cy)      # east is right


def test_pitch_roll_signs():
    # pitch > 0: centre ground point moves ahead (along heading); roll > 0: to the image right
    heading = 90.0  # ahead = east, right = south
    ahead = image_centre_ground_point(K, rotation_world_to_camera(heading, 5, 0), C, W, H) - C[:2]
    right = image_centre_ground_point(K, rotation_world_to_camera(heading, 0, 5), C, W, H) - C[:2]
    d = C[2] * np.tan(np.radians(5))
    assert np.allclose(ahead, (d, 0), atol=1e-6)
    assert np.allclose(right, (0, -d), atol=1e-6)


# ---- homography ---------------------------------------------------------------------------

@pytest.mark.parametrize("heading, pitch, roll", [(0, 0, 0), (37, 0, 0), (-150, 6, -4)])
def test_homography_round_trip_below_1e6_m(heading, pitch, roll):
    R = rotation_world_to_camera(heading, pitch, roll)
    Hig, Hgi = ground_to_image_homography(K, R, C), image_to_ground_homography(K, R, C)
    rng = np.random.default_rng(1)
    g = C[:2] + rng.uniform(-200, 200, (100, 2))
    px = apply_homography(Hig, g)
    # H agrees with direct pinhole projection of (E, N, 0)
    X = np.c_[g, np.zeros(len(g))]
    q = (K @ R @ (X - C).T).T
    assert np.allclose(px, q[:, :2] / q[:, 2:], atol=1e-8)
    assert np.abs(apply_homography(Hgi, px) - g).max() < 1e-6


def test_image_centre_ground_point_nadir_is_below_camera():
    assert np.allclose(image_centre_ground_point(K, nadir_rotation(63.0), C, W, H), C[:2])


def _render(R, landmarks, sigma_m=4.0):
    """Synthetic camera image: Gaussian spots at ground landmarks, sampled at pixel centres."""
    Hgi = image_to_ground_homography(K, R, C)
    yy, xx = np.mgrid[0:H, 0:W]
    g = apply_homography(Hgi, np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5])
    img = np.zeros(len(g))
    for p in landmarks:
        img += np.exp(-np.sum((g - p) ** 2, axis=1) / (2 * sigma_m**2))
    return (img.reshape(H, W) * 200).astype(np.float32)


def _centroid(img, x, y, r):
    """Intensity centroid in a window around (x, y), in corner-origin pixel coordinates."""
    x0, y0 = int(x) - r, int(y) - r
    win = img[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1]
    yy, xx = np.mgrid[y0:y0 + win.shape[0], x0:x0 + win.shape[1]]
    return (np.sum(win * (xx + 0.5)) / win.sum(), np.sum(win * (yy + 0.5)) / win.sum())


@pytest.mark.parametrize("heading, pitch, roll", [(37.0, 0.0, 0.0), (-110.0, 0.0, 0.0),
                                                  (200.0, 4.0, -3.0)])
def test_normalisation_recovers_north_up_pattern(heading, pitch, roll):
    R = rotation_world_to_camera(heading, pitch, roll)
    centre = image_centre_ground_point(K, R, C, W, H)
    offsets = np.array([(0, 0), (60, 0), (0, 80), (-70, -40), (45, -90), (-100, 60)])
    landmarks = centre + offsets
    out_gsd = 1.25
    nv = normalisation_homography(K, R, C, W, H, gsd_m=out_gsd)

    assert np.allclose(nv.centre_en, centre)
    assert nv.centre_px == (nv.size[0] / 2, nv.size[1] / 2)
    out = cv2.warpPerspective(_render(R, landmarks), to_cv2(nv.H), nv.size, flags=cv2.INTER_LINEAR)
    for (e, n), (de, dn) in zip(landmarks, offsets):
        x_exp, y_exp = utm_to_pixel(e, n, nv.transform)
        # north-up at the requested m/px, centred on the image-centre ground point
        assert np.isclose(x_exp, nv.centre_px[0] + de / out_gsd)
        assert np.isclose(y_exp, nv.centre_px[1] - dn / out_gsd)
        x, y = _centroid(out, x_exp, y_exp, r=12)
        # spec asks for < 0.5 px; we get ~0.001. 0.1 also catches a forgotten to_cv2 (0.44-1.2 px)
        assert np.hypot(x - x_exp, y - y_exp) < 0.1, (e, n, x, y, x_exp, y_exp)


def test_decompose_recovers_known_parts():
    a, s, sh, t, v = 33.0, 1.7, 0.05, (12.0, -7.0), (1e-4, -2e-4)
    rot = np.array([[np.cos(np.radians(a)), -np.sin(np.radians(a))],
                    [np.sin(np.radians(a)), np.cos(np.radians(a))]])
    M = rot @ np.array([[s, sh], [0, 0.8 * s]])
    Hm = np.block([[M, np.reshape(t, (2, 1))], [np.zeros((1, 2)), np.ones((1, 1))]]) @ \
        np.array([[1, 0, 0], [0, 1, 0], [v[0], v[1], 1]])
    p = decompose_homography(3.0 * Hm)  # overall scale of H must not matter
    assert np.isclose(p.rotation_deg, a) and np.isclose(p.scale_x, s)
    assert np.isclose(p.scale_y, 0.8 * s) and np.isclose(p.shear, sh)
    assert np.allclose(p.translation, t) and np.allclose(p.perspective, v)
    assert not p.reflection


@pytest.mark.parametrize("heading", [0.0, 37.0, -120.0])
def test_decompose_normalisation_gives_heading_and_gsd_ratio(heading):
    nv = normalisation_homography(K, nadir_rotation(heading), C, W, H, gsd_m=1.0)
    p = decompose_homography(nv.H)
    assert np.isclose(p.rotation_deg, heading)
    assert np.isclose(p.scale_x, gsd(C[2], K) / 1.0) and np.isclose(p.scale_y, p.scale_x)
    assert abs(p.shear) < 1e-9 and np.allclose(p.perspective, 0, atol=1e-12)
