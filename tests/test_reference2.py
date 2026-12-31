"""Unit tests for geoloc.io.reference2 and geoloc.viz.reference2 (synthetic rasters, no dataset needed)."""

import matplotlib

matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from geoloc.io import reference2 as r2
from geoloc.viz import reference2 as v

E0, N0, PX = 300_000.0, 2_100_000.0, 0.5


def _tif(path, w=640, h=512, count=1, fn=None):
    yy, xx = np.mgrid[:h, :w]
    a = (fn(xx, yy) if fn else (xx + 2 * yy) % 1500 + 1).astype(np.uint16)
    a[:, :64] = 0                                                        # a nodata strip
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=count, dtype="uint16", crs="EPSG:32643",
                       transform=from_origin(E0, N0, PX, PX), nodata=0, tiled=True, blockxsize=256, blockysize=256) as dst:
        for b in range(count):
            dst.write(a, b + 1)
    return path


def test_parse_meta_txt(tmp_path):
    f = tmp_path / "m.txt"
    f.write_text("SatID=CARTOSAT-3\nNoScans=78339\nSunElevationAtCenter=39.7\nMeanElevation=-41\nBlank\n")
    m = r2.parse_meta_txt(f)
    assert m == {"SatID": "CARTOSAT-3", "NoScans": 78339, "SunElevationAtCenter": 39.7, "MeanElevation": -41}


def test_raster_info_and_scan(tmp_path):
    path = _tif(tmp_path / "a.tif")
    info = r2.raster_info(path)
    assert info["epsg"] == 32643 and info["pixel_m"] == (PX, PX) and info["block"] == (256, 256) and not info["rpcs"] and info["gcps"] == 0
    hist, thumb, nod = r2.scan_map(path, factor=16, strip_rows=64)
    assert nod == 64 * 512 and hist.sum() == 640 * 512
    assert thumb.shape == (32, 40) and (thumb[:, :4] == 0).all() and (thumb[:, 4:] > 0).all()      # 64 px of nodata = 4 decimated columns
    st = r2.histogram_stats(hist)
    assert st["min"] >= 1 and st["max"] <= 1500 and st["bits_needed"] == 11 and st["nodata"] == nod
    assert 1 <= st["percentiles"]["50"] <= 1500 and st["share_ge_2047"] == 0


def test_polygon_valid_share():
    valid = np.ones((100, 100), bool)
    valid[:, 50:] = False                                                 # right half invalid; cells 1 m, origin (0, 100)
    box = np.array([[10, 90], [30, 90], [30, 70], [10, 70]], float)       # inside the valid half
    assert r2.polygon_valid_share(box, valid, (0.0, 100.0), 1.0) == pytest.approx(1.0, abs=0.02)
    half = np.array([[40, 90], [60, 90], [60, 70], [40, 70]], float)      # straddles the edge
    assert r2.polygon_valid_share(half, valid, (0.0, 100.0), 1.0) == pytest.approx(0.5, abs=0.05)
    out = np.array([[200, 90], [210, 90], [210, 80], [200, 80]], float)   # outside the mask
    assert r2.polygon_valid_share(out, valid, (0.0, 100.0), 1.0) == 0.0


def test_read_window_m_values_and_boundless(tmp_path):
    path = _tif(tmp_path / "a.tif", fn=lambda x, y: 100 + x)              # value = 100 + column
    a = r2.read_window_m(path, (E0 + 100, N0 - 60, E0 + 120, N0 - 40), gsd=1.0)       # 20 x 20 m at 1 m: columns 200..240
    assert a.shape == (20, 20) and a[0, 0] == pytest.approx(100 + 200.5, abs=1.0) and a[0, -1] > a[0, 0]
    b = r2.read_window_m(path, (E0 - 20, N0 - 10, E0 + 10, N0 + 10), gsd=1.0)         # half outside the file, left of the nodata strip
    assert (b == 0).all()                                                  # columns 0..63 are nodata, the rest outside


def test_phase_shift_sign_and_peak():
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.normal(size=(400, 400)).astype(np.float32), (0, 0), 3)
    b = cv2.warpAffine(a, np.float32([[1, 0, 3.0], [0, 1, 2.0]]), (400, 400), flags=cv2.INTER_CUBIC)   # content 3 px east, 2 px south
    dx, dy, resp = r2.phase_shift_m(a, b, gsd=0.5)
    assert dx == pytest.approx(1.5, abs=0.1) and dy == pytest.approx(-1.0, abs=0.1) and resp > 0.3
    _, _, noise = r2.phase_shift_m(a, rng.normal(size=a.shape).astype(np.float32), gsd=0.5)
    assert noise < 0.1


def test_grid_points_and_overlap():
    pts = r2.grid_points((0, 0, 100, 60), 3, 2, 10)
    assert pts.shape == (6, 2) and pts[0].tolist() == [10, 50] and pts[-1].tolist() == [90, 10]
    assert r2.rect_overlap((0, 0, 10, 10), (5, 5, 20, 20)) == (5, 5, 10, 10)
    assert r2.rect_overlap((0, 0, 10, 10), (10, 0, 20, 10)) is None


def test_frame_view_heading_zero_is_the_centre_crop_and_90_rotates(tmp_path):
    path = _tif(tmp_path / "a.tif", w=1200, h=1200, fn=lambda x, y: 100 + (x // 4) % 200 + (y // 4) % 200 * 3)
    e, n = E0 + 300, N0 - 300
    crop, b, rot0 = r2.frame_view(path, e, n, 120.0, 80.0, 0.0, gsd=1.0)
    c = crop.shape[0] // 2
    assert rot0.shape == (80, 120)
    assert np.abs(rot0 - crop[c - 40: c + 40, c - 60: c + 60]).mean() < 2.0
    _, _, rot90 = r2.frame_view(path, e, n, 120.0, 80.0, 90.0, gsd=1.0)     # image top points east: the map's east is up in the view
    crop_i = crop[c - 60: c + 60, c - 40: c + 40]
    expect = np.rot90(crop_i, 1)                                             # east -> up
    assert np.abs(rot90 - expect[:80, :120]).mean() < 2.0


def test_stretch_and_block_mean():
    a = np.zeros((8, 8), np.uint16)
    a[2:6, 2:6] = np.arange(16).reshape(4, 4) + 100
    s = v.stretch(a)
    assert s.min() == 0 and s.max() == 1 and (s[a == 0] == 0).all()
    bm = v.block_mean(a, 4)
    assert bm.shape == (2, 2) and bm[0, 0] == pytest.approx(a[2:4, 2:4].mean() * 4 / 4, rel=0.3) and (bm > 0).all()


def test_trust_threshold_and_gradient():
    nulls = pd.DataFrame({"response": [0.02, 0.03, 0.025, 0.035]})
    thr = v.trust_threshold(nulls)
    assert thr == pytest.approx(0.0275 + 6 * nulls.response.std())
    sh = pd.DataFrame({"response": [0.01, 0.5], "e": [0.0, 1.0], "n": [0.0, 0.0], "dx_m": [0.0, 0.0], "dy_m": [0.0, 0.0]})
    assert v.reliable(sh, nulls).tolist() == [False, True]
    g = np.linspace(0, 4000, 6)
    pts = pd.DataFrame({"e": np.tile(g, 6), "n": np.repeat(g, 6)})
    pts["dx_m"] = -4 + 0.5 * (pts.e - pts.e.mean()) / 1e3                    # 0.5 m per km east
    pts["dy_m"] = 2.0
    fit = v.fit_gradient(pts)
    assert fit["dx_m"]["per_km_E"] == pytest.approx(0.5, abs=1e-6) and fit["dy_m"]["per_km_N"] == pytest.approx(0, abs=1e-6)


def test_shift_arrows_and_histogram_figures(tmp_path):
    hist = np.zeros(65536, np.int64)
    hist[300:600] = 10
    np.savez(tmp_path / "scan_1.npz", hist=hist, thumb=np.ones((4, 4), np.uint16))
    inv = {"1": {"name": "A", "stats": {"max": 599, "percentiles": {"1": 300, "50": 450}}, "bounds_utm": [0, 0, 100, 100], "pixel_m": [0.28, 0.28]}}
    res = {"inventory": inv, "old": {"bounds": [10, 10, 90, 90]}, "_out": str(tmp_path)}
    fig = v.fig_histograms(res)
    sh = pd.DataFrame({"e": [20.0, 50.0, 70.0], "n": [20.0, 50.0, 70.0], "dx_m": [-4.0, -4.2, 30.0], "dy_m": [2.5, 2.6, 1.0], "response": [0.3, 0.2, 0.03]})
    nulls = pd.DataFrame({"response": [0.02, 0.03, 0.025]})
    fig2 = v.fig_shift_arrows(res, sh, nulls)
    assert "-4.1 E" in fig2.axes[0].get_title()                              # the median of the two trusted points
    plt.close("all")
    assert fig is not None


def test_histogram_limits_stretch_and_rgb8(tmp_path):
    hist = np.zeros(65536, np.int64)
    hist[0] = 1000                                                        # nodata does not count
    hist[100:200] = 10                                                    # 1000 valid pixels, values 100..199
    lo, hi = r2.histogram_limits(hist, (2, 98))
    assert (lo, hi) == (101.0, 197.0)
    a = np.array([[0, 100, 150, 199, 1000]], np.uint16)
    s = r2.stretch_value(a, lo, hi)
    assert s.tolist() == [[0, 1, 130, 255, 255]]                          # nodata stays 0, valid pixels 1..255, clipped
    path = _tif(tmp_path / "a.tif", fn=lambda x, y: 100 + (x % 100))
    out = r2.stretch_to_rgb8(path, tmp_path / "rgb8.tif", 100.0, 199.0, window_px=256)
    with rasterio.open(out) as r, rasterio.open(path) as src:
        v = r.read()
        assert v.shape == (3, 512, 640) and v.dtype == np.uint8 and r.crs == src.crs and r.transform == src.transform
        assert (v[0] == v[1]).all() and (v[1] == v[2]).all()
        assert (v[0][:, :64] == 0).all() and v[0][:, 64:].min() >= 1      # the nodata strip stays 0
