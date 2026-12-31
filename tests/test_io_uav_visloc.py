"""Unit tests for the DEM helper and the UAV-VisLoc loader (synthetic data, no dataset needed)."""

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from geoloc.io.dem import DEM, _bilinear, tile_name
from geoloc.io.uav_visloc import build_meta, footprint, texture_tags


def test_tile_name():
    assert tile_name(30, 120) == "Copernicus_DSM_COG_10_N30_00_E120_00_DEM"
    assert tile_name(-1, -5) == "Copernicus_DSM_COG_10_S01_00_W005_00_DEM"


def test_bilinear_on_a_plane():
    # arr[r, c] = 2r + 3c: bilinear interpolation must be exact on a plane
    r, c = np.mgrid[0:5, 0:5]
    arr = (2 * r + 3 * c).astype(np.float32)
    assert np.allclose(_bilinear(arr, np.array([1.5, 3.25]), np.array([2.5, 0.75])),
                       [2 * 1.5 + 3 * 2.5, 2 * 3.25 + 3 * 0.75])
    assert np.isclose(_bilinear(arr, np.array([-3.0]), np.array([9.0]))[0], 3 * 4)  # clamped


def _write_tile(tmp_path, lat_sw, lon_sw, n=11, value_fn=None):
    """Synthetic 1° tile whose elevation is value_fn(lat, lon) at pixel centres."""
    px = 1.0 / n
    tf = from_origin(lon_sw, lat_sw + 1, px, px)
    rows, cols = np.mgrid[0:n, 0:n]
    lat = lat_sw + 1 - (rows + 0.5) * px
    lon = lon_sw + (cols + 0.5) * px
    arr = value_fn(lat, lon).astype(np.float32)
    with rasterio.open(tmp_path / f"{tile_name(lat_sw, lon_sw)}.tif", "w", driver="GTiff",
                       height=n, width=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=tf) as dst:
        dst.write(arr, 1)


def test_dem_elevation_is_bilinear_and_nan_outside(tmp_path):
    plane = lambda lat, lon: 100 * (lat - 30) + 50 * (lon - 120)
    _write_tile(tmp_path, 30, 120, value_fn=plane)
    dem = DEM(tmp_path)
    lat, lon = np.array([30.5, 30.31]), np.array([120.5, 120.77])
    assert np.allclose(dem.elevation(lat, lon), plane(lat, lon), atol=1e-4)
    assert np.isnan(dem.elevation(10.0, 10.0))  # no tile -> NaN


def test_footprint():
    cam = {"hfov_deg": 90.0, "width_px": 400, "height_px": 300}
    w, h, gsd = footprint(np.array([100.0]), cam)
    assert np.allclose([w[0], h[0], gsd[0]], [200.0, 150.0, 0.5])  # 2*100*tan(45°) = 200
    assert np.isnan(footprint(np.array([100.0]), {**cam, "hfov_deg": None})[0]).all()


def test_texture_tags_quantiles():
    tags, lo, hi = texture_tags(pd.Series(np.arange(9.0)), 1 / 3, 2 / 3)
    assert list(tags) == ["low"] * 3 + ["medium"] * 3 + ["high"] * 3


def test_build_meta_rules(tmp_path):
    """Drops a site and on-ground frames, flags climb frames, logs every decision."""
    root = tmp_path / "ds"
    _write_tile(tmp_path, 30, 120, value_fn=lambda lat, lon: np.full_like(lat, 10.0))
    for site, heights in {"01": [510, 510, 60, 300], "02": [510]}.items():
        (root / site).mkdir(parents=True)
        n = len(heights)
        pd.DataFrame({"num": range(n), "filename": [f"{site}_{i:04d}.JPG" for i in range(n)],
                      "date": "x", "lat": 30.5, "lon": 120.5, "height": heights,
                      "Omega": 0.0, "Kappa": 0.0, "Phi1": 10.0, "Phi2": 12.0}
                     ).to_csv(root / site / f"{site}.csv", index=False)
        with rasterio.open(root / site / f"satellite{site}.tif", "w", driver="GTiff", height=2,
                           width=2, count=1, dtype="uint8", crs="EPSG:4326",
                           transform=from_origin(120.4, 30.6, 0.1, 0.1)) as dst:
            dst.write(np.zeros((1, 2, 2), np.uint8))
    cameras = {"A": {"width_px": 4000, "height_px": 3000, "hfov_deg": 90.0, "calibrated": True,
                     "sites": ["01", "02"]}}
    splits = {"dropped_sites": ["02"], "region_groups": {"g1": ["01"], "g2": ["02"]},
              "test_groups": ["g1"]}
    meta, log = build_meta(root, DEM(tmp_path), cameras, splits,
                           {"min_agl_m": 100, "cruise_tol_m": 50})

    assert list(meta.filename) == ["01_0000.JPG", "01_0001.JPG", "01_0003.JPG"]
    assert np.allclose(meta.agl, [500, 500, 290])
    assert list(meta["flags"]) == ["", "", "climb"]
    assert (meta.split == "test").all() and (meta.region_group == "g1").all()
    reasons = set(zip(log.filename, log.reason))
    assert ("02_0000.JPG", "site dropped") in reasons
    assert ("01_0002.JPG", "agl < 100 m") in reasons
    assert ("01_0003.JPG", "climb") in reasons
