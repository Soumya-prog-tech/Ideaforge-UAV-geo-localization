"""Unit tests for geoloc.viz.priors (synthetic maps and priors, no dataset needed)."""

import matplotlib

matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.patches import Circle, Polygon

from geoloc.eval.priors import make_priors
from geoloc.geometry.crs import latlon_to_utm
from geoloc.offline.map_store import PreparedMap
from geoloc.viz.maps import km_extent, show_frames
from geoloc.viz.priors import (clipped_disc, draw_invalid, footprint_corners, km_box,
                               map_patch, map_valid_mask, plot_area_hist, plot_dist_hist,
                               plot_frac_by, plot_prior_example, plot_seed_check, prior_diffs,
                               scatter_by, uniform_disc_pdf)
from synthetic import synthetic_meta, tiny_maps_root

_trapezoid = getattr(np, "trapezoid", None) or np.trapz      # numpy 2 renamed trapz (the image pins numpy 1.26)

EXT = (1000.0, 2000.0, 5000.0, 6000.0)          # 1 km x 1 km, map units (m)


def test_km_box():
    assert km_box((1500.0, 2000.0, 5250.0, 6000.0), EXT) == pytest.approx((0.5, 1.0, 0.25, 1.0))


def test_footprint_corners_follow_the_heading():
    c = footprint_corners(0.0, 0.0, 200.0, 100.0, 0.0)      # top = north: width along east
    assert c[:, 0].min() == pytest.approx(-100) and c[:, 1].max() == pytest.approx(50)
    c = footprint_corners(0.0, 0.0, 200.0, 100.0, 90.0)     # top = east: height along east
    assert np.ptp(c[:, 0]) == pytest.approx(100) and np.ptp(c[:, 1]) == pytest.approx(200)
    top_mid = footprint_corners(10.0, 20.0, 200.0, 100.0, 90.0)[:2].mean(0)
    assert top_mid == pytest.approx([60.0, 20.0])            # image top edge lies to the east


def test_clipped_disc_area_and_invalid_half():
    valid = np.ones((100, 100), bool)                        # 10 m cells over EXT
    full = clipped_disc(valid, EXT, 1500.0, 5500.0, 200.0)
    assert full.sum() * 100 == pytest.approx(np.pi * 200 ** 2, rel=0.03)
    valid[:, :50] = False                                    # west half has no map
    half = clipped_disc(valid, EXT, 1500.0, 5500.0, 200.0)
    assert half.sum() == pytest.approx(full.sum() / 2, rel=0.03)
    assert not clipped_disc(valid, EXT, 1500.0, 5500.0, 0.0).any()


def test_clipped_disc_matches_the_priors_search_area(tmp_path):
    """Same rule as geoloc.eval.priors: allowed area == search_area_km2."""
    root, gsd, R = tiny_maps_root(tmp_path), 2.0, 60.0
    meta = synthetic_meta().iloc[:6]                         # the frames on the tiny map
    pri = make_priors(meta, R, 7, root, gsd)
    pm = PreparedMap(root / "99", kind="gray")
    valid, mext = map_valid_mask(pm, gsd)
    assert valid.any() and not valid.all()
    for p in pri.itertuples():
        e, n, _ = latlon_to_utm(p.prior_lat, p.prior_lon, epsg=pm.epsg)
        a = clipped_disc(valid, mext, float(e), float(n), R).sum() * gsd ** 2 / 1e6
        assert a == pytest.approx(p.search_area_km2, abs=1e-12)
    img, ext = map_patch(pm, float(e), float(n), 20.0, 1.0)
    assert img.shape == (40, 40, 3) and img.dtype == np.uint8
    assert ext == pytest.approx((float(e) - 20, float(e) + 20, float(n) - 20, float(n) + 20))


def test_uniform_disc_pdf_integrates_to_one():
    r = np.linspace(-10, 5010, 200001)
    assert _trapezoid(uniform_disc_pdf(r, 5000.0), r) == pytest.approx(1.0, rel=1e-4)
    assert uniform_disc_pdf([-1.0, 5001.0], 5000.0).tolist() == [0.0, 0.0]


def test_draw_invalid_and_scatter_by():
    fig, ax = plt.subplots()
    valid = np.ones((10, 10), bool)
    valid[0, 0] = False
    h = draw_invalid(ax, valid, EXT, EXT)
    assert h.get_label() == "no map data" and len(ax.images) == 1
    assert ax.images[0].get_array()[0, 0, 3] > 0 and ax.images[0].get_array()[5, 5, 3] == 0
    meta = pd.DataFrame({"e": [1100.0, 1200.0, 1300.0], "n": [5100.0] * 3,
                         "area": ["city1", "city1", "village1"], "day_night": ["day", "night", "day"]})
    scatter_by(ax, meta, EXT, "area", marker_by="day_night")
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["city1 / day (1)", "city1 / night (1)", "village1 / day (1)"]
    plt.close(fig)


def test_plot_prior_example_draws_every_layer():
    lat, lon, epsg = 28.25, 113.05, 32649
    e, n, _ = latlon_to_utm(lat, lon, epsg=epsg)
    e, n = float(e), float(n)
    ref = (e - 8000.0, e + 8000.0, n - 8000.0, n + 8000.0)
    valid = np.ones((160, 160), bool)                        # 100 m cells
    valid[:, :80] = False
    row = pd.Series({"lat": lat, "lon": lon, "prior_lat": lat + 0.01, "prior_lon": lon,
                     "footprint_w_m": 191.0, "footprint_h_m": 153.0, "phi1": 30.0,
                     "prior_dist_m": 1108.0, "search_area_km2": 40.0, "search_area_frac": 0.51})
    fig, ax = plt.subplots()
    allowed = plot_prior_example(ax, row, (np.zeros((4, 4, 3), np.uint8), ref), ref, valid, ref,
                                 5000.0, epsg)
    assert allowed.any() and not allowed[:, :80].any()
    assert any(isinstance(p, Circle) for p in ax.patches)
    assert any(isinstance(p, Polygon) for p in ax.patches)
    assert "prior_dist_m 1108 m" in ax.get_title() and "search_area_frac 0.51" in ax.get_title()
    assert ax.get_xlim()[1] - ax.get_xlim()[0] == pytest.approx(11.0)    # the disc, 10 % margin
    plot_prior_example(ax, row, (np.zeros((4, 4, 3), np.uint8), ref), ref, valid, ref, 5000.0,
                       epsg, zoom_m=400.0)
    assert ax.get_xlim()[1] - ax.get_xlim()[0] == pytest.approx(0.8)
    plt.close(fig)


def test_statistics_plots():
    fig, axes = plt.subplots(1, 3)
    plot_dist_hist(axes[0], [100.0, 2000.0, 4000.0], 5000.0)
    assert len(axes[0].lines) == 1
    plot_area_hist(axes[1], [10.0, np.nan, 70.0], 78.5, 98.9)
    assert [l.get_xdata()[0] for l in axes[1].lines] == [78.5, 98.9]
    df = pd.DataFrame({"area": ["a", "a", "b", "b"], "search_area_frac": [0.9, 0.8, 0.2, 0.3]})
    plot_frac_by(axes[2], df)
    assert [t.get_text() for t in axes[2].get_xticklabels()] == ["b", "a"]   # by median
    plt.close(fig)


def test_prior_diffs_and_seed_check():
    a = pd.DataFrame({"prior_lat": [1.0, 2.0, 3.0], "search_area_km2": [np.nan, 1.0, 2.0]},
                     index=["x", "y", "z"])
    b = a.loc[["z", "x"]].copy()
    assert prior_diffs(a, b) == {"prior_lat": 0.0, "search_area_km2": 0.0}   # NaN == NaN
    b.loc["z", "prior_lat"] += 0.5
    fig, ax = plt.subplots()
    d = plot_seed_check(ax, a, b)
    assert d["prior_lat"] == pytest.approx(0.5) and "2 shared frames" in ax.get_title()
    plt.close(fig)


def test_show_frames_agl_column(tmp_path):
    cv2.imwrite(str(tmp_path / "f.jpg"), np.full((16, 20, 3), 128, np.uint8))
    rows = pd.DataFrame({"path": ["f.jpg"], "area": ["city2"], "day_night": ["day"],
                         "agl": [301.4], "agl_dsm": [5.0], "phi1": [12.0]})
    fig = show_frames(rows, tmp_path, ncols=2, agl_col="agl")
    assert fig.axes[0].get_title() == "city2 / day / 301 m / 12 deg"
    plt.close(fig)
    assert km_extent(EXT) == pytest.approx((0.0, 1.0, 0.0, 1.0))
