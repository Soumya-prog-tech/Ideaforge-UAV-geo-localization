"""geoloc.io.high_altitude: bands, thumbnail lookups, overlap counts, search-disc coverage, frame table (synthetic data)."""

import cv2
import numpy as np
import pandas as pd

from geoloc.io import high_altitude as ha

BANDS = [{"name": "low", "min_m": 0, "max_m": 500}, {"name": "mid", "min_m": 500, "max_m": 1200},
         {"name": "high", "min_m": 1200, "max_m": 3000}]


def _thumb(l, t, rows, cols, step=10.0):
    return ha.Thumb(np.ones((rows, cols), np.uint16), (l, l + cols * step, t - rows * step, t), step, np.ones(65536))


def test_band_of_edges():
    assert list(ha.band_of([100, 500, 1199.9, 1200, 2017], BANDS)) == ["low", "mid", "mid", "high", "high"]


def test_valid_at_inside_outside_and_nodata():
    t = _thumb(0, 100, 10, 10)
    t.a[0, 0] = 0
    assert list(t.valid_at(np.array([5.0, 55.0, -1.0, 105.0]), np.array([95.0, 50.0, 50.0, 50.0]))) == [False, True, False, False]


def test_coverage_grid_counts_the_overlap():
    a, b = _thumb(0, 100, 10, 10), _thumb(50, 100, 10, 10)
    count, ext = ha.coverage_grid({1: a, 2: b}, 10.0)
    assert ext == (0, 150, 0, 100)
    assert (count[:, :5] == 1).all() and (count[:, 5:10] == 2).all() and (count[:, 10:] == 1).all()


def test_search_coverage_half_disc():
    t = _thumb(0, 1000, 100, 50)                          # x 0..500, y 0..1000
    frames = pd.DataFrame({"filename": ["f"], "e": [500.0], "n": [500.0], "footprint_diag_m": [0.0]})
    cov = ha.search_coverage(frames, {1: t}, [(1,)], 200.0, k=4000)
    assert abs(cov.loc["f", "1"] - 0.5) < 0.05


def test_read_frames_derived_columns(tmp_path):
    d = tmp_path / ha.FRAMES_DIR
    d.mkdir()
    cv2.imwrite(str(d / "a.png"), np.zeros((256, 320), np.uint16))
    pd.DataFrame({"filename": ["a.png"], "lat_gtruth": [27.1], "lon_gtruth": [69.0], "alt": [1000.0], "yaw": [10.0],
                  "pitch": [355.0], "roll": [3.0], "cam_fx": [200.0], "cam_fy": [200.0]}).to_csv(d / "metadata.csv", index=False)
    f = ha.read_frames(tmp_path, 32642, BANDS).iloc[0]    # lon 69 = the zone's central meridian: no convergence
    assert np.isclose(f.gsd_m, 5.0) and np.isclose(f.footprint_w_m, 1600) and np.isclose(f.footprint_h_m, 1280)
    assert np.isclose(f.heading_deg, 190.0, atol=1e-6) and np.isclose(f.pitch_w, -5.0) and f.band == "mid"
