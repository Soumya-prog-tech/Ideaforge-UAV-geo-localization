"""Serve path: kit metadata row -> pipeline inputs (geoloc.serve.row), frame prep, config consistency.

The tests that need the ideaforge data read DEV frames only (split == dev in the built meta table) and skip when it is missing.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from geoloc.io.frame_prep import prepare_frame
from geoloc.serve import row as R

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/processed/ideaforge_meta.parquet"
CSV = ROOT / "data/d1/images/metadata.csv"
need_data = pytest.mark.skipif(not (META.exists() and CSV.exists()), reason="ideaforge d1 data not built")
SERVE = yaml.safe_load(open(ROOT / "configs/serve/r3.yaml"))
DS = yaml.safe_load(open(ROOT / "configs/datasets/ideaforge.yaml"))
CAM = yaml.safe_load(open(ROOT / "configs/cameras_ideaforge.yaml"))["cameras"]["IDEAFORGE_IR"]

ROW = {"filename": "a.png", "lat_sc": "17.5", "lon_sc": "78.2", "alt": "150", "yaw": "30", "pitch": "352", "roll": "3",
       "cam_fx": "200.27", "cam_fy": "200.20", "cam_cx": "158.9", "cam_cy": "131.7"}


def dev_sample(n=12):
    meta = pd.read_parquet(META)
    dev = meta[meta.split == "dev"].sort_values("filename").reset_index(drop=True)
    raw = pd.read_csv(CSV).set_index("filename")
    idx = np.linspace(0, len(dev) - 1, n).astype(int)
    return dev.iloc[idx], raw.loc[dev.iloc[idx].filename]


def test_serve_conventions_equal_the_dataset_profile():
    assert SERVE["serve"]["conventions"] == DS["conventions"]
    assert SERVE["serve"]["stretch_percentiles"] == DS["images"]["stretch_percentiles"]
    assert SERVE["coarse"]["search"]["region"] == "prior_disc"
    assert SERVE["coarse"]["cropTTA"]["enabled"] is False
    assert "confidence" not in SERVE and "dataset" not in SERVE and "paths" not in SERVE


def test_parse_row_rejects_missing_and_non_finite():
    r = R.parse_row(ROW)
    assert r["cam_k1"] == 0.0 and r["alt"] == 150.0
    with pytest.raises(KeyError):
        R.parse_row({k: v for k, v in ROW.items() if k != "yaw"})
    with pytest.raises(ValueError):
        R.parse_row({**ROW, "alt": "nan"})
    with pytest.raises(ValueError):
        R.parse_row({**ROW, "cam_fx": "0"})


def test_meta_series_never_carries_the_truth_and_wraps_angles():
    r = R.parse_row(ROW)
    m = R.meta_series(r, 32643, SERVE["serve"]["conventions"], SERVE["scoring"])
    assert np.isnan(m.lat) and np.isnan(m.lon)
    assert m.tilt_pitch_deg == pytest.approx(8.0)          # pitch 352 = -8 deg, pitch_sign -1
    assert m.tilt_roll_deg == pytest.approx(3.0)
    assert m.agl == 150.0 and m.pitch_dji == 352.0          # the raw angle is kept for the official attitude model
    assert -180 <= m.phi1 < 180 and m.sigma_m == pytest.approx(np.hypot(8, 3 * 150 / 200.235), rel=1e-6)


def test_camera_hfov_matches_the_dataset_camera_file():
    r = R.parse_row(ROW)
    r.update(cam_fx=200.2749481, cam_fy=200.2043304)
    assert R.camera_cfg(r, 320, 256)["hfov_deg"] == pytest.approx(CAM["hfov_deg"], abs=1e-4)


@need_data
def test_row_reproduces_the_meta_table_columns_on_dev_frames():
    dev, raw = dev_sample()
    for fn, m in dev.set_index("filename").iterrows():
        rr = raw.loc[fn]
        r = R.parse_row({"filename": fn, **{c: rr[c] for c in R.NUMERIC + R.LENS if c in rr}, "lat_sc": rr.lat_gtruth, "lon_sc": rr.lon_gtruth})
        s = R.meta_series(r, int(DS["utm_epsg"]), DS["conventions"], SERVE["scoring"])
        for c in ("agl", "yaw_dji", "pitch_dji", "roll_dji", "tilt_pitch_deg", "tilt_roll_deg", "grid_convergence_deg", "phi1"):
            assert s[c] == pytest.approx(m[c], abs=1e-9), (fn, c)


@need_data
def test_frame_prep_from_the_raw_png_equals_the_prebaked_frames():
    dev, raw = dev_sample(6)
    for fn in dev.filename:
        rr = raw.loc[fn]
        r = R.parse_row({"filename": fn, **{c: rr[c] for c in R.NUMERIC + R.LENS if c in rr}})
        img = cv2.imread(str(ROOT / "data/d1/images" / fn), cv2.IMREAD_UNCHANGED)
        K, dist, K_new = R.lens_model(r, img.shape[1], img.shape[0])
        for method, folder in (("percentile", "images"), ("clahe", "images_clahe")):
            got = prepare_frame(img, K, dist, K_new, (1, 99), method, {"clip": 2.0, "tile": 8})
            want = cv2.imread(str(ROOT / "data/processed/ideaforge" / folder / fn), cv2.IMREAD_GRAYSCALE)
            # exact with the OpenCV that baked the frames; the image's OpenCV 4.10 differs by 1 grey level on a handful of pixels (float rounding in the
            # undistortion remap): measured <= 11 of 81920 pixels, never more than 1 level
            d = np.abs(got.astype(int) - want.astype(int))
            assert d.max() <= 1 and (d > 0).mean() < 1e-3, (fn, method, int(d.max()), float((d > 0).mean()))


def test_frame_prep_uses_only_the_frame_itself():
    rng = np.random.default_rng(0)
    img = (rng.integers(20000, 22000, (256, 320))).astype(np.uint16)
    r = R.parse_row(ROW)
    K, dist, K_new = R.lens_model(r, 320, 256)
    a = prepare_frame(img, K, dist, K_new, (1, 99), "clahe", None)
    b = prepare_frame(img, K, dist, K_new, (1, 99), "clahe", None)
    assert np.array_equal(a, b)
