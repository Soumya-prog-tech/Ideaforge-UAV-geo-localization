"""geometry.height dem_agl (geoloc/geometry/dem_height.py) and the config switches that carry it."""

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio import Affine

from geoloc.eval.overrides import OverrideError, apply_overrides
from geoloc.geometry.attitude import geometry_settings, with_geometry
from geoloc.geometry.dem_height import DemSurface, height_above_ground, load_dem, takeoff_height
from geoloc.normalize import camera_pose

CAM = {"width_px": 320, "height_px": 256, "hfov_deg": 77.0}
TF = Affine(30.0, 0, 1000.0, 0, -30.0, 5000.0)


def _ramp():
    rows, cols = np.mgrid[0:40, 0:50]
    e = TF.c + (cols + 0.5) * 30.0
    n = TF.f - (rows + 0.5) * 30.0
    return DemSurface(0.2 * (e - 1000.0) + 0.05 * (n - 3800.0) + 10.0, TF), (lambda E, N: 0.2 * (E - 1000.0) + 0.05 * (N - 3800.0) + 10.0)


def test_bilinear_reproduces_a_plane_exactly_and_is_nan_outside():
    dem, f = _ramp()
    e, n = np.array([1100.3, 1234.5, 2000.0]), np.array([4800.0, 4321.5, 3900.7])
    np.testing.assert_allclose(dem.height(e, n), f(e, n), atol=1e-9)
    assert np.isnan(dem.height(500.0, 4800.0)) and np.isnan(dem.height(1100.0, 6000.0))
    d2 = DemSurface(np.full((4, 4), -32768.0), TF, nodata=-32768.0)
    assert np.isnan(d2.height(1050.0, 4950.0))


def test_height_above_ground_formula(tmp_path):
    dem, f = _ramp()
    row = pd.Series({"agl": 150.0, "alt_takeoff_pt_dem": 4.0})
    geo = {"height": "dem_agl"}
    h = height_above_ground(row, geo, 1500.0, 4500.0, dem)
    assert h == pytest.approx(150.0 + 4.0 - f(1500.0, 4500.0))
    assert height_above_ground(row, {"height": "takeoff"}, 1500.0, 4500.0) == 150.0              # the default: flat ground
    assert height_above_ground(row, geo, 0.0, 0.0, dem) == 150.0                                  # outside the DEM: alt
    assert takeoff_height(pd.Series({"agl": 1.0}), {"takeoff_height_m": 7.0}) == 7.0
    with pytest.raises(ValueError):
        takeoff_height(pd.Series({"agl": 1.0}), {})


def test_camera_pose_uses_the_dem_height_at_the_nadir_point(tmp_path):
    dem, f = _ramp()
    path = tmp_path / "dem.tif"
    with rasterio.open(path, "w", driver="GTiff", height=40, width=50, count=1, dtype="float32", crs="EPSG:32643", transform=TF) as dst:
        dst.write(dem.data.astype("float32"), 1)
    row = pd.Series({"phi1": 100.0, "tilt_pitch_deg": 0.0, "tilt_roll_deg": 0.0, "agl": 150.0, "alt_takeoff_pt_dem": 4.0, "lat": 19.1, "lon": 73.1})
    cam = with_geometry({"c": CAM}, {"geometry": {"height": "dem_agl", "dem": str(path)}})["c"]
    _, _, C = camera_pose(row, cam, 32643, centre_en=(1500.0, 4500.0))
    assert C[2] == pytest.approx(150.0 + 4.0 - f(1500.0, 4500.0), abs=1e-3)
    _, _, C0 = camera_pose(row, CAM, 32643, centre_en=(1500.0, 4500.0))
    assert C0[2] == 150.0
    load_dem(path)                                                                                # cached, no error


def test_missing_dem_names_the_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_dem"):
        load_dem(tmp_path / "nope.tif")


def test_override_keys_and_defaults():
    cfg = {"coarse": {"a": 1}}
    out, applied = apply_overrides(cfg, ["geometry.attitude_model=official", "geometry.height=dem_agl", "camera.boresight_deg=[0, 1.5, 0]",
                                         "fine.position=pnp"])
    assert out["geometry"] == {"attitude_model": "official", "height": "dem_agl"} and out["fine"] == {"position": "pnp"}
    assert geometry_settings(out)["fine"]["position"] == "pnp" and geometry_settings(out)["boresight_deg"] == [0.0, 1.5, 0.0]
    assert "geometry" not in cfg                                                                  # the input is never edited
    with pytest.raises(OverrideError, match="not valid"):
        apply_overrides(cfg, ["geometry.height=agl"])
    with pytest.raises(OverrideError):
        apply_overrides(cfg, ["geometry.nonsense=1"])
