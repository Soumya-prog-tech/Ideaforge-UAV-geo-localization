"""scripts/analysis/pnp_heading_offset.py: the heading offset of two attitudes is the yaw difference, the tilt is the optical-axis angle."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from geoloc.geometry.attitude import rotation_world_to_camera_official

spec = importlib.util.spec_from_file_location("pho", Path(__file__).resolve().parents[1] / "scripts/analysis/pnp_heading_offset.py")
pho = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pho)


@pytest.mark.parametrize("yaw,d", [(10.0, 3.0), (179.0, 4.0), (-175.0, -8.5), (90.0, 0.0)])
def test_heading_offset_is_the_yaw_difference_and_wraps(yaw, d):
    for pitch, roll in ((0.0, 0.0), (2.0, -1.5)):
        a = rotation_world_to_camera_official(yaw, pitch, roll, None, 0.0)
        b = rotation_world_to_camera_official(yaw + d, pitch, roll, None, 0.0)
        off = pho.wrap(pho.top_azimuth_deg(b) - pho.top_azimuth_deg(a))
        assert abs(off - d) < 0.2                         # with tilt the image-top azimuth follows the yaw to within the tilt's effect
        if pitch == 0.0 and roll == 0.0:
            assert abs(off - d) < 1e-9 and pho.axis_angle_deg(a, b) < 1e-6


def test_axis_tilt_is_the_tilt_change():
    a = rotation_world_to_camera_official(30.0, 0.0, 0.0, None, 0.0)
    b = rotation_world_to_camera_official(30.0, 3.0, 0.0, None, 0.0)
    assert abs(pho.axis_angle_deg(a, b) - 3.0) < 1e-6
    assert abs(pho.haversine_m(26.9, 71.7, 26.9, 71.7) - 0.0) < 1e-9 and np.isclose(pho.haversine_m(0, 0, 0, 1), 111195.1, rtol=1e-4)
