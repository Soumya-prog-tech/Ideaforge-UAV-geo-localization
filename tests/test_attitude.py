"""The official attitude definition (geoloc/geometry/attitude.py), derived from the problem statement, and its equivalence with the
empirical ideaforge conventions (heading_offset_deg 180, pitch_sign -1, roll_sign +1)."""

import numpy as np
import pandas as pd
import pytest

from geoloc.geometry.attitude import (R_MOUNT, boresight_rotation, camera_to_world, geometry_settings, image_up_heading_deg,
                                      optical_axis_ground_offset, rotation_world_to_camera_official, with_geometry)
from geoloc.geometry.pose import rotation_world_to_camera
from geoloc.normalize import camera_pose

N, E, D = np.eye(3)                                      # NED unit vectors


def test_zero_attitude_nadir_image_down_is_north_right_is_west():
    R = camera_to_world(0, 0, 0)                         # columns: camera x (right), y (down), z (optical axis) in NED
    np.testing.assert_allclose(R[:, 0], -E, atol=1e-12)  # image right = UAV left = west at yaw 0
    np.testing.assert_allclose(R[:, 1], N, atol=1e-12)   # image down = UAV front = north
    np.testing.assert_allclose(R[:, 2], D, atol=1e-12)   # looking straight down
    np.testing.assert_allclose(R_MOUNT, np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]), atol=1e-12)   # Rz(-90)


def test_yaw_90_image_down_points_east():
    R = camera_to_world(90, 0, 0)
    np.testing.assert_allclose(R[:, 1], E, atol=1e-12)
    np.testing.assert_allclose(R[:, 0], N, atol=1e-12)   # the left of an east-facing UAV is north


def test_image_up_heading_is_yaw_plus_180():
    for yaw in (0.0, 37.0, 90.0, 200.0, -75.0):
        R = rotation_world_to_camera_official(yaw, 0, 0)
        assert image_up_heading_deg(R) == pytest.approx((yaw + 180.0) % 360.0, abs=1e-9)


def test_grid_convergence_rotates_the_heading_the_other_way():
    R = rotation_world_to_camera_official(0.0, 0, 0, grid_convergence_deg=2.0)
    assert image_up_heading_deg(R) == pytest.approx(178.0, abs=1e-9)        # grid heading = true heading - gamma


def test_nose_up_pitch_moves_the_ground_point_forward_by_h_tan_pitch():
    # nose up: the down axis swings toward the nose; at yaw 0 (nose north) the axis meets the ground north of the camera
    h, p = 200.0, 12.0
    off = optical_axis_ground_offset(rotation_world_to_camera_official(0, p, 0), h)    # (E, N)
    np.testing.assert_allclose(off, [0.0, h * np.tan(np.radians(p))], atol=1e-9)
    off = optical_axis_ground_offset(rotation_world_to_camera_official(90, p, 0), h)   # nose east -> forward is east
    np.testing.assert_allclose(off, [h * np.tan(np.radians(p)), 0.0], atol=1e-9)


def test_right_wing_down_roll_moves_the_ground_point_to_the_left_by_h_tan_roll():
    # right wing down: the belly (down axis) turns toward the left wing; at yaw 0 the left is west, which is the image right
    h, r = 150.0, 9.0
    off = optical_axis_ground_offset(rotation_world_to_camera_official(0, 0, r), h)
    np.testing.assert_allclose(off, [-h * np.tan(np.radians(r)), 0.0], atol=1e-9)


def test_rotation_order_all_three_angles_hand_computation():
    yaw, p, r = 90.0, 30.0, 20.0
    sp, cp, sr, cr = np.sin(np.radians(p)), np.cos(np.radians(p)), np.sin(np.radians(r)), np.cos(np.radians(r))
    R = camera_to_world(yaw, p, r)
    # hand: Rx(r) (0,0,1) = (0,-sr,cr); Ry(p) -> (sp cr, -sr, cp cr); Rz(90) (x,y,z) -> (-y, x, z) = (sr, sp cr, cp cr)
    np.testing.assert_allclose(R[:, 2], [sr, sp * cr, cp * cr], atol=1e-12)
    # body front (1,0,0): Rx -> (1,0,0); Ry -> (cp,0,-sp); Rz(90) -> (0, cp, -sp); the camera's y axis (image down) is the front
    np.testing.assert_allclose(R[:, 1], [0.0, cp, -sp], atol=1e-12)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_enu_is_ned_with_axes_swapped():
    Rn, Re = camera_to_world(41, -7, 13), camera_to_world(41, -7, 13, frame="enu")
    np.testing.assert_allclose(Re, np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]]) @ Rn, atol=1e-12)


def test_boresight_is_a_body_rotation_after_the_attitude():
    h = 100.0
    # boresight pitch d at zero attitude = the same as a nose-up pitch d; boresight roll d = right wing down d
    for bs, att in (((0, 2.0, 0), (0, 2.0, 0)), ((1.5, 0, 0), (0, 0, 1.5))):
        a = camera_to_world(0, 0, 0, boresight=bs)
        b = camera_to_world(*att)
        np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(boresight_rotation(None), np.eye(3))
    off0 = optical_axis_ground_offset(rotation_world_to_camera_official(40, 5, -3), h)
    off1 = optical_axis_ground_offset(rotation_world_to_camera_official(40, 5, -3, boresight=(0, 2.0, 0)), h)
    assert 0.5 * h * np.tan(np.radians(2)) < np.hypot(*(off1 - off0)) < 1.5 * h * np.tan(np.radians(2))   # ~ h tan(2 deg), tilted a little


def test_official_equals_the_legacy_empirical_conventions():
    """ideaforge: phi1 = yaw + 180 - gamma, tilt_pitch = -pitch, tilt_roll = +roll (the config conventions) is the same rotation."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        yaw, pitch, roll, gam = rng.uniform(-180, 180), rng.uniform(-25, 25), rng.uniform(-25, 25), rng.uniform(-1.5, 1.5)
        legacy = rotation_world_to_camera(yaw + 180.0 - gam, -pitch, roll)
        official = rotation_world_to_camera_official(yaw, pitch, roll, None, gam)
        np.testing.assert_allclose(legacy, official, atol=1e-12)


def _row(**kw):
    base = dict(phi1=120.0, tilt_pitch_deg=-8.0, tilt_roll_deg=4.0, yaw_dji=300.0, pitch_dji=8.0, roll_dji=4.0, agl=200.0,
                lat=19.12, lon=73.08, grid_convergence_deg=0.0)
    return pd.Series({**base, **kw})


CAM = {"width_px": 320, "height_px": 256, "hfov_deg": 77.0}


def test_camera_pose_official_switch_is_identical_to_legacy_and_boresight_moves_it():
    cfg_off = with_geometry({"c": CAM}, {"geometry": {"attitude_model": "official"}})["c"]
    K, Rl, Cl = camera_pose(_row(), CAM, 32643, centre_en=(1000.0, 2000.0))
    K2, Ro, Co = camera_pose(_row(), cfg_off, 32643, centre_en=(1000.0, 2000.0))
    np.testing.assert_allclose(Rl, Ro, atol=1e-12)
    np.testing.assert_allclose(Cl, Co)
    cfg_bs = with_geometry({"c": CAM}, {"geometry": {"attitude_model": "official"}, "camera": {"boresight_deg": [0.0, 1.0, 0.0]}})["c"]
    _, Rb, _ = camera_pose(_row(), cfg_bs, 32643, centre_en=(1000.0, 2000.0))
    assert np.degrees(np.arccos(np.clip((np.trace(Rb @ Ro.T) - 1) / 2, -1, 1))) == pytest.approx(1.0, abs=1e-6)
    # an explicit tilt (the CropTTA / rotation callers) converts consistently in both models
    _, Rl2, _ = camera_pose(_row(), CAM, 32643, centre_en=(0.0, 0.0), pitch_deg=3.0, roll_deg=-2.0)
    _, Ro2, _ = camera_pose(_row(), cfg_off, 32643, centre_en=(0.0, 0.0), pitch_deg=3.0, roll_deg=-2.0)
    np.testing.assert_allclose(Rl2, Ro2, atol=1e-12)


def test_default_config_changes_nothing():
    cams = {"c": CAM}
    assert geometry_settings({}) is None and with_geometry(cams, {}) is cams
    assert geometry_settings({"geometry": {"attitude_model": "legacy", "height": "takeoff"}, "camera": {"boresight_deg": [0, 0, 0]},
                              "fine": {"position": "anchor"}}) is None
    with pytest.raises(ValueError, match="official"):
        geometry_settings({"camera": {"boresight_deg": [0.0, 1.0, 0.0]}})
