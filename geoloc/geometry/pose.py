"""Camera orientation: rotation world (E, N, U) -> camera (x right, y down, z forward).

Xc = R @ (Xw - C). The rows of R are the camera axes written in world coordinates.
Heading psi: the compass direction of the image top (0 = north, clockwise). See docs/GEOMETRY.md.
"""

import numpy as np


def rot_x(deg: float) -> np.ndarray:
    """Right-handed rotation about the x axis."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(deg: float) -> np.ndarray:
    """Right-handed rotation about the y axis."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def nadir_rotation(heading_deg: float) -> np.ndarray:
    """World -> camera rotation for a camera looking straight down, image top along heading."""
    p = np.radians(heading_deg)
    x_cam = [np.cos(p), -np.sin(p), 0.0]   # image right
    y_cam = [-np.sin(p), -np.cos(p), 0.0]  # image down = opposite of heading
    z_cam = [0.0, 0.0, -1.0]               # optical axis, straight down
    return np.array([x_cam, y_cam, z_cam])


def rotation_world_to_camera(heading_deg: float, pitch_deg: float = 0.0,
                             roll_deg: float = 0.0) -> np.ndarray:
    """World -> camera rotation from heading, plus optional tilt away from nadir.

    pitch > 0 tilts the optical axis towards the image top (forward); roll > 0 towards the
    image right. Applied in the camera body as pitch, then roll.
    Unused for UAV-VisLoc for now: the camera is treated as nadir (pitch = roll = 0), because
    the signs of the dataset's Omega/Kappa are unknown.
    """
    body = rot_x(pitch_deg) @ rot_y(roll_deg)  # tilted camera axes, in nadir-camera coordinates
    return body.T @ nadir_rotation(heading_deg)
