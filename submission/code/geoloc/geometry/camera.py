"""Pinhole camera intrinsics and the nadir ground footprint.

K = [[f, 0, cx], [0, f, cy], [0, 0, 1]] with square pixels and (cx, cy) = (W/2, H/2) in the
corner-origin pixel convention (docs/GEOMETRY.md). No lens distortion.
"""

import numpy as np


def intrinsics_from_focal(f_px: float, width: int, height: int,
                          cx: float | None = None, cy: float | None = None) -> np.ndarray:
    """K from a focal length in pixels. The principal point defaults to the image centre."""
    cx = width / 2 if cx is None else cx
    cy = height / 2 if cy is None else cy
    return np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]])


def focal_from_hfov(hfov_deg: float, width: int) -> float:
    """f = W / (2 tan(HFOV / 2)): HFOV is the full edge-to-edge horizontal field of view."""
    return width / (2.0 * np.tan(np.radians(hfov_deg) / 2.0))


def intrinsics_from_hfov(hfov_deg: float, width: int, height: int) -> np.ndarray:
    """K from the horizontal field of view and the image size."""
    return intrinsics_from_focal(focal_from_hfov(hfov_deg, width), width, height)


def intrinsics_from_config(cam: dict) -> np.ndarray:
    """K from a camera entry of configs/cameras_*.yaml (needs a calibrated `hfov_deg`)."""
    if cam.get("hfov_deg") is None:
        raise ValueError("camera is uncalibrated (hfov_deg is null)")
    return intrinsics_from_hfov(cam["hfov_deg"], cam["width_px"], cam["height_px"])


def gsd(agl, K: np.ndarray):
    """Ground sampling distance (m/px) of a nadir camera: AGL / f."""
    return np.asarray(agl, float) / K[0, 0]


def footprint(agl, K: np.ndarray, width: int, height: int):
    """Nadir ground footprint (width_m, height_m): image size in pixels times the GSD."""
    g = gsd(agl, K)
    return width * g, height * g
