"""Angle helpers shared by the dataset loaders and the serve path (numpy + pyproj only)."""

import numpy as np
from pyproj import Proj


def wrap_deg(a):
    """Angle(s) in [-180, 180)."""
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def grid_convergence_deg(lat, lon, epsg: int) -> np.ndarray:
    """Angle (deg) from true north to the UTM grid north of zone `epsg`, clockwise positive
    (pyproj meridian_convergence; > 0 east of the central meridian in the north). A direction
    with true azimuth A has grid azimuth A - convergence."""
    f = Proj(f"EPSG:{epsg}").get_factors(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(f.meridian_convergence, float)
