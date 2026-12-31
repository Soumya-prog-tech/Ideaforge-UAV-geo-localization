"""Coordinate conversions: WGS84 lat/lon <-> UTM metres <-> raster pixels.

Conventions (docs/GEOMETRY.md): one UTM zone per map; pixel coordinates are continuous (x, y)
with (0, 0) at the top-left corner of the top-left pixel (rasterio/GDAL convention).
All functions accept scalars or numpy arrays.
"""

from functools import lru_cache

import numpy as np
from pyproj import Transformer
from rasterio import Affine


def utm_epsg(lon: float, lat: float) -> int:
    """EPSG code of the WGS84 / UTM zone containing (lon, lat): 326zz north, 327zz south."""
    zone = int(np.floor((lon + 180.0) / 6.0)) % 60 + 1
    return (32600 if lat >= 0 else 32700) + zone


@lru_cache(maxsize=None)
def _transformer(src: int, dst: int) -> Transformer:
    return Transformer.from_crs(src, dst, always_xy=True)


def latlon_to_utm(lat, lon, epsg: int | None = None):
    """WGS84 (lat, lon) degrees -> UTM (E, N) metres.

    If `epsg` is None the zone is picked from the mean lon/lat of the inputs, so all points
    share one zone. Returns (E, N, epsg).
    """
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if epsg is None:
        epsg = utm_epsg(float(np.mean(lon)), float(np.mean(lat)))
    e, n = _transformer(4326, epsg).transform(lon, lat)
    return np.asarray(e), np.asarray(n), epsg


def utm_to_latlon(e, n, epsg: int):
    """UTM (E, N) metres in zone `epsg` -> WGS84 (lat, lon) degrees."""
    lon, lat = _transformer(epsg, 4326).transform(np.asarray(e, float), np.asarray(n, float))
    return np.asarray(lat), np.asarray(lon)


def pixel_to_utm(x, y, transform: Affine):
    """Raster pixel (x = column, y = row; continuous, corner origin) -> (E, N)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    t = transform
    return t.a * x + t.b * y + t.c, t.d * x + t.e * y + t.f


def utm_to_pixel(e, n, transform: Affine):
    """(E, N) -> raster pixel (x, y), the exact inverse of `pixel_to_utm`."""
    return pixel_to_utm(e, n, ~transform)
