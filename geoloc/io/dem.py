"""Ground elevation from local Copernicus DEM GLO-30 tiles (bilinear interpolation).

Tiles live in one directory (default `data/dem/`, fetched by `scripts/download_dem.py`), one
GeoTIFF per 1°x1° cell. Heights are metres above the EGM2008 geoid and describe the visible
surface (roofs, tree tops), which is what a nadir camera sees.

No network access at runtime: a point whose tile is missing returns NaN.
"""

from pathlib import Path

import numpy as np
import rasterio


def tile_name(lat_sw: int, lon_sw: int) -> str:
    """Copernicus tile name for the 1° cell whose south-west corner is (lat_sw, lon_sw)."""
    ns = f"{'N' if lat_sw >= 0 else 'S'}{abs(lat_sw):02d}"
    ew = f"{'E' if lon_sw >= 0 else 'W'}{abs(lon_sw):03d}"
    return f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"


class DEM:
    """Lazy-loading DEM over a directory of tiles. Each tile is read fully on first use."""

    def __init__(self, tile_dir: str | Path):
        self.tile_dir = Path(tile_dir)
        self._cache: dict[tuple[int, int], tuple[np.ndarray, rasterio.Affine] | None] = {}

    def _tile(self, lat_sw: int, lon_sw: int):
        key = (lat_sw, lon_sw)
        if key not in self._cache:
            path = self.tile_dir / f"{tile_name(lat_sw, lon_sw)}.tif"
            if path.exists():
                with rasterio.open(path) as src:
                    self._cache[key] = (src.read(1).astype(np.float32), src.transform)
            else:
                self._cache[key] = None
        return self._cache[key]

    def elevation(self, lat, lon) -> np.ndarray:
        """Bilinear ground elevation (m, EGM2008) at each (lat, lon). Same shape as the inputs.

        Within half a pixel (~15 m) of a tile edge the neighbouring tile is not consulted;
        the edge row/column is used instead, which is well below the DEM's own accuracy.
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
        out = np.full(lat.shape, np.nan, dtype=np.float64)
        cells = np.stack([np.floor(lat), np.floor(lon)], axis=-1).reshape(-1, 2)
        for la, lo in {tuple(c) for c in cells.astype(int)}:
            tile = self._tile(la, lo)
            if tile is None:
                continue
            arr, tf = tile
            m = (np.floor(lat) == la) & (np.floor(lon) == lo)
            # fractional pixel coordinates, measured from pixel centres
            col = (lon[m] - tf.c) / tf.a - 0.5
            row = (lat[m] - tf.f) / tf.e - 0.5
            out[m] = _bilinear(arr, row, col)
        return out


def _bilinear(arr: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Sample arr at fractional (row, col), clamping to the array edges."""
    h, w = arr.shape
    row, col = np.clip(row, 0, h - 1), np.clip(col, 0, w - 1)
    r0 = np.minimum(np.floor(row).astype(int), h - 2)
    c0 = np.minimum(np.floor(col).astype(int), w - 2)
    fr, fc = row - r0, col - c0
    top = arr[r0, c0] * (1 - fc) + arr[r0, c0 + 1] * fc
    bot = arr[r0 + 1, c0] * (1 - fc) + arr[r0 + 1, c0 + 1] * fc
    return top * (1 - fr) + bot * fr

