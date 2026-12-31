"""Height above ground from a DEM (config `geometry.height: dem_agl`), a preprocessing artefact read with no network.

    h_agl = alt + H_takeoff - H_ground(E, N)

`alt` is the metadata height (ideaforge: above the take-off point; on the 377 dev frames it equals `agl`), H_takeoff the ground elevation
at the take-off point (the metadata column `alt_takeoff_pt_dem`, 4 m on every dev frame, or `geometry.takeoff_height_m`), H_ground the
DEM at the point below the camera. All heights are in the DEM's vertical datum (Copernicus GLO-30: EGM2008, a surface model with roofs
and tree tops). Flat ground (`geometry.height: takeoff`, the default) is H_ground = H_takeoff, i.e. h_agl = alt.

The DEM raster is in the map CRS (EPSG:32643 for ideaforge), made once by `scripts/prepare_dem.py` from the downloaded GLO-30 tile(s)
cropped to the reference-map extent + a margin; here it is only read and sampled bilinearly. Scoring does not use this
(its sigma stays on the altitude above take-off).
"""

from pathlib import Path

import numpy as np

DEFAULT_DEM = "data/processed/dem/ideaforge_dem_utm.tif"
_CACHE: dict = {}


class DemSurface:
    """Ground elevation (m) on a regular grid in the map CRS (north-up Affine), bilinear between pixel centres. NaN outside / no data."""

    def __init__(self, data: np.ndarray, transform, nodata=None):
        self.data = np.asarray(data, np.float64).copy()
        if nodata is not None:
            self.data[self.data == nodata] = np.nan
        self.transform = transform

    @classmethod
    def from_file(cls, path):
        import rasterio
        with rasterio.open(path) as src:
            return cls(src.read(1), src.transform, src.nodata)

    def height(self, e, n) -> np.ndarray:
        """Bilinear elevation at (e, n) (arrays or scalars). A point outside the grid is NaN."""
        e, n = np.broadcast_arrays(np.asarray(e, float), np.asarray(n, float))
        t = self.transform
        col = (e - t.c) / t.a - 0.5                         # fractional pixel coordinates from pixel centres
        row = (n - t.f) / t.e - 0.5
        h, w = self.data.shape
        out = np.full(col.shape, np.nan)
        ok = (col >= 0) & (col <= w - 1) & (row >= 0) & (row <= h - 1)
        c0 = np.clip(np.floor(col[ok]).astype(int), 0, w - 2)
        r0 = np.clip(np.floor(row[ok]).astype(int), 0, h - 2)
        fc, fr = col[ok] - c0, row[ok] - r0
        d = self.data
        out[ok] = (d[r0, c0] * (1 - fc) * (1 - fr) + d[r0, c0 + 1] * fc * (1 - fr)
                   + d[r0 + 1, c0] * (1 - fc) * fr + d[r0 + 1, c0 + 1] * fc * fr)
        return out


def load_dem(path=None) -> DemSurface:
    """The cached DEM of `path` (default DEFAULT_DEM). A missing file is an error that names the command that makes it."""
    p = str(path or DEFAULT_DEM)
    if p not in _CACHE:
        if not Path(p).exists():
            raise FileNotFoundError(f"geometry.height is dem_agl but the DEM {p} is missing: download the Copernicus GLO-30 tile "
                                    "and run scripts/prepare_dem.py (docs/experiments/attitude_precision.md, 'DEM')")
        _CACHE[p] = DemSurface.from_file(p)
    return _CACHE[p]


def takeoff_height(meta_row, geo: dict) -> float:
    """H_takeoff: the row's `alt_takeoff_pt_dem` when it has one, else `geometry.takeoff_height_m`."""
    v = meta_row.get("alt_takeoff_pt_dem") if isinstance(meta_row, dict) else getattr(meta_row, "alt_takeoff_pt_dem", None)
    if v is not None and np.isfinite(float(v)):
        return float(v)
    if geo.get("takeoff_height_m") is None:
        raise ValueError("geometry.height is dem_agl but neither the frame's alt_takeoff_pt_dem nor geometry.takeoff_height_m is set")
    return float(geo["takeoff_height_m"])


def height_above_ground(meta_row, geo: dict, e: float, n: float, dem: DemSurface | None = None) -> float:
    """h_agl at the ground point (e, n) below the camera: `alt + H_takeoff - H_ground`. A NaN DEM value (outside the DEM) falls back to alt."""
    alt = float(meta_row["agl"] if isinstance(meta_row, dict) else meta_row.agl)
    if geo.get("height", "takeoff") != "dem_agl":
        return alt
    dem = dem or load_dem(geo.get("dem"))
    g = float(dem.height(e, n))
    return alt if not np.isfinite(g) else alt + takeoff_height(meta_row, geo) - g
