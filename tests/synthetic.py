"""Synthetic fixtures shared by several tests (not a test module): a tiny prepared map and a small meta table on it."""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from geoloc.offline.map_prep import prepare_site

RES = 2.682209014892578e-06          # deg per source pixel (as tests/test_map_prep.py)
LON0, LAT0 = 120.10, 30.95
MAP_CFG = dict(gsd_m=0.30, overview_factors=[2, 4, 8], resampling="lanczos",
               overview_resampling="average", valid_alpha_min=128, compress="deflate",
               block_px=128, window_px=200, warp_mem_mb=64)


def tiny_maps_root(root: Path, site: str = "99") -> Path:
    """maps_root with one prepared ~154 x 143 m map named `site`."""
    yy, xx = np.mgrid[0:480, 0:640]
    band = (100 + 30 * np.sin(xx / 37.0) + 20 * np.cos(yy / 23.0)).astype(np.uint8)
    src = root / "src.tif"
    with rasterio.open(src, "w", driver="GTiff", width=640, height=480, count=3, dtype="uint8",
                       crs="EPSG:4326", transform=from_origin(LON0, LAT0, RES, RES),
                       photometric="RGB") as d:
        d.write(np.stack([band] * 3))
    prepare_site(site, [src], root / "maps" / site, MAP_CFG, log=lambda *_: None)
    return root / "maps"


def synthetic_meta() -> pd.DataFrame:
    """6 frames on the tiny map (site 99) and 3 on a site without a map (98), unordered."""
    k = np.arange(9)
    return pd.DataFrame({"filename": [f"f{i:02d}.JPG" for i in (5, 1, 7, 0, 3, 8, 2, 6, 4)],
                         "site": ["99"] * 6 + ["98"] * 3,
                         "lat": LAT0 - 0.0006 + 0.00005 * k, "lon": LON0 + 0.0008 + 0.00004 * k})
