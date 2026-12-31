"""Simulated location priors for UAV-VisLoc and Thermal-UAV (neither ships any).

prior = true image-centre point moved by a random offset that is uniform in AREA over a disc
of radius R: azimuth ~ U(0, 360), distance = R * sqrt(u), u ~ U(0, 1). (Uniform distance
would crowd priors near the truth; with sqrt the mean distance is 2/3 R.) The offset is
applied geodesically, so prior->truth distance is exactly that distance.

Effective search area: the part of the prior disc that lies on valid pixels of the site's
prepared map (coarse mask), in km^2 and as a fraction of the full disc pi R^2. It shows how
much of the competition-style 5 km search the small UAV-VisLoc maps can actually support.

Seeding: "table" (UAV-VisLoc, unchanged) draws all offsets from one generator in filename order,
so adding or dropping a row shifts every later prior. "name" (Thermal-UAV) seeds each frame from
[seed, sha256(name)]: a frame's prior is the same in any table, order or subset.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod

from geoloc.geometry.crs import latlon_to_utm, pixel_to_utm
from geoloc.offline.map_store import PreparedMap

GEOD = Geod(ellps="WGS84")


def sample_offsets(n: int, radius_m: float, rng: np.random.Generator):
    """n (azimuth_deg, distance_m) pairs, uniform in area over a disc of radius_m."""
    az = rng.uniform(0.0, 360.0, n)
    dist = radius_m * np.sqrt(rng.uniform(0.0, 1.0, n))
    return az, dist


def row_seeds(names, seed: int) -> list[list[int]]:
    """Per-frame seed [seed, first 8 bytes of sha256(name)] (not Python's hash(): salted)."""
    return [[int(seed), int.from_bytes(hashlib.sha256(str(n).encode()).digest()[:8], "little")]
            for n in names]


def sample_offsets_by_name(names, radius_m: float, seed: int):
    """(azimuth_deg, distance_m) per name, uniform in area over the disc; each from its own
    generator (row_seeds): azimuth U(0, 360) first, then u U(0, 1), distance R sqrt(u)."""
    az, dist = np.empty(len(names)), np.empty(len(names))
    for i, s in enumerate(row_seeds(names, seed)):
        rng = np.random.default_rng(s)
        az[i] = rng.uniform(0.0, 360.0)
        dist[i] = radius_m * np.sqrt(rng.uniform(0.0, 1.0))
    return az, dist


def offset_points(lat, lon, az_deg, dist_m):
    """Move each (lat, lon) by dist_m along azimuth az_deg (0 = north, clockwise), on WGS84."""
    lon2, lat2, _ = GEOD.fwd(np.asarray(lon, float), np.asarray(lat, float), az_deg, dist_m)
    return np.asarray(lat2), np.asarray(lon2)


def valid_cell_centres(site_map: PreparedMap, gsd_m: float) -> np.ndarray:
    """UTM (E, N) centres of the valid map cells at gsd_m. Returns an (N, 2) array."""
    w = site_map.read(site_map.bounds, gsd_m=gsd_m)
    rows, cols = np.nonzero(w.valid)
    e, n = pixel_to_utm(cols + 0.5, rows + 0.5, w.transform)
    return np.column_stack([e, n])


def disc_coverage(centres_en: np.ndarray, cells_en: np.ndarray, radius_m: float,
                  cell_area_m2: float, chunk: int = 64) -> np.ndarray:
    """Valid area (m^2) inside a disc around each centre: count of cells within radius x area."""
    out = np.empty(len(centres_en))
    r2 = radius_m**2
    for i in range(0, len(centres_en), chunk):
        c = centres_en[i:i + chunk, None, :]
        d2 = np.sum((cells_en[None, :, :] - c) ** 2, axis=2)
        out[i:i + chunk] = np.count_nonzero(d2 < r2, axis=1) * cell_area_m2
    return out


def make_priors(meta: pd.DataFrame, radius_m: float, seed: int, maps_root,
                mask_gsd_m: float, *, centre=("lat", "lon"), seeding: str = "table",
                map_names=None) -> pd.DataFrame:
    """One prior per image in `meta` (rows sorted by filename, so the draw order is fixed).

    centre: (lat column, lon column) the offset is applied to (the truth by default).
    seeding: "table" (one generator in filename order) | "name" (sample_offsets_by_name).
    map_names: prepared map of each row for the search area, a Series aligned with meta or one
    name for all rows; None = the row's site (geoloc.eval.datasets.map_names).
    maps_root None: positions only, search_area_* NaN (fast; e.g. to check the seeding).
    Columns: name, site, prior_lat, prior_lon, prior_az_deg, prior_dist_m,
    search_area_km2, search_area_frac, radius_m, seed.
    """
    meta = meta.assign(_map=meta["site"] if map_names is None else map_names)
    meta = meta.sort_values("filename").reset_index(drop=True)
    if seeding == "table":
        rng = np.random.default_rng(seed)
        az, dist = sample_offsets(len(meta), radius_m, rng)
    elif seeding == "name":
        az, dist = sample_offsets_by_name(meta.filename.tolist(), radius_m, seed)
    else:
        raise ValueError(f"seeding must be table or name, got {seeding!r}")
    lat_c, lon_c = centre
    plat, plon = offset_points(meta[lat_c].values, meta[lon_c].values, az, dist)
    _, _, d_check = GEOD.inv(meta[lon_c].values, meta[lat_c].values, plon, plat)
    assert np.allclose(d_check, dist, atol=1e-3), "geodesic offset round trip failed"

    area = np.full(len(meta), np.nan)
    for site, idx in meta.groupby("_map").groups.items() if maps_root is not None else ():
        site_map_manifest = Path(maps_root) / str(site) / "manifest.json"
        if not site_map_manifest.exists():
            continue
        pm = PreparedMap(f"{maps_root}/{site}", kind="gray")
        cells = valid_cell_centres(pm, mask_gsd_m)
        e, n, _ = latlon_to_utm(plat[idx], plon[idx], epsg=pm.epsg)
        area[idx] = disc_coverage(np.column_stack([e, n]), cells, radius_m, mask_gsd_m**2)

    return pd.DataFrame({
        "name": meta.filename, "site": meta.site,
        "prior_lat": plat, "prior_lon": plon, "prior_az_deg": az, "prior_dist_m": dist,
        "search_area_km2": area / 1e6, "search_area_frac": area / (np.pi * radius_m**2),
        "radius_m": radius_m, "seed": seed,
    })
