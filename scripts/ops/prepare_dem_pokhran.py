"""The DEM artefact `geometry.height: dem_agl` reads, for the Pokhran map: Copernicus GLO-30 tile(s) reprojected (bilinear) to the map CRS on a
30 m grid covering the map bounds of the preprocess manifest + a margin. Port of scripts/prepare_dem.py on main (which reads a reference
GeoTIFF instead of the manifest).

    python scripts/ops/prepare_dem_pokhran.py --dem-dir C:/Users/aryam/weights/dem_glo30
        [--manifest data/high_altitude_run/preprocess/manifest.json] [--out data/processed/dem/pokhran_glo30_utm.tif]

Tiles: https://copernicus-dem-30m.s3.amazonaws.com/<name>/<name>.tif, name Copernicus_DSM_COG_10_N27_00_E071_00_DEM (the script prints which).
Heights stay in the DEM's datum (EGM2008 geoid; a surface model). The map only, nothing from frames.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.warp import Resampling, reproject

REPO = Path(__file__).resolve().parents[2]


def tile_name(lat: int, lon: int) -> str:
    return f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dem-dir", required=True)
    ap.add_argument("--manifest", default="data/high_altitude_run/preprocess/manifest.json")
    ap.add_argument("--out", default="data/processed/dem/pokhran_glo30_utm.tif")
    ap.add_argument("--margin-m", type=float, default=2000.0)
    ap.add_argument("--res-m", type=float, default=30.0)
    a = ap.parse_args(argv)
    m = json.loads((REPO / a.manifest).read_text())["map"]
    b, epsg = m["bounds_utm"], int(m["epsg"])
    left, bottom = b["left"] - a.margin_m, b["bottom"] - a.margin_m
    right, top = b["right"] + a.margin_m, b["top"] + a.margin_m
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)
    ll = [tr.transform(x, y) for x in (left, right) for y in (bottom, top)]
    lats = range(math.floor(min(p[1] for p in ll)), math.floor(max(p[1] for p in ll)) + 1)
    lons = range(math.floor(min(p[0] for p in ll)), math.floor(max(p[0] for p in ll)) + 1)
    names = [tile_name(la, lo) for la in lats for lo in lons]
    print("tiles needed:", ", ".join(names))
    missing = [n for n in names if not (Path(a.dem_dir) / f"{n}.tif").exists()]
    if missing:
        sys.exit(f"missing in {a.dem_dir}: {', '.join(missing)}")
    w, h = int(math.ceil((right - left) / a.res_m)), int(math.ceil((top - bottom) / a.res_m))
    tf = rasterio.Affine(a.res_m, 0, left, 0, -a.res_m, top)
    dst = np.full((h, w), np.nan, np.float32)
    for n in names:
        with rasterio.open(Path(a.dem_dir) / f"{n}.tif") as src:
            tmp = np.full((h, w), np.nan, np.float32)
            reproject(rasterio.band(src, 1), tmp, src_nodata=src.nodata, dst_transform=tf, dst_crs=f"EPSG:{epsg}", dst_nodata=np.nan,
                      resampling=Resampling.bilinear)
            dst = np.where(np.isnan(dst), tmp, dst)
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32", crs=f"EPSG:{epsg}", transform=tf,
                       nodata=np.nan, compress="deflate") as d:
        d.write(dst, 1)
        d.update_tags(source="Copernicus DEM GLO-30 (DSM, EGM2008), " + ", ".join(names), note="map bounds + margin, bilinear, map CRS")
    print(f"{out.relative_to(REPO)}: {w} x {h} px at {a.res_m:g} m, heights {np.nanmin(dst):.1f}..{np.nanmax(dst):.1f} m, "
          f"{int(np.isnan(dst).sum())} no-data pixels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
