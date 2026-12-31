"""Crop the downloaded Copernicus GLO-30 tile(s) to the reference-map extent (+ margin) in the map CRS: the DEM artefact `geometry.height: dem_agl` reads.

    python scripts/prepare_dem.py                 # data/dem/Copernicus_DSM_COG_10_N19_00_E073_00_DEM.tif -> data/processed/dem/ideaforge_dem_utm.tif
    python scripts/prepare_dem.py --margin-m 2000 --res-m 30

Offline, run once, before the benchmark / the competition; at run time only the cropped raster is read (geoloc.geometry.dem_height). The raster is written
NEXT TO the map store (data/processed/dem/), not into it. Heights stay in the DEM's datum (EGM2008 geoid, a surface model). Also prints the tile names the map
needs (the download commands are in docs/experiments/attitude_precision_note.md).
"""

import argparse
import math
from pathlib import Path

import numpy as np
import rasterio
import yaml
from pyproj import Transformer
from rasterio.warp import Resampling, reproject


def tiles_needed(bounds, crs, margin_m: float):
    """1-degree Copernicus tiles (south-west corners) that cover the map bounds + margin."""
    left, bottom, right, top = bounds
    tr = Transformer.from_crs(crs, 4326, always_xy=True)
    pts = [tr.transform(x, y) for x in (left - margin_m, right + margin_m) for y in (bottom - margin_m, top + margin_m)]
    lons, lats = [p[0] for p in pts], [p[1] for p in pts]
    return sorted({(la, lo) for la in range(math.floor(min(lats)), math.floor(max(lats)) + 1) for lo in range(math.floor(min(lons)), math.floor(max(lons)) + 1)})


def main(argv=None):
    from geoloc.io.dem import tile_name
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/datasets/ideaforge.yaml")
    ap.add_argument("--dem-dir", default="data/dem")
    ap.add_argument("--out", default="data/processed/dem/ideaforge_dem_utm.tif")
    ap.add_argument("--margin-m", type=float, default=2000.0)
    ap.add_argument("--res-m", type=float, default=30.0)
    args = ap.parse_args(argv)
    ds = yaml.safe_load(open(args.config))
    ref = next(Path(ds["paths"]["reference"]).glob("*.tif")) if "reference" in ds["paths"] else next(Path("data/small_sat_area").glob("PNEO3_*.tif"))
    with rasterio.open(ref) as s:
        bounds, crs = s.bounds, s.crs
    names = [tile_name(la, lo) for la, lo in tiles_needed(bounds, crs, args.margin_m)]
    missing = [n for n in names if not (Path(args.dem_dir) / f"{n}.tif").exists()]
    print("tiles needed:", ", ".join(names))
    if missing:
        raise SystemExit(f"missing in {args.dem_dir}: {', '.join(missing)} (download commands: docs/DEM.md)")
    left, bottom, right, top = bounds.left - args.margin_m, bounds.bottom - args.margin_m, bounds.right + args.margin_m, bounds.top + args.margin_m
    w, h = int(math.ceil((right - left) / args.res_m)), int(math.ceil((top - bottom) / args.res_m))
    tf = rasterio.Affine(args.res_m, 0, left, 0, -args.res_m, top)
    dst = np.full((h, w), np.nan, np.float32)
    for n in names:
        with rasterio.open(Path(args.dem_dir) / f"{n}.tif") as src:
            tmp = np.full((h, w), np.nan, np.float32)
            reproject(rasterio.band(src, 1), tmp, src_nodata=src.nodata, dst_transform=tf, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
            dst = np.where(np.isnan(dst), tmp, dst)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32", crs=crs, transform=tf, nodata=np.nan, compress="deflate") as d:
        d.write(dst, 1)
        d.update_tags(source="Copernicus DEM GLO-30 (COP-DEM_GLO-30-DGED/DEM, DSM, EGM2008), " + ", ".join(names),
                      note="cropped to the reference map + margin, bilinear, map CRS; see data/LICENSES.md")
    print(f"{out}: {w} x {h} px at {args.res_m} m, heights {np.nanmin(dst):.1f}..{np.nanmax(dst):.1f} m, {int(np.isnan(dst).sum())} no-data pixels")


if __name__ == "__main__":
    main()
