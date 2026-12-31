"""Download Copernicus DEM GLO-30 tiles covering every UAV-VisLoc map (public AWS bucket, no key).

Usage:
    uv run python scripts/download_dem.py            # -> data/dem/*.tif

Tiles are 1°x1° Cloud-Optimised GeoTIFFs (~1 arc-second, ~30 m) named by their south-west
corner. Heights are metres above the EGM2008 geoid and include buildings/trees (a surface
model). Already-downloaded tiles are skipped, so re-running is cheap.
"""

import math
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from geoloc.io.dem import tile_name
from geoloc.io.uav_visloc import map_bounds

BUCKET = "https://copernicus-dem-30m.s3.amazonaws.com"


def tiles_for_bounds(left, bottom, right, top, pad_deg=0.01):
    """(lat, lon) south-west corners of all 1° tiles touching the padded box."""
    lats = range(math.floor(bottom - pad_deg), math.floor(top + pad_deg) + 1)
    lons = range(math.floor(left - pad_deg), math.floor(right + pad_deg) + 1)
    return {(la, lo) for la in lats for lo in lons}


def main():
    cfg = yaml.safe_load(open("configs/default.yaml"))
    root, out = Path(cfg["paths"]["uav_visloc"]), Path(cfg["paths"]["dem"])
    out.mkdir(parents=True, exist_ok=True)
    tiles = set()
    for site in sorted(p.name for p in root.iterdir() if p.is_dir()):
        tiles |= tiles_for_bounds(*map_bounds(root, site))
    for lat, lon in sorted(tiles):
        name = tile_name(lat, lon)
        dst = out / f"{name}.tif"
        if dst.exists():
            print("have", dst)
            continue
        try:
            urllib.request.urlretrieve(f"{BUCKET}/{name}/{name}.tif", dst.with_suffix(".part"))
            dst.with_suffix(".part").rename(dst)
            print(f"got  {dst} ({dst.stat().st_size / 1e6:.0f} MB)")
        except urllib.error.HTTPError as e:  # 404 = all-ocean tile, not in the bucket
            print(f"skip {name}: HTTP {e.code}")


if __name__ == "__main__":
    main()
