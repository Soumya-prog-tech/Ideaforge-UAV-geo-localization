"""Quick check of a prepared map: print the manifest, save a thumbnail with UAV image centres.

Usage:
    uv run python scripts/check_map.py --site 06      # -> outputs/maps/check_06.png

The thumbnail is read through the map_store reader (so this also exercises it) at a GSD
giving ~2000 px on the long side. Dots are the image-centre lat/lon from the clean metadata
table (data/processed/uav_visloc_meta.parquet), or from the raw CSV if the table is missing.
Grey = no data (outside the source map).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from geoloc.geometry.crs import latlon_to_utm, utm_to_pixel
from geoloc.io.uav_visloc import read_site_csv
from geoloc.offline.map_store import PreparedMap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--long-side-px", type=int, default=2000)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    pm = PreparedMap(Path(cfg["paths"]["maps"]) / args.site, kind="rgb")
    print(json.dumps(pm.manifest, indent=2))

    left, bottom, right, top = pm.bounds
    gsd = max(right - left, top - bottom) / args.long_side_px
    win = pm.read(pm.bounds, gsd_m=gsd, resampling="average")
    print(f"\nthumbnail: {win.data.shape[2]}x{win.data.shape[1]} px at {gsd:.2f} m/px "
          f"(overview level {win.level}), valid {win.valid.mean():.1%}")

    meta_path = Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet"
    if meta_path.exists():
        pts = pd.read_parquet(meta_path).query("site == @args.site")
        src = meta_path.name
    else:
        pts = read_site_csv(cfg["paths"]["uav_visloc"], args.site)
        src = "raw CSV"
    e, n, _ = latlon_to_utm(pts.lat.values, pts.lon.values, epsg=pm.epsg)
    x, y = utm_to_pixel(e, n, win.transform)
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    h, w = win.valid.shape
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    on_data = np.zeros(len(pts), bool)
    on_data[inside] = win.valid[yi[inside], xi[inside]]
    print(f"{len(pts)} image centres ({src}): {on_data.sum()} on valid map pixels, "
          f"{(~inside).sum()} outside the map extent")

    img = np.transpose(win.data, (1, 2, 0)).copy()
    img[~win.valid] = 128
    fig, ax = plt.subplots(figsize=(10, 10 * h / w + 0.5))
    ax.imshow(img, extent=(0, w, h, 0))  # pixel-corner extent, matches our convention
    ax.scatter(x, y, s=6, c="red", lw=0)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)  # keep the map extent; points outside are counted above
    ax.set_title(f"site {args.site}: EPSG:{pm.epsg}, {gsd:.2f} m/px, {len(pts)} UAV image centres")
    ax.set_axis_off()
    out = Path(cfg["paths"]["outputs"]) / "maps" / f"check_{args.site}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
