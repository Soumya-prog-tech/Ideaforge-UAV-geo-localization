"""O1: prepare UAV-VisLoc satellite maps (UTM, 0.30 m square pixels, COGs + overviews).

Usage:
    uv run python scripts/preprocess_map.py --site 06
    uv run python scripts/preprocess_map.py --all              # every site except dropped ones
    uv run python scripts/preprocess_map.py --site 09 --overwrite

Output: <paths.maps>/<site>/{map_rgb.tif, map_gray.tif, manifest.json}. A site whose
manifest already exists is skipped unless --overwrite.
"""

import argparse
import time
from pathlib import Path

import yaml

from geoloc.io.uav_visloc import list_sites, map_files
from geoloc.offline.map_prep import prepare_site


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--site", nargs="+", help="site id(s), e.g. 06 09")
    g.add_argument("--all", action="store_true", help="all sites except dropped ones")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    root, out_root = Path(cfg["paths"]["uav_visloc"]), Path(cfg["paths"]["maps"])
    dropped = yaml.safe_load(open(cfg["uav_visloc"]["splits"]))["dropped_sites"]
    sites = args.site or [s for s in list_sites(root) if s not in dropped]

    for site in sites:
        out_dir = out_root / site
        if (out_dir / "manifest.json").exists() and not args.overwrite:
            print(f"[{site}] already prepared ({out_dir}), skipping (use --overwrite)")
            continue
        files = map_files(root, site)
        if not files:
            raise FileNotFoundError(f"no satellite*.tif for site {site} under {root}")
        t0 = time.time()
        m = prepare_site(site, files, out_dir, cfg["map_prep"])
        size_mb = sum(p.stat().st_size for p in out_dir.glob("map_*.tif")) / 1e6
        print(f"[{site}] done in {time.time() - t0:.0f} s: {m['width']}x{m['height']} px, "
              f"EPSG:{m['epsg']}, {size_mb:.0f} MB -> {out_dir}")


if __name__ == "__main__":
    main()
