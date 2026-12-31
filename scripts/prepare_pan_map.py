"""Prepare Cartosat-3 scene B (data/reference-2/268234931) as the map site ideaforge_pan_b (configs/datasets/ideaforge_pan.yaml).

    uv run python scripts/prepare_pan_map.py stretch    # 1-band uint16 -> data/processed/ideaforge_pan/sat_rgb8.tif (8 bit, the same value in 3 bands)
    uv run python scripts/prepare_pan_map.py map        # O1 (geoloc.offline.map_prep, unchanged) -> data/processed/maps/ideaforge_pan_b
    uv run python scripts/prepare_pan_map.py limits     # print the stretch limits only (no write)

The one new step is `stretch`: ONE pair of limits (satellite.stretch_percentiles, 2-98 %) from the exact histogram of the scene's valid pixels
(the scan cache of scripts/inspect_reference2.py; computed here if missing), nodata 0 stays 0, valid pixels map to 1..255. The scene is written
three times (R = G = B) so that map_prep needs no change: its gray map (Rec.601, weights summing to 1) is the value itself. `map` is
geoloc.io.ideaforge.prepare_map on this profile. Never touches the old site (ideaforge_small_sat) or its store.
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

from geoloc.io import reference2 as r2
from geoloc.io.ideaforge import prepare_map

CFG = "configs/datasets/ideaforge_pan.yaml"


def log(m):
    print(f"[pan map] {m}", flush=True)


def limits(ds_cfg: dict) -> tuple[float, float]:
    sat = ds_cfg["satellite"]
    cache = Path(sat["histogram"])
    if cache.exists():
        hist = np.load(cache)["hist"]
    else:
        log(f"no histogram at {cache}: scanning {ds_cfg['paths']['sat']}")
        hist = r2.scan_map(ds_cfg["paths"]["sat"], 16)[0]
    return r2.histogram_limits(hist, tuple(sat["stretch_percentiles"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stretch", "map", "limits"])
    ap.add_argument("--config", default=CFG, help="the dataset profile (configs/datasets/ideaforge_pan[_s1|_s2].yaml): its satellite.stretch_percentiles / stretch_gamma, paths.prepared and paths.map_dir")
    a = ap.parse_args()
    ds = yaml.safe_load(open(a.config))
    if a.cmd in ("stretch", "limits"):
        lo, hi = limits(ds)
        log(f"stretch limits {ds['satellite']['stretch_percentiles']} %, gamma {ds['satellite'].get('stretch_gamma', 1.0)}: lo {lo:.0f}, hi {hi:.0f} (counts)")
        if a.cmd == "stretch":
            out = Path(ds["paths"]["prepared"]) / "sat_rgb8.tif"
            r2.stretch_to_rgb8(ds["paths"]["sat"], out, lo, hi, log=log, gamma=float(ds["satellite"].get("stretch_gamma", 1.0)))
            log(f"wrote {out} ({out.stat().st_size / 1e9:.1f} GB)")
    else:
        prepare_map(ds)


if __name__ == "__main__":
    main()
