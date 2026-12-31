"""O3/O4: encode prepared maps into dense DINOv2 feature grids (one per cell size).

Usage:
    uv run python scripts/encode_map.py --site 06              # one site, all levels
    uv run python scripts/encode_map.py --all                  # every dev site with a map
    uv run python scripts/encode_map.py --site 06 --cells 16   # one level only
    uv run python scripts/encode_map.py --site thermal_uav_changsha --cells 4 8 16 --map-kind gray
    uv run python scripts/encode_map.py --site thermal_uav_changsha --cells 8 16 --projection none

Reads data/processed/maps/<site>/ (O1: scripts/preprocess_map.py, or
python -m geoloc.io.thermal_uav prepare-map) and writes the store
geoloc.offline.features.store_dir(site, map_kind) (<paths.map_store>/<site>/ for rgb,
<site>__gray/ for gray; with --projection none the same name + __nopca, 384-d, no PCA): <level>_{features,valid,valid_frac}.npy + manifest.json.
Levels default to geoloc.coarse.levels.encoding_levels (coarse.levels_m unless
features.cell_sizes_m overrides it), the map kind to features.map_kind. New levels are merged
into an existing manifest; levels it already has are skipped unless --overwrite. Test-split
sites (UAV-VisLoc) are refused unless --confirm-test.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

from geoloc.coarse.levels import encoding_levels
from geoloc.offline.features import (MAP_KINDS, PROJECTIONS, Dinov2Encoder, available_levels, store_dir,
                                     write_feature_grids)
from geoloc.offline.map_store import PreparedMap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--site", nargs="+")
    g.add_argument("--all", action="store_true", help="all dev sites with a prepared map")
    ap.add_argument("--cells", nargs="+", type=float,
                    help="cell sizes in m (default: coarse.levels_m, or features.cell_sizes_m)")
    ap.add_argument("--map-kind", choices=MAP_KINDS, help="map to encode (default: features.map_kind)")
    ap.add_argument("--projection", choices=PROJECTIONS,
                    help="pca: 384 -> features.pca_dim | none: keep the 384-d tokens, into <site>__nopca "
                         "(default: features.projection)")
    ap.add_argument("--store", help="output root (default: config paths.map_store)")
    ap.add_argument("--preprocess", help="features.preprocess as a YAML mapping, e.g. '{local_norm: clahe, size_patches: 1}' (default: none); use a separate --store per setting")
    ap.add_argument("--overwrite", action="store_true", help="re-encode levels already in the store")
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    fcfg = dict(cfg["features"])
    kind = args.map_kind or fcfg.get("map_kind", "rgb")
    fcfg["map_kind"] = kind
    projection = args.projection or fcfg.get("projection", "pca")
    fcfg["projection"] = projection
    if args.preprocess:
        fcfg["preprocess"] = yaml.safe_load(args.preprocess)
    cells = [float(c) for c in args.cells] if args.cells else encoding_levels(cfg, warn=print)
    # The dev/test split of the legacy UAV-VisLoc sites; without that table (Thermal-UAV only) no site is "test".
    meta_path = Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet"
    split = (pd.read_parquet(meta_path).groupby("site").split.first() if meta_path.exists()
             else pd.Series(dtype=object))
    maps_root = Path(cfg["paths"]["maps"])
    store = Path(args.store or cfg["paths"]["map_store"])
    sites = (sorted(s for s in split.index if split[s] == "dev"
                    and (maps_root / s / "manifest.json").exists()) if args.all else args.site)
    for s in sites:
        if split.get(s) == "test" and not args.confirm_test:
            raise SystemExit(f"site {s} is in the locked test split (use --confirm-test)")
        if not (maps_root / s / "manifest.json").exists():
            raise SystemExit(f"site {s}: no prepared map in {maps_root / s}")
    print(f"levels {[f'{c:g}' for c in cells]} m, map kind {kind}, projection {projection}")

    import torch
    enc = Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])
    desc = enc.describe(fcfg["model"])
    print(f"model {desc['name']} on {desc['device']} (fp16={desc['fp16']}), weights "
          f"{desc['weights_file']}")
    t_all = time.time()
    for s in sites:
        out = store_dir(s, kind, store, projection)
        have = available_levels(out)
        todo = cells if args.overwrite else [c for c in cells if c not in have]
        if not todo:
            print(f"site {s}: {out} already has {[f'{c:g}' for c in cells]} m, skipping "
                  "(use --overwrite)")
            continue
        kept = [c for c in have if c not in todo]
        print(f"site {s}: encoding {[f'{c:g}' for c in todo]} m -> {out}"
              + (f" (keeping {[f'{c:g}' for c in kept]} m)" if kept else ""))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        man = write_feature_grids(PreparedMap(maps_root / s, kind=kind,
                                              num_threads=fcfg["read_threads"]), enc, fcfg, out,
                                  desc, cell_sizes=todo, seed=cfg["seed"], overwrite=args.overwrite)
        size = sum(lv["bytes"] for lv in man["levels"] if float(lv["cell_m"]) in todo)
        vram = (f", peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"
                if torch.cuda.is_available() else "")
        print(f"site {s}: {time.time() - t:.0f} s, {size / 2**20:.0f} MiB{vram} -> {out}")
    print(f"done in {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
