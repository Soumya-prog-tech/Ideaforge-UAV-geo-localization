"""Simulate one location prior per image (uniform in area, 5 km disc, fixed seed).

Usage:
    uv run python scripts/make_priors.py                        # default dataset (thermal_uav)
    uv run python scripts/make_priors.py --dataset uav_visloc   # legacy: priors_uav_visloc.parquet

Needs the dataset's meta table (geoloc.eval.datasets) and the O1-prepared maps (for the effective
search area). UAV-VisLoc: one generator in filename order, as always. Thermal-UAV: options from
its profile (per-frame seeds, map thermal_uav_changsha). Same seed + same metadata -> identical
output.
"""

import argparse

from geoloc.eval.benchmark import load_config
from geoloc.eval.datasets import (DATASETS, load_meta, map_names, priors_options, priors_path,
                                  resolve_dataset)
from geoloc.eval.priors import make_priors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=list(DATASETS),
                    help="default: config benchmark.default_dataset (thermal_uav)")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, dataset=resolve_dataset(args.config, cli=args.dataset))
    meta = load_meta(cfg)
    p, opts = cfg["prior"], priors_options(cfg)
    priors = make_priors(meta, p["radius_m"], cfg["seed"], cfg["paths"]["maps"], p["mask_gsd_m"],
                         map_names=map_names(cfg, meta), **opts)
    out = priors_path(cfg)
    priors.to_parquet(out, index=False)
    print(f"wrote {out}: {len(priors)} priors, R = {p['radius_m']} m, seed = {cfg['seed']}, "
          f"options {opts or 'default (table order, centre lat/lon)'}")
    print(f"mean prior->truth distance = {priors.prior_dist_m.mean():.0f} m "
          f"({priors.prior_dist_m.mean() / p['radius_m']:.3f} R; uniform-in-area expects 0.667 R)")
    valid_areas = priors[priors.search_area_km2.notna()]
    if len(valid_areas):
        print("\neffective search area (prior disc on valid map), per site:")
        print(valid_areas.groupby("site")[["search_area_km2", "search_area_frac"]]
              .describe(percentiles=[0.5])[[("search_area_km2", "50%"), ("search_area_frac", "min"),
                                            ("search_area_frac", "50%"), ("search_area_frac", "max")]]
              .round(3).to_string())
    else:
        print("\n(effective search area skipped for unprepared sites)")


if __name__ == "__main__":
    main()
