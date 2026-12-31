"""Hypothesis B: are the coarse search's wrong answers water, low texture or no-data?
(geoloc/eval/failure.py; notebooks/05_failure_diagnosis.ipynb)

Usage:
    uv run python scripts/diagnose_decoys.py                       # the two thermal_quick runs
    uv run python scripts/diagnose_decoys.py --runs prior=outputs/benchmark/A/thermal_quick \
        whole=outputs/benchmark/B/thermal_quick

For every frame of each run: the map window (the query canvas footprint, n x cell) at each of
its top-10 peaks (candidates.parquet), at the true placement and at random allowed placements
(prior run: in the prior disc; whole-map run: anywhere on the valid map). Per window: texture,
share of no-data, distance to no-data, water share (water proxy). A window is low-texture
below the p10 of random whole-map windows of the same size. Writes outputs/diagnosis/decoys/
(windows.parquet, summary.csv) and prints the summary. No encoder; ~1 min (map rasters cached
in outputs/diagnosis/map_rasters_<gsd>m.npz).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from geoloc.eval import datasets as ds
from geoloc.eval import failure as fl
from geoloc.eval.coarse_replay import load_run
from geoloc.geometry.crs import latlon_to_utm
from geoloc.offline.features import load_feature_level, store_for
from geoloc.offline.map_store import PreparedMap

RUNS = {"prior": "outputs/benchmark/thermal_rgb_adapt_rot4_prior/thermal_quick",
        "whole": "outputs/benchmark/thermal_rgb_adapt_rot4_whole/thermal_quick"}


def run_windows(label: str, run, r: fl.MapRasters, epsg: int, k_random: int, rng) -> pd.DataFrame:
    """Window statistics of one run: top-10 peaks, truth, random allowed placements."""
    im = run.images.set_index("name")
    meta = pd.read_parquet(ds.meta_path(run.cfg)).set_index("filename")
    half = (im.query_cells * im.cell_m / 2).rename("half_m")
    rows = []
    c = run.candidates.merge(half, left_on="name", right_index=True)
    ce, cn, _ = latlon_to_utm(c.latitude.to_numpy(), c.longitude.to_numpy(), epsg=epsg)
    te, tn, _ = latlon_to_utm(im.lat.to_numpy(), im.lon.to_numpy(), epsg=epsg)
    truth = pd.DataFrame({"te": te, "tn": tn}, index=im.index)
    tt = truth.loc[c.name]
    rows.append(pd.DataFrame({"name": c.name.to_numpy(), "rank": c["rank"].to_numpy(),
                              "kind": "peak", "e": ce, "n": cn, "half_m": c.half_m.to_numpy(),
                              "err_m": np.hypot(ce - tt.te.to_numpy(), cn - tt.tn.to_numpy())}))
    rows.append(pd.DataFrame({"name": im.index, "rank": 0, "kind": "truth", "e": te, "n": tn,
                              "half_m": half.to_numpy(), "err_m": 0.0}))
    region = run.cfg["coarse"]["search"].get("region", "prior_disc")
    radius = float(run.cfg["prior"]["radius_m"])
    for name, row in im.iterrows():
        if region == "whole_map":
            pts = fl.random_valid_points(r, k_random, rng)
        else:
            pe, pn, _ = latlon_to_utm(row.prior_lat, row.prior_lon, epsg=epsg)
            pts = fl.random_valid_points(r, k_random, rng, centre=(float(pe), float(pn)),
                                         radius_m=radius)
        rows.append(pd.DataFrame({"name": name, "rank": -1, "kind": "random", "e": pts[:, 0],
                                  "n": pts[:, 1], "half_m": half[name], "err_m": np.nan}))
    w = pd.concat(rows, ignore_index=True)
    w = pd.concat([w, fl.window_stats(r, w.e, w.n, w.half_m)], axis=1)
    w["run"] = label
    w["day_night"] = w.name.map(meta.day_night)
    return w


def summarise(w: pd.DataFrame, texture_lo: float) -> pd.DataFrame:
    w = pd.concat([w, fl.classify(w, texture_lo)], axis=1)
    w["group"] = np.select(
        [(w.kind == "peak") & (w["rank"] == 1) & (w.err_m >= 100),
         (w.kind == "peak") & (w["rank"] == 1) & (w.err_m < 100),
         (w.kind == "peak") & (w["rank"] > 1) & (w.err_m >= 100), w.kind == "truth",
         w.kind == "random"],
        ["wrong top-1", "right top-1", "wrong rank 2-10", "truth", "random allowed"], "other")
    out = []
    for keys, g in w.groupby(["run", "group", "day_night"]):
        out.append({"run": keys[0], "group": keys[1], "day_night": keys[2], "n": len(g),
                    **{k: g[k].mean() for k in ("low_texture", "touches_nodata", "water", "any")},
                    "texture_med": g.texture.median(), "invalid_share_mean": g.invalid_share.mean(),
                    "dist_invalid_med_m": g.dist_invalid_m.median()})
    for keys, g in w.groupby(["run", "group"]):
        out.append({"run": keys[0], "group": keys[1], "day_night": "all", "n": len(g),
                    **{k: g[k].mean() for k in ("low_texture", "touches_nodata", "water", "any")},
                    "texture_med": g.texture.median(), "invalid_share_mean": g.invalid_share.mean(),
                    "dist_invalid_med_m": g.dist_invalid_m.median()})
    return pd.DataFrame(out), w


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[f"{k}={v}" for k, v in RUNS.items()],
                    help="label=run_dir pairs")
    ap.add_argument("--gsd", type=float, default=2.0, help="raster GSD (m)")
    ap.add_argument("--random", type=int, default=10, help="random allowed placements per frame")
    ap.add_argument("--out", default="outputs/diagnosis/decoys")
    args = ap.parse_args(argv)
    runs = {s.split("=", 1)[0]: load_run(s.split("=", 1)[1]) for s in args.runs}
    cfg = next(iter(runs.values())).cfg
    rng = np.random.default_rng(int(cfg["seed"]))
    m = ds.map_name(cfg, {"site": ""})
    pm = PreparedMap(Path(cfg["paths"]["maps"]) / m, kind="rgb", num_threads=8)
    grid = load_feature_level(store_for(cfg, m), 8.0)
    r = fl.rasters_for_grid(pm, grid, args.gsd, cache=f"outputs/diagnosis/map_rasters_{args.gsd:g}m.npz")
    print(f"map rasters {r.valid.shape} at {r.gsd_m:g} m; water-like cells "
          f"{r.water_cell[r.valid_cell >= 0.5].mean():.1%} of the valid map")
    w = pd.concat([run_windows(k, run, r, pm.epsg, args.random, rng) for k, run in runs.items()],
                  ignore_index=True)
    ref = fl.window_stats(r, *fl.random_valid_points(r, 4000, rng).T,
                          float(np.median(w.half_m)))
    texture_lo = float(np.nanquantile(ref.texture, 0.10))
    summary, w = summarise(w, texture_lo)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w.to_parquet(out / "windows.parquet", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(f"low-texture threshold (p10 of random whole-map windows): {texture_lo:.4f}")
    show = summary[summary.group != "other"].sort_values(["run", "day_night", "group"])
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(show.round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
