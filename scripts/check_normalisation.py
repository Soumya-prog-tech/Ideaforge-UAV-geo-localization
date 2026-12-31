"""Step-1 alignment check: normalise real UAV images and compare them with the map.

Usage:
    uv run python scripts/check_normalisation.py --site 01 06 08 --n 20 --gsd 0.6
    uv run python scripts/check_normalisation.py --site 01 --include-low-texture

For N images per site (spread along the flight; low-texture images skipped by default):
  - normalise with the true image-centre point, heading = phi1 (geoloc.normalize);
  - read the map for the same UTM grid (+- shift margin) via the PreparedMap reader;
  - save <name>_panels.jpg (UAV | map | 50 % blend) and <name>_checker.jpg (alternating
    map / UAV tiles) to outputs/normalisation/<site>/ (at the ground-truth position);
  - score: NCC of gradient-magnitude images, best shift within +-60 m;
  - convention test: the same score for wrong conventions (heading+180, -heading,
    heading+90, image flipped left-right). The right convention should win.
  - optional --heading-sweep D: also try heading offsets in [-D, +D] (2 deg steps) and
    report the offset with the highest NCC, per site and per flight-leg direction.
Writes outputs/normalisation/summary_<sites>.csv and prints the win-rate and shift tables.
Test-split sites are refused unless --confirm-test.

The work is done by the package (geoloc.eval.orientation.check_frame / heading_sweep_best with
the 5 CONVENTION_VARIANTS and grad_mag, geoloc.viz.align for the images); this script only adds
UAV-VisLoc I/O. Other datasets: geoloc.eval.orientation.check_orientation (notebooks/02).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from geoloc.eval.alignment import CONVENTION_VARIANTS as VARIANTS
from geoloc.eval.orientation import check_frame, heading_sweep_best, spread_rows
from geoloc.offline.map_store import PreparedMap
from geoloc.viz.align import checker, panels


def pick_images(meta: pd.DataFrame, site: str, n: int, include_low: bool) -> pd.DataFrame:
    """n images spread evenly along the flight (filename order)."""
    g = meta[meta.site == site].sort_values("filename")
    if not include_low:
        g = g[g.texture_tag != "low"]
    return spread_rows(g, n)


def score_image(img, r, cam, gsd, pm, margin_m) -> tuple[dict, dict]:
    """ncc_<variant> for the 5 conventions, with the correct one's shift (E/N m, |shift|,
    at_margin) right after ncc_correct; plus the correct variant's visuals."""
    rows, vis = check_frame(img, r, cam, pm, gsd, margin_m, variants=VARIANTS,
                            kinds=("grad_mag",), keep_visuals=True)
    rec = {}
    for x in rows:
        rec[f"ncc_{x['variant']}"] = x["peak"]
        if x["variant"] == "correct":
            rec.update(shift_e_m=x["shift_e_m"], shift_n_m=x["shift_n_m"], shift_m=x["shift_m"],
                       at_margin=x["at_margin"])
    return rec, vis


def save_visuals(out_dir: Path, name: str, vis: dict, tile_m=30.0):
    cv2.imwrite(str(out_dir / f"{name}_panels.jpg"),
                panels(vis["nv"], vis["map_rgb"], vis["map_valid"])[:, :, ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(out_dir / f"{name}_checker.jpg"), checker(vis, tile_m)[:, :, ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--site", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--gsd", type=float, default=0.6)
    ap.add_argument("--margin-m", type=float, default=60.0)
    ap.add_argument("--include-low-texture", action="store_true")
    ap.add_argument("--heading-sweep", type=float, default=0.0,
                    help="also search heading offsets within +-D deg (diagnostic)")
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    cameras = yaml.safe_load(open(cfg["uav_visloc"]["cameras"]))["cameras"]
    meta = pd.read_parquet(Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet")
    root = Path(cfg["paths"]["uav_visloc"])
    out_root = Path(cfg["paths"]["outputs"]) / "normalisation"

    rows = []
    for site in args.site:
        site_meta = meta[meta.site == site]
        if site_meta.empty:
            raise SystemExit(f"site {site}: no rows in the metadata table")
        if (site_meta.split == "test").any() and not args.confirm_test:
            raise SystemExit(f"site {site} is in the locked test split (use --confirm-test)")
        cam = cameras[site_meta.camera_id.iloc[0]]
        if not cam["calibrated"]:
            raise SystemExit(f"site {site}: camera {site_meta.camera_id.iloc[0]} is uncalibrated")
        pm = PreparedMap(Path(cfg["paths"]["maps"]) / site, kind="rgb")
        out_dir = out_root / site
        out_dir.mkdir(parents=True, exist_ok=True)

        for _, r in pick_images(meta, site, args.n, args.include_low_texture).iterrows():
            img = cv2.imread(str(root / site / "drone" / r.filename))[:, :, ::-1]
            rec = {"site": site, "name": r.filename, "texture_tag": r.texture_tag,
                   "agl": r.agl, "phi1": r.phi1}
            scores, vis = score_image(img, r, cam, args.gsd, pm, args.margin_m)
            rec.update(scores)
            save_visuals(out_dir, Path(r.filename).stem, vis)
            if args.heading_sweep > 0:
                rec.update(heading_sweep_best(img, r, cam, pm, args.gsd, args.margin_m,
                                              args.heading_sweep))
            nccs = {v: rec[f"ncc_{v}"] for v in VARIANTS}
            rec["winner"] = max(nccs, key=lambda v: -np.inf if np.isnan(nccs[v]) else nccs[v])
            rows.append(rec)
            print(f"{r.filename} [{r.texture_tag:6}] ncc correct={rec['ncc_correct']:.3f} "
                  f"best wrong={max(v for k, v in nccs.items() if k != 'correct'):.3f} "
                  f"shift={rec['shift_m']:5.1f} m -> winner {rec['winner']}", flush=True)

    df = pd.DataFrame(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    tag = "_".join(args.site)
    df.to_csv(out_root / f"summary_{tag}.csv", index=False)
    report(df)
    print(f"\nwrote {out_root}/summary_{tag}.csv and per-image visuals under {out_root}/<site>/")


def report(df: pd.DataFrame):
    print("\nConvention win rate (share of images where the variant has the highest NCC):")
    win = pd.crosstab(df.site, df.winner, normalize="index").reindex(columns=list(VARIANTS),
                                                                     fill_value=0)
    win.loc["all"] = df.winner.value_counts(normalize=True).reindex(list(VARIANTS), fill_value=0)
    print((win * 100).round(0).astype(int).to_string())

    print("\nMedian NCC peak per variant:")
    med = df.groupby("site")[[f"ncc_{v}" for v in VARIANTS]].median()
    med.loc["all"] = df[[f"ncc_{v}" for v in VARIANTS]].median()
    print(med.round(3).rename(columns=lambda c: c[4:]).to_string())

    print("\nBest shift for the correct convention (m):")
    sh = df.groupby("site").shift_m.describe(percentiles=[0.25, 0.5, 0.75, 0.9])
    sh.loc["all"] = df.shift_m.describe(percentiles=[0.25, 0.5, 0.75, 0.9])
    sh["at_margin"] = df.groupby("site").at_margin.sum()
    sh.loc["all", "at_margin"] = df.at_margin.sum()
    print(sh[["count", "25%", "50%", "75%", "90%", "max", "at_margin"]].round(1).to_string())

    if "sweep_offset_deg" in df:
        print("\nHeading sweep: offset added to phi1 that maximises NCC (deg), by site and leg"
              " (leg = phi2 rounded to 90 deg):")
        g = df.groupby(["site", "leg"])
        t = pd.DataFrame({"n": g.size(), "median_offset": g.sweep_offset_deg.median(),
                          "p25": g.sweep_offset_deg.quantile(0.25),
                          "p75": g.sweep_offset_deg.quantile(0.75),
                          "ncc_at_phi1": g.ncc_correct.median(), "ncc_at_best": g.sweep_ncc.median(),
                          "shift_at_best_m": g.sweep_shift_m.median()})
        print(t.round(2).to_string())


if __name__ == "__main__":
    main()
