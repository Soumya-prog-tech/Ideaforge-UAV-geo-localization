"""Build an input folder for geoloc.cli from UAV-VisLoc (dev split by default).

Usage:
    uv run python scripts/export_queries.py --site 06 --every 3 --out outputs/cli_inputs/06_every3
    uv run python -m geoloc.cli data/UAV_VisLoc/06 outputs/cli_inputs/06_every3 outputs/cli/06.csv
    uv run python scripts/evaluate.py --pred outputs/cli/06.csv --split dev --names-from-pred

Writes <out>/queries.csv (geoloc/io/queries.py format: the simulated prior from
data/processed/priors_uav_visloc.parquet, AGL from the DEM, heading = phi1, camera_id) and
<out>/images/ (hard links to the dataset JPEGs, copies if linking fails). The truth is NOT
written into the input folder; evaluate the output with scripts/evaluate.py.
Test-split sites are refused unless --confirm-test.
"""

import argparse
import os
import shutil
from pathlib import Path

import pandas as pd
import yaml

from geoloc.io.queries import write_queries
from geoloc.io.uav_visloc import drone_image_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--site", nargs="+", required=True)
    ap.add_argument("--every", type=int, default=1, help="every N-th frame per site")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    proc, root = Path(cfg["paths"]["processed"]), Path(cfg["paths"]["uav_visloc"])
    meta = pd.read_parquet(proc / "uav_visloc_meta.parquet")
    priors = pd.read_parquet(proc / "priors_uav_visloc.parquet")
    rows = meta[meta.site.isin(args.site)]
    if (rows.split == "test").any() and not args.confirm_test:
        ap.error("test-split sites are locked: pass --confirm-test only for final reports")
    for f in cfg["eval"]["exclude_flags"]:
        rows = rows[~rows["flags"].str.split("|").apply(lambda fl, f=f: f in fl)]
    rows = pd.concat([g.sort_values("filename").iloc[::args.every]
                      for _, g in rows.groupby("site", sort=True)])
    if args.limit:
        rows = rows.head(args.limit)
    rows = rows.merge(priors[["name", "prior_lat", "prior_lon"]], left_on="filename",
                      right_on="name", how="inner")
    q = pd.DataFrame({"name": rows.filename, "prior_lat": rows.prior_lat,
                      "prior_lon": rows.prior_lon, "agl": rows.agl, "heading": rows.phi1,
                      "camera_id": rows.camera_id, "modality": "EO"})
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for site, name in zip(rows.site, rows.filename):
        dst = out / "images" / name
        if not dst.exists():
            src = drone_image_path(root, site, name)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
    print(f"wrote {write_queries(q, out)} and {len(q)} images")


if __name__ == "__main__":
    main()
