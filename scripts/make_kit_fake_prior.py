"""Any kit folder -> a kit with a fake 5 km search centre (as scripts/make_high_altitude_kit.py, any source; used for d1).

    python scripts/make_kit_fake_prior.py --src data/d1/images --out data/d1_kit --meta-out data/processed/d1_kit_meta.parquet

Search centre = truth moved by a uniform draw in a --radius-m disc, seeded per file name (geoloc.eval.priors, --seed). images/ is a
relative symlink to --src; metadata.csv is written next to it. Split table: filename, alt, split (all dev).
"""
import argparse
import os
from pathlib import Path

import pandas as pd

from geoloc.eval.priors import offset_points, sample_offsets_by_name

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--meta-out", required=True)
ap.add_argument("--radius-m", type=float, default=5000.0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
src, out = Path(a.src), Path(a.out)
raw = pd.read_csv(src / "metadata.csv", dtype=str, keep_default_na=False)
az, dist = sample_offsets_by_name(list(raw.filename), a.radius_m, a.seed)
lat, lon = offset_points(raw.lat_gtruth.astype(float).to_numpy(), raw.lon_gtruth.astype(float).to_numpy(), az, dist)
o = raw.copy()
o["lat_sc"], o["lon_sc"] = [f"{v:.8f}" for v in lat], [f"{v:.8f}" for v in lon]
out.mkdir(parents=True, exist_ok=True)
link = out / "images"
if not link.is_symlink():
    link.symlink_to(os.path.relpath(src.resolve(), out.resolve()))
o.to_csv(out / "metadata.csv", index=False)
Path(a.meta_out).parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"filename": raw.filename, "alt": raw.alt.astype(float), "split": "dev"}).to_parquet(a.meta_out, index=False)
print(f"{len(o)} frames -> {out}/metadata.csv (fake centre, {a.radius_m:g} m disc, seed {a.seed})")
