"""Convert the ideaforge d1 frames to the kit's dataset format, with an honest search centre (submission plan).

    .venv/bin/python scripts/make_kit_devset.py [--out submission/devset]                       # the 377 dev frames
    .venv/bin/python scripts/make_kit_devset.py --split test --confirm-test --out submission/testset   # the 123 held-out frames

Writes <out>/images/<file>.png (copies of the raw 16-bit frames, distortion NOT removed) and <out>/metadata.csv with the columns
of interface/metadata.schema.json, including lat_gtruth / lon_gtruth (the UAV GPS, for scoring only: serve never receives them).
lat_sc / lon_sc are NOT the truth (in the shipped d1 csv they are equal to it): each is the truth moved by a seeded uniform draw in
a disc of --radius-m (default 5000), azimuth ~ U(0, 360), distance = R sqrt(u), seeded from [seed, sha256(file name)] (geoloc.eval.priors),
so a frame's search centre is the same in any subset or order.
The held-out split (123 frames) is refused without --confirm-test: it is evaluation only, no choice may be made from its result.
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

from geoloc.eval.priors import offset_points, sample_offsets_by_name

COLUMNS = ["filename", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll",
           "cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--root", default="data/d1")
    ap.add_argument("--meta", default="data/processed/ideaforge_meta.parquet")
    ap.add_argument("--out", default="submission/devset")
    ap.add_argument("--radius-m", type=float, default=5000.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.split == "test" and not a.confirm_test:
        raise SystemExit("the held-out split needs --confirm-test (evaluation only, nothing may be tuned on it)")
    meta = pd.read_parquet(a.meta)
    keep = set(meta[meta.split == a.split].filename)
    raw = pd.read_csv(Path(a.root) / "images" / "metadata.csv")
    raw = raw[raw.filename.isin(keep)].sort_values("filename").reset_index(drop=True)
    az, dist = sample_offsets_by_name(list(raw.filename), a.radius_m, a.seed)
    raw["lat_sc"], raw["lon_sc"] = offset_points(raw.lat_gtruth, raw.lon_gtruth, az, dist)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for fn in raw.filename:
        shutil.copyfile(Path(a.root) / "images" / fn, out / "images" / fn)
    raw[COLUMNS].to_csv(out / "metadata.csv", index=False)
    print(f"{len(raw)} {a.split} frames -> {out}  (search centre: truth + uniform draw in a {a.radius_m / 1000:g} km disc, seed {a.seed})")


if __name__ == "__main__":
    main()
