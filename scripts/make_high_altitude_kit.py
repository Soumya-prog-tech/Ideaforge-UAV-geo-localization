"""The high-altitude frames in the kit format, with a fake 5 km prior, for bench (configs/datasets/ideaforge_high.yaml).

    uv run python scripts/make_high_altitude_kit.py [--radius-m 5000] [--seed 0] [--src DIR --kit DIR --meta-out FILE]

--src / --kit / --meta-out (defaults: the local paths below) let another machine build the same kit from its own copy of the frames,
e.g. notebooks/kaggle/pprime_render_match_pair.ipynb from benzene-ir/pokhran-uav-geoloc (its metadata.csv has another prior: only lat_gtruth /
lon_gtruth and the file names are read for the draw, so the search centres come out the same).

The organiser's metadata.csv has lat_sc, lon_sc = the truth. Here each frame's search centre is the truth moved by a uniform draw in a
disc of --radius-m (azimuth U(0, 360), distance R sqrt(u)), seeded per file name from [seed, sha256(file name)]
(geoloc.eval.priors.sample_offsets_by_name: the same draw whatever the frame order or subset). The truth stays in lat_gtruth,
lon_gtruth (only the scoring reads it). Every other column is copied as written, rows keep the metadata.csv order.

Writes (read-only on data/high_altitude):
    data/high_altitude_kit/images            -> ../high_altitude/uav_images (a relative symlink: the frames are not copied)
    data/high_altitude_kit/metadata.csv      the fake-prior metadata (bench reads this one, not images/metadata.csv)
    data/processed/high_altitude_meta.parquet   filename, alt, alt_band (configs/serve/r3.yaml bands), region_group (500 m blocks),
                                                prior_az_deg, prior_dist_m, split (all frames dev: no held-out set for now)
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyproj import Transformer

from geoloc.eval.priors import offset_points, sample_offsets_by_name
from geoloc.io.high_altitude import band_of

SRC = Path("data/high_altitude/uav_images")
KIT = Path("data/high_altitude_kit")
META = Path("data/processed/high_altitude_meta.parquet")
BLOCK_M = 500.0
EPSG = 32642                      # UTM 42N, the zone of the patches


def region_groups(lat, lon, block_m: float = BLOCK_M) -> list[str]:
    """`E<i>_N<j>`: the block_m x block_m UTM block of each true position (frames of one block are near-duplicates)."""
    e, n = Transformer.from_crs(4326, EPSG, always_xy=True).transform(np.asarray(lon, float), np.asarray(lat, float))
    return [f"E{int(a // block_m)}_N{int(b // block_m)}" for a, b in zip(e, n)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--radius-m", type=float, default=5000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--src", type=Path, default=SRC, help="folder with the frames and metadata.csv (default %(default)s)")
    ap.add_argument("--kit", type=Path, default=KIT, help="output kit folder (default %(default)s)")
    ap.add_argument("--meta-out", type=Path, default=META, help="output meta table (default %(default)s)")
    a = ap.parse_args(argv)
    src, kit, meta_out = a.src, a.kit, a.meta_out
    raw = pd.read_csv(src / "metadata.csv", dtype=str, keep_default_na=False)
    tlat, tlon = raw.lat_gtruth.astype(float).to_numpy(), raw.lon_gtruth.astype(float).to_numpy()
    az, dist = sample_offsets_by_name(list(raw.filename), a.radius_m, a.seed)
    lat, lon = offset_points(tlat, tlon, az, dist)
    out = raw.copy()
    out["lat_sc"], out["lon_sc"] = [f"{v:.8f}" for v in lat], [f"{v:.8f}" for v in lon]
    kit.mkdir(parents=True, exist_ok=True)
    link = kit / "images"
    if not link.is_symlink():
        link.symlink_to(os.path.relpath((src / "images" if (src / "images").is_dir() else src).resolve(), kit.resolve()))
    out.to_csv(kit / "metadata.csv", index=False)
    bands = yaml.safe_load(Path("configs/serve/r3.yaml").read_text())["altitude_bands"]
    alt = raw.alt.astype(float).to_numpy()
    meta = pd.DataFrame({"filename": raw.filename, "alt": alt, "alt_band": band_of(alt, bands).astype(str),
                         "region_group": region_groups(tlat, tlon), "prior_az_deg": az, "prior_dist_m": dist, "split": "dev"})
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(meta_out, index=False)
    print(f"{len(out)} frames -> {kit}/metadata.csv (search centre: truth + uniform draw in a {a.radius_m / 1000:g} km disc, seed {a.seed}; "
          f"distance median {np.median(dist):.0f} m, max {dist.max():.0f} m), {meta_out} ({meta.region_group.nunique()} blocks of {BLOCK_M:g} m)")


if __name__ == "__main__":
    main()
