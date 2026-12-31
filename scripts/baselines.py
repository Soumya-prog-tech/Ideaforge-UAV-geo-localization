"""Sanity-baseline prediction files for the evaluation harness (all images, every split).

Usage:
    uv run python scripts/baselines.py        # -> outputs/baselines/{prior,truth_noise30,no_match}.csv

    prior          answer every image with its simulated prior       -> should score badly
    truth_noise30  truth + Gaussian noise, sigma 30 m per axis        -> ~+8 per image
    no_match       no_match everywhere (no coordinates)               -> exactly 0
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.eval.priors import offset_points
from geoloc.io.output import validate_predictions, write_predictions

NOISE_SIGMA_M = 30.0


def main():
    cfg = yaml.safe_load(open("configs/default.yaml"))
    proc = Path(cfg["paths"]["processed"])
    meta = pd.read_parquet(proc / "uav_visloc_meta.parquet").sort_values("filename")
    priors = pd.read_parquet(proc / "priors_uav_visloc.parquet").set_index("name")
    names = meta.filename.to_numpy()
    out = Path(cfg["paths"]["outputs"]) / "baselines"
    out.mkdir(parents=True, exist_ok=True)

    p = priors.loc[names]
    files = {"prior": pd.DataFrame({"name": names, "status": "matched",
                                    "latitude": p.prior_lat.to_numpy(),
                                    "longitude": p.prior_lon.to_numpy(), "confidence": 0.5})}

    rng = np.random.default_rng(cfg["seed"])
    de, dn = rng.normal(0, NOISE_SIGMA_M, (2, len(names)))  # metres east, north
    lat, lon = offset_points(meta.lat.to_numpy(), meta.lon.to_numpy(),
                             np.degrees(np.arctan2(de, dn)), np.hypot(de, dn))
    files["truth_noise30"] = pd.DataFrame({"name": names, "status": "matched", "latitude": lat,
                                           "longitude": lon, "confidence": 0.99})
    files["no_match"] = pd.DataFrame({"name": names, "status": "no_match", "latitude": np.nan,
                                      "longitude": np.nan, "confidence": 0.0})

    for name, df in files.items():
        validate_predictions(df, expected_names=names)
        write_predictions(df, out / f"{name}.csv")
        print("wrote", out / f"{name}.csv")


if __name__ == "__main__":
    main()
