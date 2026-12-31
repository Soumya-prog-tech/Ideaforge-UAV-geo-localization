"""Check the ideaforge attitude conventions against the satellite tile (geoloc/io/ideaforge.py, `conventions`).

Usage:
    uv run python scripts/check_ideaforge_conventions.py [--n 60] [--seed 0] [--out outputs/ideaforge_conventions]

For every candidate convention (pitch sign x roll sign x heading offset) each sampled frame is normalised
by the pipeline itself (geoloc.normalize.normalize_image: tilt rectified, north-up, centred on the drone
position, 1 m/px) and compared with the satellite tile rendered on the same raster. Score = normalised
cross-correlation of the gradient magnitudes over the frame's valid pixels (the notebook's measure: more
robust across thermal / optical than raw intensity), at the reported pose, no search.

The frames are random; the sign test uses frames tilted by more than --min-tilt degrees (the pitch and
roll signs only matter there). Only discrete choices are tested (no continuous parameter is fitted).
Prints the mean NCC per combination, per-axis marginals and the paired share of frames where a choice wins.
"""

import argparse
import itertools
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.warp import transform as warp_transform

from geoloc.io.thermal_uav import wrap_deg
from geoloc.normalize import normalize_image

GSD, SIZE = 1.0, 900            # m/px and px of the common raster (900 m: holds a 350 m frame's footprint)


def grad_mag(a: np.ndarray, valid: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    a = a.astype(np.float32).copy()
    a[~valid] = a[valid].mean() if valid.any() else 0
    g = cv2.GaussianBlur(a, (0, 0), sigma)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def ncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    if m.sum() < 500:
        return np.nan
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))


def sat_raster(src, transform, size: int, gsd: float) -> np.ndarray:
    """Grey satellite on the raster (output pixel -> UTM `transform`), pre-blurred to the raster's GSD."""
    cols, rows = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    e, n = transform * (cols, rows)
    sc, sr = ~src.transform * (e, n)
    r0, c0 = int(np.floor(sr.min())) - 2, int(np.floor(sc.min())) - 2
    h, w = int(np.ceil(sr.max())) - r0 + 3, int(np.ceil(sc.max())) - c0 + 3
    win = src.read([1, 2, 3], window=rasterio.windows.Window(c0, r0, w, h), boundless=True, fill_value=0)
    win = win.astype(np.float32).mean(0)
    win = cv2.GaussianBlur(win, (0, 0), max(gsd / src.res[0] / 2, 0.1))
    return cv2.remap(win, (sc - c0 - 0.5).astype(np.float32), (sr - r0 - 0.5).astype(np.float32), cv2.INTER_LINEAR)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-tilt", type=float, default=6.0)
    ap.add_argument("--min-roll", type=float, default=0.0, help="also require |tilt_roll_deg| above this (roll-sign test)")
    ap.add_argument("--offsets", type=int, nargs="+", default=[0, 90, 180, 270], help="heading offsets to try")
    ap.add_argument("--config", default="configs/datasets/ideaforge.yaml")
    ap.add_argument("--out", default="outputs/ideaforge_conventions")
    args = ap.parse_args(argv)

    ds = yaml.safe_load(open(args.config))
    cam = yaml.safe_load(open(ds["paths"]["cameras"]))["cameras"][ds["camera_id"]]
    meta = pd.read_parquet(ds["paths"]["out"])
    prep = Path(ds["paths"]["prepared"])
    tilt = np.hypot(meta.tilt_pitch_deg, meta.tilt_roll_deg)
    pool = meta[(tilt > args.min_tilt) & (meta.tilt_roll_deg.abs() > args.min_roll)]
    sample = pool.sample(min(args.n, len(pool)), random_state=args.seed)
    print(f"{len(sample)} frames tilted > {args.min_tilt} deg and |roll| > {args.min_roll} (of {len(meta)}), gsd {GSD} m/px, raster {SIZE} px")

    combos = list(itertools.product([-1, 1], [-1, 1], args.offsets))
    rows = []
    with rasterio.open(prep / "sat_rgb8.tif") as src:
        for k, (_, r) in enumerate(sample.iterrows()):
            img = cv2.imread(str(prep / r.path))
            (e,), (n,) = warp_transform("EPSG:4326", src.crs, [r.lon], [r.lat])
            wp, wr = wrap_deg(r.pitch_dji), wrap_deg(r.roll_dji)
            ref = None
            for ps, rs, off in combos:
                row = r.copy()
                row["tilt_pitch_deg"], row["tilt_roll_deg"] = ps * wp, rs * wr
                row["phi1"] = float(wrap_deg(r.yaw_dji + off - r.grid_convergence_deg))
                nv = normalize_image(img, row, cam, GSD, ds["utm_epsg"], centre_en=(e, n), size=(SIZE, SIZE))
                if ref is None:
                    ref = sat_raster(src, nv.transform, SIZE, GSD)
                    gref = None
                valid = cv2.erode(nv.valid.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                g = cv2.cvtColor(nv.image, cv2.COLOR_RGB2GRAY)
                s = ncc(grad_mag(g, valid), grad_mag(ref, np.ones_like(valid)), valid)
                rows.append(dict(filename=r.filename, pitch_sign=ps, roll_sign=rs, heading_offset=off, ncc=s))
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/{len(sample)}", flush=True)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scores.csv", index=False)

    tab = df.groupby(["pitch_sign", "roll_sign", "heading_offset"]).ncc.agg(["mean", "median", "count"]).round(4)
    print("\nmean NCC per combination (best first):")
    print(tab.sort_values("mean", ascending=False).to_string())
    for axis in ("pitch_sign", "roll_sign", "heading_offset"):
        print(f"\nmarginal over {axis}:")
        print(df.groupby(axis).ncc.mean().round(4).to_string())
    best = tab["mean"].idxmax()
    print(f"\nbest: pitch_sign {best[0]}, roll_sign {best[1]}, heading_offset {best[2]}")
    # paired wins of the best against each other combination
    piv = df.pivot_table(index="filename", columns=["pitch_sign", "roll_sign", "heading_offset"], values="ncc")
    wins = {c: float((piv[best] > piv[c]).mean()) for c in piv.columns if c != best}
    print("share of frames where the best beats each other combination: min "
          f"{min(wins.values()):.2f}, median {np.median(list(wins.values())):.2f}")
    second = tab["mean"].drop(best).idxmax()
    print(f"runner-up {second}: mean {tab['mean'][second]:.4f} vs {tab['mean'][best]:.4f}; best wins on "
          f"{wins[second]:.2f} of the frames")


if __name__ == "__main__":
    main()
