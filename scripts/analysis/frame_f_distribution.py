#!/usr/bin/env python
"""Per-frame focal estimates (verify.frame_f's estimator, geoloc.verify.verify.estimate_frame_f) on PnP inlier dumps (UAVLOC_PNP_DUMP npz,
geoloc/verify/pnp_dump.py on analysis/calib-residuals): the answer candidate's inliers, undistorted pixels, PnP's K, the prior rotation,
the metadata altitude. CPU, seconds.

    PYTHONPATH=. python scripts/analysis/frame_f_distribution.py --set high=/path/pnp_dump/real --set d1=/path/pnp_dump/d1 [--out md]
Per set and AGL band: n frames, fallback rate (and reasons), and over the frames with an estimate the median / IQR of f_est / f_stated:
  prior    the shipped settings (sigma_f 2 %, min_inliers 30, min_spread 0.15)
  data     the same with sigma_f 50 % (what the correspondences say with the height prior alone; tilt is what separates f from h)
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from geoloc.verify.verify import FRAME_F_DEFAULTS, FRAME_F_WHY, estimate_frame_f

BANDS = {"high": [(0, 600), (600, 1200), (1200, 2000), (2000, 1e9)], "d1": [(0, 150), (150, 250), (250, 1e9)]}
WHY = {v: k for k, v in FRAME_F_WHY.items()}


def load(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    anchor = np.asarray(z["anchor_en"], float)
    X = np.c_[np.asarray(z["en"], float) - anchor, np.asarray(z["z"], float)]
    alt = float(z["alt"])
    R0 = np.asarray(z["R0"], float)
    tilt = float(np.degrees(np.arccos(np.clip(-R0[2, 2], -1, 1))))         # camera axis vs straight down (prior attitude)
    return {"pnp_in": {"uv": np.asarray(z["uv_und"], float), "X": X, "sel": np.ones(len(X), bool), "K": np.asarray(z["K_pnp"], float),
                       "R0": R0, "anchor": (0.0, 0.0), "h0": alt, "origin": (0.0, 0.0), "cfg": {}, "h_ref": alt,
                       "src_size": tuple(int(v) for v in z["size"])},
            "alt": alt, "tilt_deg": tilt, "filename": str(z["filename"])}


def run_set(folder: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(folder / "*.npz"))):
        d = load(Path(f))
        rec = {"filename": d["filename"], "alt": d["alt"], "tilt_deg": d["tilt_deg"]}
        for name, sf in (("prior", FRAME_F_DEFAULTS["sigma_f_frac"]), ("data", 0.5)):
            s, h, sig = estimate_frame_f(d["pnp_in"], {**FRAME_F_DEFAULTS, "enabled": True, "sigma_f_frac": sf})
            rec.update({f"{name}_ratio": 1 + s, f"{name}_h_ratio": h / d["alt"], f"{name}_why": WHY[int(sig["v_ff_why"])]})
        rec.update({"n": sig["v_ff_n"], "spread": sig["v_ff_spread"]})
        rows.append(rec)
    return pd.DataFrame(rows)


def summary(name: str, d: pd.DataFrame) -> list:
    lines = [f"## {name} (n {len(d)} frames)", "",
             "| band | n | fallback % (reasons) | prior: median f / f_stated [IQR] | data (sigma_f 50 %): median [IQR] | median tilt deg |",
             "|---|---|---|---|---|---|"]
    for lo, hi in BANDS.get(name, [(0, 1e9)]) + [(0, 1e9)]:
        s = d[(d.alt >= lo) & (d.alt < hi)]
        if s.empty:
            continue
        fb = s[s.prior_why != "ok"]
        reasons = ", ".join(f"{k} {v}" for k, v in fb.prior_why.value_counts().items())
        p, q = s.prior_ratio.dropna(), s.data_ratio.dropna()

        def mi(x):
            return f"{x.median():.4f} [{x.quantile(0.25):.4f}, {x.quantile(0.75):.4f}]" if len(x) else "-"
        band = "all" if (lo, hi) == (0, 1e9) else f"{lo:.0f}-{min(hi, 9999):.0f} m"
        lines.append(f"| {band} | {len(s)} | {100 * len(fb) / len(s):.1f} ({reasons or 'none'}) | {mi(p)} | {mi(q)} | {s.tilt_deg.median():.1f} |")
    return lines + [""]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="NAME=DUMP_FOLDER")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    lines = []
    for s in a.set:
        name, folder = s.split("=", 1)
        d = run_set(Path(folder))
        if a.out:
            d.to_parquet(a.out.with_name(f"{a.out.stem}_{name}.parquet"), index=False)
        lines += summary(name, d)
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        a.out.write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
