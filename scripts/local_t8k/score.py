"""Stand-in for the organiser harness score.py (not in the repo): official sigma rule (problem statement v2).

    python score.py results.csv metadata.csv [--json out.json]

sigma = sqrt(8^2 + (3 * GSD)^2) m, GSD = max(alt, 100) / cam_fx (each image's own camera, as scoring.sigma.camera: dataset);
error = WGS84 geodesic distance to (lat_gtruth, lon_gtruth). Bands closed on the upper side: <=1 sigma +10, <=2 +6, <=4 +3, <=8 0,
beyond -20; no_match 0. Accuracy = points / (10 N) floored at 0; final = 60 x accuracy.
"""
import argparse
import json

import numpy as np
import pandas as pd
from pyproj import Geod

BANDS = [(1, 10), (2, 6), (4, 3), (8, 0)]
BEYOND = -20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("metadata")
    ap.add_argument("--json")
    a = ap.parse_args()
    meta = pd.read_csv(a.metadata)
    res = pd.read_csv(a.results)
    df = meta.merge(res, on="filename", how="left")
    df["status"] = df.status.fillna("no_match")
    gsd = np.maximum(df.alt, 100.0) / df.cam_fx
    df["sigma_m"] = np.sqrt(8.0 ** 2 + (3.0 * gsd) ** 2)
    ans = (df.status == "match") & df.lat.notna() & df.lon.notna()
    err = np.full(len(df), np.nan)
    if ans.any():
        _, _, d = Geod(ellps="WGS84").inv(df.lon_gtruth[ans].values, df.lat_gtruth[ans].values, df.lon[ans].values, df.lat[ans].values)
        err[ans.values] = d
    df["err_m"] = err
    df["err_sigma"] = df.err_m / df.sigma_m
    pts = np.zeros(len(df))
    for i in np.where(ans)[0]:
        e = df.err_sigma.iat[i]
        pts[i] = next((p for lim, p in BANDS if e <= lim), BEYOND)
    df["points"] = pts
    n = len(df)
    acc = max(pts.sum() / (10 * n), 0.0)
    band = pd.cut(df.alt, [0, 150, 250, 1e9], labels=["<150 m", "150-250 m", ">250 m"])
    out = {"images": n, "answered": int(ans.sum()), "answer_rate": round(ans.mean(), 4), "total_points": float(pts.sum()),
           "accuracy_score": round(acc, 4), "final_score_60": round(60 * acc, 3),
           "within_1sigma": int((ans & (df.err_sigma <= 1)).sum()), "sigma_1_2": int((ans & (df.err_sigma > 1) & (df.err_sigma <= 2)).sum()),
           "sigma_2_4": int((ans & (df.err_sigma > 2) & (df.err_sigma <= 4)).sum()), "sigma_4_8": int((ans & (df.err_sigma > 4) & (df.err_sigma <= 8)).sum()),
           "wrong_beyond_8sigma": int((ans & (df.err_sigma > 8)).sum()),
           "median_err_m_answered": round(float(np.nanmedian(df.err_m[ans])), 2) if ans.any() else None,
           "by_altitude": {str(k): {"n": int(len(g)), "score_60": round(60 * max(g.points.sum() / (10 * len(g)), 0), 2),
                                    "answered": int((g.status == "match").sum())} for k, g in df.groupby(band, observed=True)}}
    print(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        df.to_csv(a.json.replace(".json", "_per_image.csv"), index=False)


if __name__ == "__main__":
    main()
