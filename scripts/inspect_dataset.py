"""Throwaway Stage-0 audit of UAV-VisLoc. Not pipeline code.

Usage:
    uv run python scripts/inspect_dataset.py meta      # CSV stats, yaw vs motion, containment
    uv run python scripts/inspect_dataset.py hist      # height histograms -> outputs/audit/
    uv run python scripts/inspect_dataset.py sift      # empirical scale/rotation/offset vs map
    uv run python scripts/inspect_dataset.py visual    # side-by-side PNGs -> outputs/audit/
"""

import glob
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from rasterio.windows import from_bounds

ROOT = Path("data/UAV_VisLoc")
OUT = Path("outputs/audit")
SITES = [f"{i:02d}" for i in range(1, 12)]
R_EARTH = 6371008.8
# SRTM 30 m ground elevation at one point near each site centre (one api.opentopodata.org query)
GROUND_SRTM = {"01": 10, "02": 10, "03": 3, "04": 3, "05": 1923, "06": 514, "07": 499,
               "08": 5, "09": 84, "10": 482, "11": 1782}


def load_meta() -> pd.DataFrame:
    dfs = []
    for s in SITES:
        df = pd.read_csv(ROOT / s / f"{s}.csv")
        df["site"] = s
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def map_files(site):
    return sorted(glob.glob(str(ROOT / site / "satellite*.tif")))


def site_bounds(site):
    bs = []
    for f in map_files(site):
        with rasterio.open(f) as d:
            bs.append(d.bounds)
    return (min(b.left for b in bs), min(b.bottom for b in bs),
            max(b.right for b in bs), max(b.top for b in bs))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial bearing, 0 = north, clockwise, degrees."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.degrees(np.arctan2(x, y))


def dist_m(lat1, lon1, lat2, lon2):
    p = np.radians((lat1 + lat2) / 2)
    dx = np.radians(lon2 - lon1) * np.cos(p) * R_EARTH
    dy = np.radians(lat2 - lat1) * R_EARTH
    return np.hypot(dx, dy)


def wrap(a):
    return (np.asarray(a) + 180) % 360 - 180


def cmd_meta():
    df = load_meta()
    print("columns per site:")
    for s in SITES:
        print(" ", s, list(pd.read_csv(ROOT / s / f"{s}.csv", nrows=0).columns))
    print("\n3 example rows per site (first, middle, last):")
    for s, g in df.groupby("site"):
        print(g.iloc[[0, len(g) // 2, -1]].drop(columns="site").to_string(index=False))
    print("\nper-site ranges:")
    cols = ["height", "Omega", "Kappa", "Phi1", "Phi2"]
    print(df.groupby("site")[cols].agg(["min", "median", "max"]).round(2).to_string())
    print("\nglobal ranges:", df[cols].agg(["min", "max"]).round(2).to_dict())
    print("abs(Omega) p50/p90/p99:", df.Omega.abs().quantile([.5, .9, .99]).round(2).tolist())
    print("abs(Kappa) p50/p90/p99:", df.Kappa.abs().quantile([.5, .9, .99]).round(2).tolist())

    print("\nconsecutive spacing / time / motion bearing vs yaw:")
    for s, g in df.groupby("site"):
        g = g.sort_values("num")
        lat, lon = g.lat.values, g.lon.values
        d = dist_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
        brg = bearing_deg(lat[:-1], lon[:-1], lat[1:], lon[1:])
        moving = d > 5
        row = dict(site=s, n=len(g), step_m_med=round(float(np.median(d)), 1),
                   step_m_p90=round(float(np.percentile(d, 90)), 1),
                   step_m_max=round(float(d.max()), 1))
        try:
            t = pd.to_datetime(g.date.str.strip(), format="%Y-%m-%dT%H:%M:%S")
            dt = t.diff().dt.total_seconds().values[1:]
            row.update(dt_s_med=float(np.median(dt)), dt_s_max=float(dt.max()),
                       first=str(t.iloc[0]), last=str(t.iloc[-1]))
        except Exception:
            row.update(date_raw=g.date.iloc[0])
        if "Phi1" in g:
            for c in ("Phi1", "Phi2"):
                diff = wrap(g[c].values[:-1] - brg)[moving]
                row[f"{c}-brg_med"] = round(float(np.median(diff)), 1)
                row[f"|{c}-brg|_p90"] = round(float(np.percentile(np.abs(diff), 90)), 1)
            row["Phi1-Phi2_med"] = round(float(np.median(np.abs(wrap(g.Phi1 - g.Phi2)))), 1)
        print(" ", row)

    print("\ncontainment (image lat/lon inside map bounds):")
    bounds = {s: site_bounds(s) for s in SITES}
    for s, g in df.groupby("site"):
        inside = {t: int(((g.lon >= b[0]) & (g.lon <= b[2]) & (g.lat >= b[1]) & (g.lat <= b[3])).sum())
                  for t, b in bounds.items()}
        print(f"  site {s}: n={len(g)} inside own map={inside[s]}  others="
              f"{ {t: v for t, v in inside.items() if v and t != s} }")
        if inside[s] < len(g):
            b = bounds[s]
            out = g[~((g.lon >= b[0]) & (g.lon <= b[2]) & (g.lat >= b[1]) & (g.lat <= b[3]))]
            print("    outside:", out[["filename", "lat", "lon"]].head(5).to_dict("records"))
    # distance of each image centre to nearest map edge (margin for footprint)
    print("\nmargin from image centre to own-map edge (m):")
    for s, g in df.groupby("site"):
        b = bounds[s]
        m = np.minimum.reduce([dist_m(g.lat, g.lon, g.lat, b[0]), dist_m(g.lat, g.lon, g.lat, b[2]),
                               dist_m(g.lat, g.lon, b[1], g.lon), dist_m(g.lat, g.lon, b[3], g.lon)])
        print(f"  {s}: min={m.min():.0f} median={np.median(m):.0f}")


def cmd_hist():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_meta()
    df["agl_est"] = df.height - df.site.map(GROUND_SRTM)
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, (s, g) in zip(axes.flat, df.groupby("site")):
        lo = min(g.height.min(), g.agl_est.min()) - 20
        hi = max(g.height.max(), g.agl_est.max()) + 20
        bins = np.linspace(lo, hi, 60)
        ax.hist(g.height, bins=bins, color="tab:blue", alpha=.7, label="height (CSV, ASL)")
        ax.hist(g.agl_est, bins=bins, color="tab:orange", alpha=.7, label="height - SRTM (AGL est.)")
        ax.set_title(f"site {s} (n={len(g)}), ground ~{GROUND_SRTM[s]} m")
        ax.set_xlabel("m")
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].hist(df.agl_est, bins=60, color="tab:orange")
    axes.flat[-1].set_title("all sites, AGL est.")
    fig.tight_layout()
    fig.savefig(OUT / "height_hist.png", dpi=110)
    print("wrote", OUT / "height_hist.png")
    print(df.groupby("site").agl_est.describe().round(0).to_string())


def read_map(site, lat, lon, half_m, out_px):
    """North-up RGB crop centred on (lat, lon), side 2*half_m, resampled to out_px x out_px."""
    dlat = np.degrees(half_m / R_EARTH)
    dlon = dlat / np.cos(np.radians(lat))
    bnds = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
    files = map_files(site)
    if len(files) == 1:
        with rasterio.open(files[0]) as d:
            w = from_bounds(*bnds, transform=d.transform)
            arr = d.read(window=w, out_shape=(3, out_px, out_px), boundless=True, fill_value=0)
    else:
        srcs = [rasterio.open(f) for f in files]
        res = (2 * dlon / out_px, 2 * dlat / out_px)
        arr, _ = merge(srcs, bounds=bnds, res=res, nodata=0)
        for d in srcs:
            d.close()
        arr = np.stack([cv2.resize(a, (out_px, out_px)) for a in arr[:3]])
    return np.ascontiguousarray(arr.transpose(1, 2, 0))


def read_drone(fname, width):
    s = fname[:2]
    img = cv2.imread(str(ROOT / s / "drone" / fname))[:, :, ::-1]
    h = round(img.shape[0] * width / img.shape[1])
    return cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)


def similarity(drone, mp):
    """SIFT + RANSAC similarity drone->map. Returns (scale, rot_deg, tx, ty, inliers) or None."""
    sift = cv2.SIFT_create(nfeatures=8000)
    g1 = cv2.cvtColor(drone, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(mp, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    k1, d1 = sift.detectAndCompute(clahe.apply(g1), None)
    k2, d2 = sift.detectAndCompute(clahe.apply(g2), None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None
    m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < 0.8 * b.distance]
    if len(good) < 8:
        return None
    p1 = np.float32([k1[a.queryIdx].pt for a in good])
    p2 = np.float32([k2[a.trainIdx].pt for a in good])
    A, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=8,
                                         maxIters=5000, confidence=0.999)
    if A is None:
        return None
    sc = float(np.hypot(A[0, 0], A[1, 0]))
    rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    c = np.array([drone.shape[1] / 2, drone.shape[0] / 2, 1.0])
    cx, cy = A @ c
    return sc, rot, float(cx), float(cy), int(inl.sum())


def cmd_sift(per_site=10, drone_w=1000, hfov_guess=53.0):
    """Estimate footprint, image rotation and centre offset by matching to the map.

    Guided: the drone image (drone_w px wide) and a north-up map crop are both resampled to
    the GSD predicted from AGL = height - GROUND_SRTM and hfov_guess; the map crop is 2x the
    predicted footprint width. A correct guess gives scale ~1.
    rot (image coords, y down): + = clockwise. rot == Phi1 means image top points along Phi1.
    """
    df = load_meta()
    rows = []
    for s, g in df.groupby("site"):
        idx = np.linspace(0, len(g) - 1, per_site + 2).round().astype(int)[1:-1]
        for _, r in g.iloc[idx].iterrows():
            agl = r.height - GROUND_SRTM[s]
            if agl < 50:  # on the ground (site 06 takeoff rows)
                continue
            foot_guess = 2 * agl * np.tan(np.radians(hfov_guess / 2))
            gsd = foot_guess / drone_w
            map_px = 2 * drone_w
            mp = read_map(s, r.lat, r.lon, foot_guess, map_px)
            dr = read_drone(r.filename, drone_w)
            res = similarity(dr, mp)
            row = dict(site=s, file=r.filename, agl=round(agl), ok=False)
            if res is not None:
                sc, rot, cx, cy, ninl = res
                foot_w = sc * gsd * drone_w
                off_e, off_n = (cx - map_px / 2) * gsd, -(cy - map_px / 2) * gsd
                phi1 = r.get("Phi1", np.nan)
                row.update(inl=ninl, scale=round(sc, 3), foot_w_m=round(foot_w),
                           hfov_deg=round(float(np.degrees(2 * np.arctan(foot_w / 2 / agl))), 1),
                           rot=round(rot, 1), phi1=round(phi1, 1),
                           rot_minus_phi1=round(float(wrap(rot - phi1)), 1),
                           off_m=round(float(np.hypot(off_e, off_n)), 1),
                           off_e=round(off_e, 1), off_n=round(off_n, 1),
                           ok=bool(ninl >= 20 and 0.6 < sc < 1.6))
            rows.append(row)
            print(row, flush=True)
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "sift_check.csv", index=False)
    ok = out[out.ok]
    print("\nper-site medians over confident matches (>=20 inliers, 0.6<scale<1.6):")
    print(ok.groupby("site")[["agl", "inl", "scale", "foot_w_m", "hfov_deg", "rot_minus_phi1", "off_m"]]
          .median().round(1).to_string())
    print("n confident per site:", out.groupby("site").ok.sum().to_dict())


def cmd_visual(per_site=3):
    """UAV image | map rotated so Phi1 is up (footprint-sized) | north-up context with yaw arrow.

    Footprint width = 2 * AGL * tan(HFOV/2), AGL = height - GROUND_SRTM, HFOV from argv (52).
    """
    hfov = float(sys.argv[2]) if len(sys.argv) > 2 else 52.0
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_meta()
    df = df[df.height - df.site.map(GROUND_SRTM) > 50]
    for s, g in df.groupby("site"):
        idx = np.linspace(0, len(g) - 1, per_site + 2).round().astype(int)[1:-1]
        fig, axes = plt.subplots(per_site, 3, figsize=(16, 3.9 * per_site))
        for row_ax, (_, r) in zip(axes, g.iloc[idx].iterrows()):
            agl = r.height - GROUND_SRTM[s]
            foot_w = 2 * agl * np.tan(np.radians(hfov / 2))
            dr = read_drone(r.filename, 900)
            dh, dw = dr.shape[:2]
            phi = r.Phi1 if "Phi1" in r and not np.isnan(r.Phi1) else 0.0
            # north-up crop large enough to rotate, then rotate so heading Phi1 points up
            n = 1200
            big = read_map(s, r.lat, r.lon, foot_w * 0.75, n)  # side 1.5*foot_w
            M = cv2.getRotationMatrix2D((n / 2, n / 2), phi, 1.0)  # +angle = CCW
            rot = cv2.warpAffine(big, M, (n, n))
            half_w, half_h = n / 3, n / 3 * dh / dw  # foot_w spans 2/3 of the crop
            crop = rot[int(n / 2 - half_h):int(n / 2 + half_h), int(n / 2 - half_w):int(n / 2 + half_w)]
            ctx = read_map(s, r.lat, r.lon, foot_w * 1.5, 900)
            row_ax[0].imshow(dr)
            row_ax[0].set_title(f"{r.filename}  h={r.height:.0f} ASL, AGL~{agl:.0f} m")
            row_ax[1].imshow(crop)
            row_ax[1].set_title(f"map rotated by Phi1={phi:.0f}°, {foot_w:.0f} m wide (HFOV {hfov:.0f}°)")
            row_ax[2].imshow(ctx)
            c = 450
            row_ax[2].add_patch(plt.Rectangle((c - 150, c - 150), 300, 300, fill=False, ec="yellow", lw=1.5))
            a = np.radians(phi)
            row_ax[2].arrow(c, c, 120 * np.sin(a), -120 * np.cos(a), color="red", width=4)
            row_ax[2].set_title("north-up x3 context; red = Phi1 (0=N, cw)" if phi else "north-up x3 (no yaw)")
            for ax in row_ax:
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(OUT / f"visual_site{s}.png", dpi=75)
        plt.close(fig)
        print("wrote", OUT / f"visual_site{s}.png")


if __name__ == "__main__":
    {"meta": cmd_meta, "hist": cmd_hist, "sift": cmd_sift, "visual": cmd_visual}[sys.argv[1]]()
