"""Ground slope and relief under each Pokhran DEV frame's footprint, from the Copernicus GLO-30 DEM: how much the flat-ground PnP
(rudra_v1, `geometry.height` unset) can lose on these frames, in the score's sigma.

    python scripts/analysis/dem_footprint_slopes.py --dem C:/Users/aryam/weights/dem_glo30/Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif

DEV FRAMES ONLY (the locked split, data/processed/pokhran_locked_split.parquet from scripts/ops/locked_split_table.py): the 122 test frames
are dropped before anything is read from their rows. Per frame: the camera at the true position (lat_gtruth, lon_gtruth) at alt above the
take-off DEM height (alt_takeoff_pt_dem), attitude from the metadata (official definition, geoloc.geometry.attitude, UTM grid convergence),
a 16 x 13 grid of pixels over the 320 x 256 frame (f = 0.985 x the stated f) ray-cast onto the DEM; a plane fitted to the hit points gives the
footprint's mean slope, the residual std its relief. Predicted flat-ground PnP bias = h_ground x sin(slope) (the simulation of
docs/DEM_SENSITIVITY_SIM.md: about this, on top of ~0.15 sigma of noise), h_ground = the camera height above the DEM at the nadir.

GLO-30 is a surface model (EGM2008 heights, 1 arc-second); the tile is sampled bilinearly in lat / lon. Label of every number:
`fitted on evaluation frames` (dev frames' true positions; used only to choose whether to turn the DEM on, a method choice).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from geoloc.geometry.attitude import rotation_world_to_camera_official  # noqa: E402

EPSG = 32642                            # UTM 42N (Pokhran, ~71.5 E)
W, H, NU, NV = 320, 256, 16, 13
F_STATED = (202.41 + 202.30) / 2


class LatLonDem:
    def __init__(self, path, smooth_px: float = 0.0):
        import rasterio
        from pyproj import Transformer
        with rasterio.open(path) as s:
            self.a = s.read(1).astype(np.float64)
            self.t = s.transform
        if smooth_px > 0:                                  # Gaussian low-pass (pixels of 1 arc-second): removes pixel noise, keeps slopes
            from scipy.ndimage import gaussian_filter
            self.a = gaussian_filter(self.a, smooth_px)
        self.to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)
        self.to_utm = Transformer.from_crs(4326, EPSG, always_xy=True)

    def z(self, e, n):
        lon, lat = self.to_ll.transform(np.asarray(e, float), np.asarray(n, float))
        col = (np.asarray(lon) - self.t.c) / self.t.a - 0.5
        row = (np.asarray(lat) - self.t.f) / self.t.e - 0.5
        c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
        fc, fr = col - c0, row - r0
        a = self.a
        return (a[r0, c0] * (1 - fc) * (1 - fr) + a[r0, c0 + 1] * fc * (1 - fr) + a[r0 + 1, c0] * (1 - fc) * fr
                + a[r0 + 1, c0 + 1] * fc * fr)


def convergence_deg(lat, lon):
    """UTM grid convergence (deg) for zone 42 (central meridian 69 E)."""
    return float(np.degrees(np.arctan(np.tan(np.radians(lon - 69.0)) * np.sin(np.radians(lat)))))


def wrap(a):
    return (float(a) + 180.0) % 360.0 - 180.0


def footprint(dem, row):
    f = 0.985 * F_STATED
    e0, n0 = dem.to_utm.transform(float(row.lon_gtruth), float(row.lat_gtruth))
    zc = float(row.alt_takeoff_pt_dem) + float(row.alt)
    C = np.array([e0, n0, zc])
    R = rotation_world_to_camera_official(float(row.yaw), wrap(row.pitch), wrap(row.roll), None,
                                          convergence_deg(float(row.lat_gtruth), float(row.lon_gtruth)))
    u, v = np.meshgrid(np.linspace(8, W - 8, NU), np.linspace(8, H - 8, NV))
    d = np.c_[(u.ravel() - W / 2) / f, (v.ravel() - H / 2) / f, np.ones(u.size)] @ R
    g_nadir = float(dem.z(e0, n0))
    t = (zc - g_nadir) / -d[:, 2]
    for _ in range(30):
        P = C + d * t[:, None]
        t = (zc - dem.z(P[:, 0], P[:, 1])) / -d[:, 2]
    P = C + d * t[:, None]
    A = np.c_[np.ones(len(P)), P[:, 0] - e0, P[:, 1] - n0]
    coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    resid = P[:, 2] - A @ coef
    slope = float(np.degrees(np.arctan(np.hypot(coef[1], coef[2]))))
    h_ground = zc - g_nadir
    sigma = float(np.hypot(8.0, 3.0 * max(float(row.alt), 100.0) / F_STATED))
    width = float(np.ptp(P[:, 0] - e0) if np.ptp(P[:, 0]) > np.ptp(P[:, 1]) else np.ptp(P[:, 1]))
    return {"filename": row.filename, "alt": float(row.alt), "h_ground": h_ground, "ground_minus_takeoff": g_nadir - float(row.alt_takeoff_pt_dem),
            "slope_deg": slope, "relief_std_m": float(resid.std()), "footprint_m": width, "sigma_m": sigma,
            "pred_bias_m": h_ground * np.sin(np.radians(slope)), "pred_bias_sigma": h_ground * np.sin(np.radians(slope)) / sigma}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dem", required=True)
    ap.add_argument("--metadata", default="data/high_altitude_kit/metadata.csv")
    ap.add_argument("--split", default="data/processed/pokhran_locked_split.parquet")
    ap.add_argument("--out", default="outputs/dem_slopes")
    ap.add_argument("--smooth-px", type=float, default=0.0, help="Gaussian sigma (DEM pixels) before sampling: a check against pixel noise")
    a = ap.parse_args(argv)
    sp = pd.read_parquet(REPO / a.split)
    dev = set(sp.loc[sp.split == "dev", "filename"])
    meta = pd.read_csv(REPO / a.metadata)
    meta = meta[meta.filename.isin(dev)].reset_index(drop=True)          # the test frames are dropped here, before any row is used
    if len(meta) != 378:
        sys.exit(f"expected 378 dev frames, got {len(meta)}")
    dem = LatLonDem(a.dem, a.smooth_px)
    df = pd.DataFrame([footprint(dem, r) for r in meta.itertuples()])
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"dev_footprints_smooth{a.smooth_px:g}.csv", index=False)
    df["band"] = pd.cut(df.alt, [0, 500, 1200, 5000], labels=["< 500 m", "500-1200 m", ">= 1200 m"], right=False)
    q = lambda s: s.quantile([0.5, 0.9]).round(2).tolist()  # noqa: E731
    print(f"{len(df)} dev frames, DEM smoothing {a.smooth_px:g} px; footprint width m p10/p50/p90 {df.footprint_m.quantile([0.1, 0.5, 0.9]).round(0).tolist()}")
    for name, g in [("all", df)] + list(df.groupby("band", observed=True)):
        print(f"{name:>11}: n {len(g):3d}  slope deg p50/p90 {q(g.slope_deg)}  relief m p50/p90 {q(g.relief_std_m)}  "
              f"pred bias sigma p50/p90 {q(g.pred_bias_sigma)}  >0.2 sigma {100 * (g.pred_bias_sigma > 0.2).mean():.0f} %  "
              f">0.5 sigma {100 * (g.pred_bias_sigma > 0.5).mean():.0f} %")
    print("ground under nadir minus take-off height (m) p10/p50/p90:", df.ground_minus_takeoff.quantile([0.1, 0.5, 0.9]).round(1).tolist())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
