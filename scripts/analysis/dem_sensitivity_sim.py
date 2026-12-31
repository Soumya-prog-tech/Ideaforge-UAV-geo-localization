"""DEM sensitivity of the PnP answer, by simulation (no real frames): flat ground vs `geometry.height: dem_agl` with an exact DEM and with
a DEM that is slightly wrong.

    python scripts/analysis/dem_sensitivity_sim.py [--frames 150] [--workers 6] [--out outputs/dem_sim]

Per frame: a camera over a synthetic terrain (flat, a planar slope, dunes, dunes on a slope), yaw uniform, pitch / roll N(0, 3 deg), 40
matched pixels spread over the 320 x 256 frame, ray-cast onto the true terrain, 0.5 px noise, metadata attitude off by 0.5 deg in a random
direction. The same frame (pixels, noise, prior) is then solved with geoloc.verify.pnp.solve_pnp once per VARIANT, differing only in the
ground heights z_i and the height reference handed to the solve, exactly as geoloc.verify.pnp.apply_pnp builds them:
    flat     z_i = 0 (the take-off level), h_ref = alt
    dem_*    z_i = DEM(E_i, N_i) - H_takeoff, h_ref = alt + H_takeoff - DEM(anchor)   (geoloc.geometry.dem_height)
DEM variants are sampled with the repo's DemSurface (bilinear between grid nodes) from a grid of the true terrain with the listed errors:
node noise (GLO-30's vertical error), a vertical bias (= a take-off height error of the opposite sign), a horizontal shift
(misregistration), a coarser grid (90 m), and a long-wavelength tilt error. A failed solve (a fixed rule fires) falls back to the anchor
answer, as the pipeline does: the true ground point under the pixel where the PRIOR attitude puts the nadir.

Camera: the Pokhran kit's intrinsics as served by rudra_v1 (f = 0.985 x (202.41 + 202.30) / 2, undistorted pinhole, 320 x 256);
the solve's K equals the true K, so focal errors are not part of this study. Score: sigma = sqrt(8^2 + (3 GSD)^2), GSD = alt / the stated f,
points +10 / 6 / 3 / 0 within 1 / 2 / 4 / 8 sigma, -20 beyond (configs/serve/r3.yaml). This is the PnP step's error alone: the real
pipeline adds matching and map errors on top.

Test-set rule: nothing here comes from Pokhran frames (the camera constants are the kit's stated values; attitude and altitude spreads
are generic); results are `clean`.
"""

import argparse
import itertools
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from geoloc.geometry.attitude import rotation_world_to_camera_official  # noqa: E402
from geoloc.geometry.camera import intrinsics_from_focal  # noqa: E402
from geoloc.geometry.dem_height import DemSurface  # noqa: E402
from geoloc.verify.pnp import DEFAULTS, solve_pnp  # noqa: E402

F_STATED = (202.41 + 202.30) / 2
F = 0.985 * F_STATED
W, H = 320, 256
K = intrinsics_from_focal(F, W, H)
N_PTS, NOISE_PX, ATT_ERR_DEG, TILT_SD_DEG = 40, 0.5, 0.5, 3.0
H_TAKEOFF = 250.0                       # an absolute take-off elevation (m); the DEM is absolute, the solve subtracts H_takeoff

TERRAINS = {                            # name: (slope deg, dune height std m)
    "flat": (0.0, 0.0),
    "slope 0.5": (0.5, 0.0),
    "slope 1": (1.0, 0.0),
    "slope 2": (2.0, 0.0),
    "dunes 5 m": (0.0, 5.0),
    "dunes 15 m + slope 0.5": (0.5, 15.0),
}
ALTS = (300.0, 800.0, 1500.0)
VARIANTS = {                            # name: None = flat ground; "exact" = the true terrain; else grid DEM settings
    "flat": None,
    "dem exact": "exact",
    "dem 30 m, noise 2 m": {"res": 30, "noise": 2.0},
    "dem noise 5 m": {"res": 30, "noise": 5.0},
    "dem 90 m grid": {"res": 90, "noise": 2.0},
    "dem bias +10 m": {"res": 30, "noise": 2.0, "bias": 10.0},
    "dem bias +30 m": {"res": 30, "noise": 2.0, "bias": 30.0},
    "dem bias -30 m": {"res": 30, "noise": 2.0, "bias": -30.0},
    "dem shift 30 m": {"res": 30, "noise": 2.0, "shift": 30.0},
    "dem shift 60 m": {"res": 30, "noise": 2.0, "shift": 60.0},
    "dem shift 120 m": {"res": 30, "noise": 2.0, "shift": 120.0},
    "dem tilt err 0.2": {"res": 30, "noise": 2.0, "tilt": 0.2},
    "dem tilt err 0.5": {"res": 30, "noise": 2.0, "tilt": 0.5},
}
BANDS = ((1, 10), (2, 6), (4, 3), (8, 0))


def points(err_sigma):
    for edge, p in BANDS:
        if err_sigma <= edge:
            return p
    return -20


def sigma_m(alt):
    return float(np.hypot(8.0, 3.0 * max(alt, 100.0) / F_STATED))


class Terrain:
    """Absolute elevation z(E, N) = H_TAKEOFF + G + slope plane + three sinusoidal dune trains (total std = dunes)."""

    def __init__(self, slope_deg, dunes, rng):
        self.g = H_TAKEOFF + rng.uniform(-20, 20)
        th = rng.uniform(0, 2 * np.pi)
        self.sx, self.sy = np.tan(np.radians(slope_deg)) * np.cos(th), np.tan(np.radians(slope_deg)) * np.sin(th)
        self.waves = []
        if dunes > 0:
            for _ in range(3):
                a = rng.uniform(0, np.pi)
                self.waves.append((dunes * np.sqrt(2 / 3), np.cos(a), np.sin(a), rng.uniform(150, 600), rng.uniform(0, 2 * np.pi)))

    def z(self, e, n):
        e, n = np.asarray(e, float), np.asarray(n, float)
        out = self.g + self.sx * e + self.sy * n
        for amp, ux, uy, lam, ph in self.waves:
            out = out + amp * np.sin(2 * np.pi * (ux * e + uy * n) / lam + ph)
        return out


def cast(C, d, terr, iters=30):
    """Ground points where the world rays d (N, 3) from C hit the terrain (fixed-point on the ray parameter)."""
    t = (C[2] - terr.z(C[0], C[1])) / -d[:, 2]
    for _ in range(iters):
        P = C + d * t[:, None]
        t = (C[2] - terr.z(P[:, 0], P[:, 1])) / -d[:, 2]
    return C + d * t[:, None]


def rays(R, uv):
    """World directions of pixels uv under the world -> camera rotation R."""
    d = np.c_[(uv - K[:2, 2]) / F, np.ones(len(uv))]
    return d @ R


def grid_dem(terr, half, spec, rng):
    res = float(spec["res"])
    e = np.arange(-half, half + res, res)
    n = e[::-1]
    E, N = np.meshgrid(e, n)
    sh = spec.get("shift", 0.0)
    a = rng.uniform(0, 2 * np.pi)
    data = terr.z(E - sh * np.cos(a), N - sh * np.sin(a))                   # the DEM shows the terrain displaced by `shift`
    data = data + rng.normal(0, spec.get("noise", 0.0), data.shape) + spec.get("bias", 0.0)
    if spec.get("tilt"):
        b = rng.uniform(0, 2 * np.pi)
        data = data + np.tan(np.radians(spec["tilt"])) * (np.cos(b) * E + np.sin(b) * N)
    tr = SimpleNamespace(a=res, c=e[0] - res / 2, e=-res, f=n[0] + res / 2)
    return DemSurface(data, tr)


def run_cell(args):
    terrain_name, alt_agl, n_frames, seed = args
    slope, dunes = TERRAINS[terrain_name]
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_frames):
        terr = Terrain(slope, dunes, rng)
        g0 = float(terr.z(0.0, 0.0))
        C = np.array([0.0, 0.0, g0 + alt_agl])
        alt = C[2] - H_TAKEOFF                                            # metadata altitude: above the take-off point
        yaw, pitch, roll = rng.uniform(0, 360), rng.normal(0, TILT_SD_DEG), rng.normal(0, TILT_SD_DEG)
        R_true = rotation_world_to_camera_official(yaw, pitch, roll)
        u = rng.normal(size=3)
        de = ATT_ERR_DEG * u / np.linalg.norm(u)
        R0 = rotation_world_to_camera_official(yaw + de[0], pitch + de[1], roll + de[2])
        uv_true = np.c_[rng.uniform(5, W - 5, N_PTS), rng.uniform(5, H - 5, N_PTS)]
        X = cast(C, rays(R_true, uv_true), terr)
        uv = uv_true + rng.normal(0, NOISE_PX, uv_true.shape)
        # the anchor answer: the true ground point under the pixel where the prior attitude puts the nadir
        nad = R0 @ np.array([0.0, 0.0, -1.0])
        p = nad[:2] / nad[2] * F + K[:2, 2]
        Xa = cast(C, rays(R_true, p[None]), terr)[0]
        anchor = (Xa[0], Xa[1])
        err_anchor = float(np.hypot(Xa[0] - C[0], Xa[1] - C[1]))
        sig = sigma_m(alt)
        half = 1.6 * alt_agl + 600
        for vname, spec in VARIANTS.items():
            if spec is None:
                z, h_ref = np.zeros(N_PTS), alt
            else:
                dem = terr if spec == "exact" else grid_dem(terr, half, spec, rng)
                hz = dem.z if spec == "exact" else dem.height
                z = np.asarray(hz(X[:, 0], X[:, 1]), float) - H_TAKEOFF
                h_ref = alt + H_TAKEOFF - float(hz(anchor[0], anchor[1]))
            Xs = np.c_[X[:, 0] - anchor[0], X[:, 1] - anchor[1], z]
            r = solve_pnp(uv, Xs, K, R0, anchor, alt, anchor, dict(DEFAULTS), h_ref=h_ref)
            ok = r.status == "ok"
            err = float(np.hypot(r.e - C[0], r.n - C[1])) if ok else err_anchor
            rows.append({"terrain": terrain_name, "agl": alt_agl, "frame": i, "variant": vname, "status": r.status, "ok": ok,
                         "err_m": err, "err_sigma": err / sig, "points": points(err / sig), "err_anchor_m": err_anchor,
                         "dh_frac": r.dh_frac, "datt_deg": r.datt_deg})
    return rows


def summarise(df):
    g = df.groupby(["terrain", "agl", "variant"], sort=False)
    s = g.agg(frames=("ok", "size"), ok_pct=("ok", lambda x: 100 * x.mean()), median_err_m=("err_m", "median"),
               median_err_sigma=("err_sigma", "median"), within_1sigma_pct=("err_sigma", lambda x: 100 * (x <= 1).mean()),
               mean_points=("points", "mean"), anchor_median_m=("err_anchor_m", "median")).reset_index()
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="outputs/dem_sim")
    ap.add_argument("--terrains", nargs="*", default=list(TERRAINS))
    ap.add_argument("--alts", nargs="*", type=float, default=list(ALTS))
    a = ap.parse_args(argv)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    cells = [(t, h, a.frames, 1000 * j + k) for j, t in enumerate(a.terrains) for k, h in enumerate(a.alts)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = list(itertools.chain.from_iterable(pool.map(run_cell, cells)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "frames.csv", index=False)
    s = summarise(df)
    s.to_csv(out / "summary.csv", index=False)
    print(f"{len(cells)} cells x {a.frames} frames x {len(VARIANTS)} variants in {time.time() - t0:.0f} s -> {out}")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(s.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
