"""Part 3 of docs/analysis/geometry_selftest.md: does the renderer of the synthetic sets share our camera conventions? Read-only.

    PYTHONPATH= .venv/bin/python scripts/analysis/renderer_conventions.py [--doc docs/analysis/geometry_selftest.md]

Each set's metadata.csv gives the drone lat / lon / alt_m / yaw / pitch / roll and the ground lat / lon of the four image corners (c_tl, c_tr,
c_br, c_bl). Here the corners are recomputed with OUR model (geoloc.geometry.attitude.rotation_world_to_camera_official: FRD -> NED ZYX, mount
Rz(-90); the set's camera.json intrinsics and distortion; flat ground at the take-off height; UTM of the map zone) and compared, for every frame.
Variants: the corner pixel positions (0 and W / H, i.e. the outer image edges in a corner-origin pixel frame; or -0.5 and W - 0.5, the same edges
in OpenCV's pixel-centre frame), grid convergence applied or not (the yaw is true north; the UTM grid needs yaw - gamma), distortion or pinhole.
Per frame: the largest corner distance in nadir pixels (alt / f), and the similarity (scale, rotation, shift) that maps our corners onto theirs.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pyproj import Transformer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from geoloc.geometry.attitude import rotation_world_to_camera_official  # noqa: E402
from geoloc.geometry.convergence import grid_convergence_deg  # noqa: E402
from geometry_selftest import md, put_section  # noqa: E402
from make_geometry_syn_kits import SETS, metadata  # noqa: E402

W, H = 320, 256
PIX = {"0 … W": np.array([[0, 0], [W, 0], [W, H], [0, H]], float),
       "−0.5 … W−0.5": np.array([[-0.5, -0.5], [W - 0.5, -0.5], [W - 0.5, H - 0.5], [-0.5, H - 0.5]], float)}
EXACT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-14)


def corners_ours(m: pd.DataFrame, cam: dict, epsg: int, pix: np.ndarray, gamma_on: bool, distort: bool) -> np.ndarray:
    """(n, 4, 2) UTM corners of every frame."""
    K = np.array([[cam["cam_fx"], 0, cam["cam_cx"]], [0, cam["cam_fy"], cam["cam_cy"]], [0, 0, 1.0]])
    dist = np.array([cam["cam_k1"], cam["cam_k2"], cam["cam_p1"], cam["cam_p2"], cam["cam_k3"]])
    rays = (cv2.undistortPointsIter(pix.reshape(-1, 1, 2), K, dist, None, None, EXACT).reshape(-1, 2) if distort
            else (pix - K[:2, 2]) / np.diag(K)[:2])
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    e0, n0 = tr.transform(m.lon.to_numpy(float), m.lat.to_numpy(float))
    gam = grid_convergence_deg(m.lat.to_numpy(float), m.lon.to_numpy(float), epsg) if gamma_on else np.zeros(len(m))
    out = np.empty((len(m), 4, 2))
    for i, (y, p, r, h, g) in enumerate(zip(m.yaw_deg, m.pitch_deg, m.roll_deg, m.alt_m, gam)):
        R = rotation_world_to_camera_official(float(y), float(p), float(r), None, float(g))
        d = np.c_[rays, np.ones(4)] @ R
        s = -float(h) / d[:, 2]
        out[i] = np.c_[e0[i] + s * d[:, 0], n0[i] + s * d[:, 1]]
    return out


def corners_theirs(m: pd.DataFrame, epsg: int) -> np.ndarray:
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    out = np.empty((len(m), 4, 2))
    for j, c in enumerate(("tl", "tr", "br", "bl")):
        out[:, j, 0], out[:, j, 1] = tr.transform(m[f"c_{c}_lon"].to_numpy(float), m[f"c_{c}_lat"].to_numpy(float))
    return out


def compare(name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s = SETS[name]
    m = metadata(name)
    cam, epsg = s["camera"], s["epsg"]
    f = (cam["cam_fx"] + cam["cam_fy"]) / 2
    T = corners_theirs(m, epsg)
    gsd = m.alt_m.to_numpy(float) / f
    rows, best = [], None
    variants = [(pn, g, d) for pn in PIX for g in (True, False) for d in ((True, False) if cam["cam_k1"] != 0 else (False,))]
    for pn, g, d in variants:
        C = corners_ours(m, cam, epsg, PIX[pn], g, d)
        err = np.hypot(*(C - T).transpose(2, 0, 1)).max(1) / gsd
        zo = (C - C.mean(1, keepdims=True)) @ np.array([1, 1j])
        zt = (T - T.mean(1, keepdims=True)) @ np.array([1, 1j])
        a = (np.conj(zo) * zt).sum(1) / (np.conj(zo) * zo).sum(1)
        shift = np.hypot(*(T.mean(1) - C.mean(1)).T) / gsd
        rows.append([name, pn, "yes" if g else "no", "yes" if d else "pinhole", len(m), f"{np.median(err):.3f}", f"{np.percentile(err, 95):.3f}",
                     f"{err.max():.3f}", f"{np.median(np.abs(a)):.5f}", f"{np.median(np.degrees(np.angle(a))):+.4f}", f"{np.median(shift):.3f}"])
        if best is None or np.median(err) < best[0]:
            best = (np.median(err), pn, g, d, err, np.abs(a), np.degrees(np.angle(a)), shift)
    t = pd.DataFrame(rows, columns=["set", "corner pixels", "grid convergence", "distortion", "n", "median max-corner error (nadir px)", "p95",
                                    "max", "median scale (theirs / ours)", "median rotation (°)", "median centroid shift (nadir px)"])
    _, pn, g, d, err, sc, rot, shift = best
    p_, r_ = np.radians(m.pitch_deg), np.radians(m.roll_deg)
    tilt = np.degrees(np.arccos(np.clip(np.cos(p_) * np.cos(r_), -1, 1)))
    tb = pd.cut(tilt, [0, 5, 10, 15, 20, 90], labels=["0–5", "5–10", "10–15", "15–20", "20+"], right=False)
    ab = pd.cut(m.alt_m, [100, 600, 1500, 3001], labels=["100–600", "600–1500", "1500–3000"], right=False)
    d_ = pd.DataFrame({"tilt bin": tb, "alt": ab, "err": err, "scale": sc, "rot": rot, "shift": shift})
    by_tilt = d_.groupby("tilt bin", observed=True).agg(n=("err", "size"), err=("err", "median"), err95=("err", lambda x: np.percentile(x, 95)),
                                          scale=("scale", "median"), rot=("rot", "median"), shift=("shift", "median")).round(4).reset_index()
    by_tilt.insert(0, "set", f"{name} ({pn}, γ {'yes' if g else 'no'}, {'distortion' if d else 'pinhole'})")
    by_alt = d_.groupby("alt", observed=True).agg(n=("err", "size"), err=("err", "median"), scale=("scale", "median"), shift=("shift", "median")).round(4).reset_index()
    by_alt.insert(0, "set", name)
    return t, by_tilt, by_alt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--doc", default=None)
    a = ap.parse_args(argv)
    T, BT, BA = zip(*(compare(n) for n in SETS))
    bt = pd.concat(BT).rename(columns={"err": "median max-corner error (nadir px)", "err95": "p95", "scale": "median scale", "rot": "median rotation (°)",
                                       "shift": "median centroid shift (nadir px)"})
    ba = pd.concat(BA).rename(columns={"err": "median max-corner error (nadir px)", "scale": "median scale", "shift": "median centroid shift (nadir px)"})
    body = "\n".join(["**3a. Metadata corners against our model, every frame**", "", md(pd.concat(T)), "",
                      "**3b. The best variant of each set, per tilt bin**", "", md(bt), "", "**3c. The best variant, per altitude**", "", md(ba), ""])
    if a.doc:
        put_section(Path(a.doc), "part3", body)
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
