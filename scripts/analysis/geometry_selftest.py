"""Part 1 of docs/analysis/geometry_selftest.md: a pure-geometry self-test of the PnP path (no images). Read-only: nothing in the pipeline changes.

    PYTHONPATH= .venv/bin/python scripts/analysis/geometry_selftest.py [--doc docs/analysis/geometry_selftest.md]

For each camera (Pokhran, d1), altitude, tilt (roll only / pitch only / both) and yaw:
  1. the true pose: the official attitude model (geoloc.geometry.attitude, mount Rz(-90)) in the UTM grid (grid convergence at the truth);
  2. a 15 x 15 grid of flat-ground points (z = 0) that fill the frame, projected to DISTORTED pixels with cv2.projectPoints (fx, fy, cx, cy,
     k1, k2, p1, p2);
  3. those pixels through the serve path: geoloc.serve.row.lens_model (the prepared frame's ideal camera K_new; the frame is made with
     cv2.undistort(raw, K, dist, None, K_new), so a raw pixel p sits at undistortPoints(p, K, dist, P=K_new) in it, in OpenCV's pixel-centre
     convention), + 0.5 to the corner-origin convention the inlier pixels reach PnP in (px "corner", the serve path: the matcher adds 0.5,
     geoloc.verify.matchers.Matcher.match; px "centre" leaves them in OpenCV's convention, the input of the first version of this test), then
     geoloc.normalize.camera_pose for K / R0 / C0 (meta from geoloc.serve.row.meta_series, camera entry from row.camera_cfg + with_geometry, as
     geoloc.serve.locator does), then geoloc.verify.pnp.solve_pnp with the metadata attitude as prior and the shipped defaults (sigma_att 3 deg,
     sigma_h 5 %) and PnP's K from geoloc.verify.pnp.pnp_intrinsics (fine.pnp.principal_point legacy | prepared), the calls of apply_pnp;
  4. error = PnP camera centre - true camera centre (east, north, m).
What is NOT modelled: the image warp of the verify stage (geoloc.verify.pnp.correspondences inverts it exactly), matching noise, terrain.
The search centre is the truth (lat_sc = truth), so the grid convergence of the prior equals the truth's.
The anchor (the PnP start point) is the truth moved by ANCHOR_OFFSET_M.
"""

import argparse
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from geoloc.geometry.attitude import R_MOUNT, optical_axis_ground_offset, rotation_world_to_camera_official, with_geometry  # noqa: E402
from geoloc.geometry.convergence import grid_convergence_deg  # noqa: E402
from geoloc.geometry.crs import latlon_to_utm  # noqa: E402
from geoloc.normalize import camera_pose  # noqa: E402
from geoloc.serve import row as R  # noqa: E402
from geoloc.verify import pnp as P  # noqa: E402
from geoloc.verify.pnp import DEFAULTS, pnp_intrinsics, solve_pnp  # noqa: E402

W, H = 320, 256
# the two cameras: Pokhran (the task; = data/high_altitude_kit/metadata.csv, all 500 rows) and d1 (data/d1/images/metadata.csv, all 500 rows)
CAMERAS = {
    "pokhran": {"cam_fx": 202.4054565, "cam_fy": 202.302597, "cam_cx": 163.4900665, "cam_cy": 121.6884155,
                "cam_k1": -0.27758503, "cam_k2": 0.064913362, "cam_k3": 0.0, "cam_p1": 0.000859941, "cam_p2": -0.000142806,
                "lat": 27.06, "lon": 71.48, "epsg": 32642},
    "d1": {"cam_fx": 200.2749481, "cam_fy": 200.2043304, "cam_cx": 158.8835449, "cam_cy": 131.6855774,
           "cam_k1": -0.256979108, "cam_k2": 0.048323553, "cam_k3": 0.0, "cam_p1": 0.00012196, "cam_p2": 0.001473685,
           "lat": 19.124, "lon": 73.084, "epsg": 32643},
}
ALTS = (150.0, 500.0, 1000.0, 2000.0)
TILTS = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0)
YAWS = (0.0, 90.0, 200.0)
GRID = 15
INSET_PX = 8.0                                 # the grid's outer pixels sit this far inside the frame edge
ANCHOR_OFFSET_M = (20.0, -15.0)                # the PnP start position = truth + this (east, north)
ATT_ERR_DEG = 0.5
CONVENTIONS = {"heading_offset_deg": 180, "pitch_sign": -1, "roll_sign": 1}      # the run configs' serve.conventions (d975c3 config.yaml)
RUN_CFG = {"geometry": {"attitude_model": "official"}, "fine": {"position": "pnp"}}   # d975c3: geometry.attitude_model official, fine.position pnp
EXACT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-14)


def scoring() -> dict:
    return yaml.safe_load((REPO / "configs/default.yaml").read_text())["scoring"]


def lens(cam: dict):
    K = np.array([[cam["cam_fx"], 0, cam["cam_cx"]], [0, cam["cam_fy"], cam["cam_cy"]], [0, 0, 1.0]])
    dist = np.array([cam["cam_k1"], cam["cam_k2"], cam["cam_p1"], cam["cam_p2"], cam["cam_k3"]])
    return K, dist


def tilt_geometry(yaw, pitch, roll, h, gamma):
    """(u east, u north, D, tilt deg): u = unit vector nadir -> image-centre ground point, D = h tan(tilt) (as docs/analysis/heading_tilt.md 2c)."""
    o = optical_axis_ground_offset(rotation_world_to_camera_official(yaw, pitch, roll, None, gamma), h)
    D = float(np.hypot(*o))
    u = o / D if D > 1e-9 else np.array([np.nan, np.nan])
    return float(u[0]), float(u[1]), D, float(np.degrees(np.arctan2(D, h)))


def scene(cam: dict, alt: float, yaw: float, pitch: float, roll: float):
    """True pose and the ground grid: (truth E, N, gamma, R_true, ground points (N, 3) in UTM with z = 0, their distorted pixels (N, 2),
    max |reprojected - grid pixel| of the round trip)."""
    e0, n0, _ = latlon_to_utm(cam["lat"], cam["lon"], epsg=cam["epsg"])
    e0, n0 = float(e0), float(n0)
    gamma = float(grid_convergence_deg(cam["lat"], cam["lon"], cam["epsg"]))
    Rt = rotation_world_to_camera_official(yaw, pitch, roll, None, gamma)        # world (E, N, U grid) -> camera
    C = np.array([e0, n0, alt])
    K, dist = lens(cam)
    us, vs = np.linspace(INSET_PX, W - 1 - INSET_PX, GRID), np.linspace(INSET_PX, H - 1 - INSET_PX, GRID)
    pix = np.array([(u, v) for v in vs for u in us], float)
    rays_c = cv2.undistortPointsIter(pix.reshape(-1, 1, 2), K, dist, None, None, EXACT).reshape(-1, 2)
    d_w = np.c_[rays_c, np.ones(len(rays_c))] @ Rt                              # camera ray -> world (R^T x, row form)
    s = -C[2] / d_w[:, 2]
    if np.any(s <= 0):
        raise ValueError("a grid ray does not reach the ground")
    X = C + s[:, None] * d_w                                                     # z = 0
    rvec = cv2.Rodrigues(Rt)[0]
    tvec = -Rt @ C
    uv, _ = cv2.projectPoints(X.reshape(-1, 1, 3), rvec, tvec, K, dist)
    uv = uv.reshape(-1, 2)
    return e0, n0, gamma, Rt, X, uv, float(np.max(np.abs(uv - pix)))


def serve_solve(cam: dict, alt: float, yaw: float, pitch: float, roll: float, X: np.ndarray, uv_dist: np.ndarray, truth_en,
                pp: str = "legacy", px: str = "corner", pnp_cfg: dict | None = None):
    """The serve path from raw distorted pixels to the PnP result. (yaw, pitch, roll) = the METADATA attitude (the prior).
    pp: fine.pnp.principal_point (legacy | prepared); px: the pixel convention handed to PnP (corner: the serve path's; centre: OpenCV's).
    Returns (PnPResult, PnP's K, K_new, R0); the result carries ippe_nonfinite (IPPE returned a non-finite solution that _ippe_starts dropped)."""
    row = {"filename": "selftest.png", "lat_sc": cam["lat"], "lon_sc": cam["lon"], "alt": alt, "yaw": yaw % 360.0, "pitch": pitch % 360.0,
           "roll": roll % 360.0, **{k: cam[k] for k in R.NUMERIC + R.LENS if k.startswith("cam_")}}
    r = R.parse_row({k: str(v) for k, v in row.items()})
    K, dist, K_new = R.lens_model(r, W, H)
    img = cv2.undistortPointsIter(uv_dist.reshape(-1, 1, 2), K, dist, None, K_new, EXACT).reshape(-1, 2)
    if px == "corner":
        img = img + 0.5
    elif px != "centre":
        raise ValueError(px)
    meta = R.meta_series(r, cam["epsg"], CONVENTIONS, scoring())
    cfg = {**RUN_CFG, "fine": {"position": "pnp", "pnp": {"principal_point": pp, **(pnp_cfg or {})}}}
    camc = with_geometry({"CAM": R.camera_cfg(r, W, H)}, cfg)["CAM"]
    anchor = (truth_en[0] + ANCHOR_OFFSET_M[0], truth_en[1] + ANCHOR_OFFSET_M[1])
    pc = {**DEFAULTS, **(camc["_geometry"]["fine"].get("pnp") or {})}
    Kp, R0, C0 = camera_pose(meta, camc, cam["epsg"], (W, H), centre_en=anchor)
    Kp = pnp_intrinsics(Kp, (W, H), pc["principal_point"])
    Xr = np.c_[X[:, 0] - anchor[0], X[:, 1] - anchor[1], X[:, 2]]
    with ippe_watch() as wch:
        res = solve_pnp(img, Xr, Kp, R0, anchor, float(meta.agl), anchor, pc, h_ref=float(C0[2]))
    res.ippe_nonfinite = wch.nonfinite
    return res, Kp, K_new, R0


class ippe_watch:
    """Context: records whether cv2.solvePnPGeneric (IPPE, called by geoloc.verify.pnp._ippe_starts) returned a non-finite solution.
    Observation only: the results pass through unchanged."""
    def __enter__(self):
        self.orig, self.nonfinite = P.cv2.solvePnPGeneric, False
        orig = self.orig

        def watched(*a, **k):
            out = orig(*a, **k)
            self.nonfinite |= not all(np.all(np.isfinite(x)) for x in list(out[1]) + list(out[2]))
            return out
        P.cv2.solvePnPGeneric = watched
        return self

    def __exit__(self, *exc):
        P.cv2.solvePnPGeneric = self.orig
        return False


def case(cam_name: str, alt: float, kind: str, t: float, yaw: float, err: str = "none", pp: str = "legacy", px: str = "corner") -> dict:
    """One sweep cell. kind: roll | pitch | both (roll = pitch = t). err: none | roll | pitch | yaw (+ATT_ERR_DEG on that metadata angle)."""
    cam = CAMERAS[cam_name]
    roll = t if kind in ("roll", "both") else 0.0
    pitch = t if kind in ("pitch", "both") else 0.0
    e0, n0, gamma, Rt, X, uv, rt = scene(cam, alt, yaw, pitch, roll)
    my, mp, mr = yaw, pitch, roll
    if err == "roll":
        mr += ATT_ERR_DEG
    elif err == "pitch":
        mp += ATT_ERR_DEG
    elif err == "yaw":
        my += ATT_ERR_DEG
    res, Kp, K_new, R0 = serve_solve(cam, alt, my, mp, mr, X, uv, (e0, n0), pp, px)
    # the solved world -> camera rotation from the body-frame difference (geoloc.verify.pnp: D = R_mount (R0 R^T) R_mount^T), and its angle to the truth
    Dm = Rotation.from_rotvec(np.radians(res.d_body)).as_matrix()
    R_sol = R_MOUNT.T @ Dm.T @ R_MOUNT @ R0
    att_res = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_sol @ Rt.T).as_rotvec()))) if np.all(np.isfinite(res.d_body)) else np.nan
    ux, uy, D, tilt = tilt_geometry(yaw, pitch, roll, alt, gamma)
    de, dn = res.e - e0, res.n - n0
    return {"camera": cam_name, "alt": alt, "kind": kind, "t": t, "yaw": yaw, "err": err, "pp": pp, "px": px, "status": res.status,
            "de": de, "dn": dn, "len": float(np.hypot(de, dn)), "dh_frac": res.dh_frac, "dh_m": res.h - alt, "rmse_px": res.rmse_px,
            "datt": res.datt_deg, "d_roll": res.d_body[0], "d_pitch": res.d_body[1], "d_yaw": res.d_body[2],
            "ux": ux, "uy": uy, "D": D, "tilt": tilt, "eu": de * ux + dn * uy if D > 1e-9 else np.nan,
            "roundtrip_px": rt, "n_pts": len(X), "gamma": gamma, "ippe_nonfinite": res.ippe_nonfinite, "att_res": att_res}


COMBOS = (("corner", "legacy"), ("corner", "prepared"), ("centre", "legacy"), ("centre", "prepared"))   # (px, principal_point)


def sweep(errs=("none",), combos=COMBOS) -> pd.DataFrame:
    rows = []
    for cam_name, alt, yaw, err, (px, pp) in itertools.product(CAMERAS, ALTS, YAWS, errs, combos):
        rows.append({**case(cam_name, alt, "roll", 0.0, yaw, err, pp, px), "kind": "nadir"})          # nadir once
        for kind in ("roll", "pitch", "both"):
            for t in TILTS[1:]:
                rows.append(case(cam_name, alt, kind, t, yaw, err, pp, px))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------ report

def ols(y, x):
    """y = a + k x: (k, SE k, a, SE a, R², n)."""
    m = np.isfinite(y) & np.isfinite(x)
    y, x = y[m], x[m]
    n = len(y)
    A = np.c_[np.ones(n), x]
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    dof = max(n - 2, 1)
    s2 = float(res @ res) / dof
    cov = s2 * np.linalg.pinv(A.T @ A)
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(res @ res) / ss if ss > 0 else np.nan
    return float(beta[1]), float(np.sqrt(cov[1, 1])), float(beta[0]), float(np.sqrt(cov[0, 0])), r2, n


def md(t: pd.DataFrame) -> str:
    cols = [str(c) for c in t.columns]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
                     + ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)])


def g(x, d=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{d}f}"


def tilt_bin(t):
    return pd.cut(t, [-0.1, 2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 90], labels=["0", "5", "10", "15", "20", "25", ">27.5"]).astype(str)


def table_by(s: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for (cam, b), x in s.groupby(["camera", by], sort=True):
        rows.append([cam, b, len(x), int((x.status == "ok").sum()), g(x.de.mean()), g(x.dn.mean()), g(x.len.max()), g(x.dh_frac.median(), 5),
                     g(x.dh_frac.abs().max(), 5), g(x.rmse_px.max(), 4)])
    return pd.DataFrame(rows, columns=["camera", by, "n", "status ok", "mean de (m)", "mean dn (m)", "max abs error (m)", "median dh_frac",
                                       "max abs dh_frac", "max rmse (px)"])


def fit_rows(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cam, x in s.groupby("camera"):
        k, sk, a, sa, r2, n = ols(x.eu.to_numpy(float), x.D.to_numpy(float))
        rows.append([cam, n, f"{k:+.6f} ± {sk:.6f}", f"{a:+.4f} ± {sa:.4f}", g(r2, 3)])
    return pd.DataFrame(rows, columns=["camera", "n", "k ± SE", "a (m) ± SE", "R²"])


def report(df: pd.DataFrame) -> str:
    sel = lambda px, pp, err="none": df[(df.px == px) & (df.pp == pp) & (df.err == err)].copy()  # noqa: E731
    base = sel("corner", "legacy")
    base["tilt bin"] = tilt_bin(base.tilt)
    out = ["Cases per camera and setting: 4 altitudes × 16 attitudes (nadir, roll only 5–25°, pitch only 5–25°, both 5–25°) × 3 yaws = 192; "
           f"{GRID}×{GRID} = {GRID * GRID} points each. Tilt = the angle of the optical axis from nadir (roll and pitch both 25° → 34.4°). "
           f"Max round-trip of the grid (distorted pixel → ray → ground → cv2.projectPoints) {df.roundtrip_px.max():.2e} px (n={len(df)}).", ""]
    rows = []
    for px, pp in COMBOS:
        for cam, x in sel(px, pp).groupby("camera"):
            rows.append([px, pp, cam, len(x), int((x.status == "ok").sum()), f"{x.len.max():.4f}", f"{x[x.alt == 2000].len.max():.4f}",
                         g(x.dh_frac.median(), 6), f"{x.dh_frac.abs().max():.6f}", f"{x.att_res.max():.5f}"])
    out += ["**1a. Exact pixels, metadata attitude exact: pixel convention handed to PnP × `fine.pnp.principal_point`** (corner = the serve "
            "path's convention; error = PnP camera centre − true camera centre)", "",
            md(pd.DataFrame(rows, columns=["pixels", "principal_point", "camera", "n", "status ok", "max abs error (m)", "max abs error at 2000 m (m)",
                                           "median dh_frac", "max abs dh_frac", "max residual attitude (°)"])), ""]
    out += ["**1a. Serve convention (corner pixels, legacy): per altitude**", "", md(table_by(base, "alt")), "",
            "**1a. Serve convention (corner pixels, legacy): per tilt bin**", "", md(table_by(base, "tilt bin")), ""]
    for px, pp in (("corner", "prepared"), ("centre", "legacy")):
        x = sel(px, pp)
        out += [f"**1b. Mismatched ({px} pixels, {pp}): per altitude**", "", md(table_by(x, "alt")), "",
                "Fit error · u = a + k · D (all tilted cases, metres)", "", md(fit_rows(x[x.D > 1e-6])), ""]
    rows = []
    for (cam, err), x in df[(df.err != "none") & (df.px == "corner") & (df.pp == "legacy")].groupby(["camera", "err"]):
        for alt, y in x.groupby("alt"):
            unc = alt * np.tan(np.radians(ATT_ERR_DEG))
            body = {"roll": y.d_roll, "pitch": y.d_pitch, "yaw": y.d_yaw}[err]
            rows.append([cam, f"+{ATT_ERR_DEG}° {err}", int(alt), len(y), int((y.status == "ok").sum()), f"{unc:.2f}", g(y.len.median(), 4),
                         g(y.len.max(), 4), g(body.median(), 4), f"{y.att_res.median():.4f} / {y.att_res.max():.4f}", g(y.dh_frac.median(), 5)])
    out += [f"**1c. Prior attitude off by +{ATT_ERR_DEG}° (one angle at a time), exact pixels, serve convention (corner, legacy)** "
            f"(h·tan({ATT_ERR_DEG}°) = what that error moves a ground point; d_angle = solved − prior attitude in body axes, the `sig_v_pnp_d_*` "
            "signal; residual = rotation angle between the solved and the TRUE attitude)", "",
            md(pd.DataFrame(rows, columns=["camera", "prior error", "alt (m)", "n", "status ok", "h·tan 0.5° (m)", "median abs error (m)",
                                           "max abs error (m)", "median d_angle (°)", "residual attitude median / max (°)", "median dh_frac"])), ""]
    ex = df[df.ippe_nonfinite]
    out += [f"IPPE returned a non-finite solution (dropped by `_ippe_starts`; before fix/pnp-centre-ippe it raised `LinAlgError`): {len(ex)} of "
            f"{len(df)} cases, all status ok: {int((ex.status == 'ok').sum())} "
            f"({', '.join(sorted({f'{c} {int(a)} m yaw {int(y)} {k} {int(t)}°' for c, a, y, k, t in ex[['camera', 'alt', 'yaw', 'kind', 't']].itertuples(index=False)})) or 'none'}).", ""]
    return "\n".join(out)


def put_section(doc: Path, key: str, body: str) -> None:
    """Replace the text between <!-- KEY:start --> and <!-- KEY:end --> in doc (append the block if missing)."""
    a, b = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
    text = doc.read_text() if doc.exists() else ""
    block = f"{a}\n{body}\n{b}"
    if a in text and b in text:
        text = text[:text.index(a)] + block + text[text.index(b) + len(b):]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    doc.write_text(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--doc", default=None, help="write the part-1 tables into this markdown file (between <!-- part1:start/end -->)")
    ap.add_argument("--csv", default=None, help="also write every case as csv")
    a = ap.parse_args(argv)
    df = sweep(("none", "roll", "pitch", "yaw"))
    if a.csv:
        df.to_csv(a.csv, index=False)
    body = report(df)
    if a.doc:
        put_section(Path(a.doc), "part1", body)
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
