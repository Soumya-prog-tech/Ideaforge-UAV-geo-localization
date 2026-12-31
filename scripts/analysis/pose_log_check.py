"""Check the full-pose PnP logging of a bench run (sig_v_pnp_rv_*, sig_v_pnp_r0_rv_*, sig_v_pnp_fx ... height, sig_v_prec_ref_rv_* / _h).

    python scripts/analysis/pose_log_check.py --run outputs/runs/<run_id> [--metadata data/high_altitude_kit/metadata.csv] [--n 20]

1. Presence: per frame with a PnP solution (sig_v_pnp_e finite), every new pose column is finite; counts per status.
2. R0 rebuilt from the metadata: serve's own row parsing (geoloc.serve.row.parse_row / meta_series: phi1 = wrap(yaw + heading offset -
   grid convergence at the prior), the chosen candidate's coarse heading offset, the config's geometry switches and boresight, then the
   attitude formula directly (official: rotation_world_to_camera_official(phi1 + rotation - 180, pitch, roll, boresight, 0); legacy:
   rotation_world_to_camera(phi1 + rotation, tilt_pitch, tilt_roll)). Compared with the logged sig_v_pnp_r0_rv_* as the angle of R_rebuilt^T
   R_logged (deg), on the first --n frames with a solution (seed-free: metadata order) and on all of them.
   The candidate's offset is sig_v_pnp_cand_rotation_deg when the run logged it. Runs before that column (e.g. cf6dd8) did not log it: then
   every offset of the coarse rotation grid (coarse.rotation: 0, +-step, ... +-max_deg) is tried and the closest is used ("inferred"); a
   match then still checks phi1, the tilt, the boresight and the formula exactly, and that the heading offset is one of the grid's.
   (sig_v_rotation_deg is NOT this offset: it is the residual rotation of the tile homography.)
3. The logged pose agrees with the logged body offset: D = R_MOUNT (R0 R^T) R_MOUNT^T from the two logged rotation vectors vs
   sig_v_pnp_d_roll / pitch / yaw_deg.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

POSE = ["sig_v_pnp_rv_x", "sig_v_pnp_rv_y", "sig_v_pnp_rv_z", "sig_v_pnp_r0_rv_x", "sig_v_pnp_r0_rv_y", "sig_v_pnp_r0_rv_z",
        "sig_v_pnp_fx", "sig_v_pnp_fy", "sig_v_pnp_cx", "sig_v_pnp_cy", "sig_v_pnp_width", "sig_v_pnp_height"]
PREC = ["sig_v_prec_ref_rv_x", "sig_v_prec_ref_rv_y", "sig_v_prec_ref_rv_z", "sig_v_prec_ref_h"]


def rebuilt_r0(r: dict, rotation_deg: float, cfg: dict, epsg: int) -> np.ndarray:
    from geoloc.geometry.attitude import geometry_settings, rotation_world_to_camera_official
    from geoloc.geometry.pose import rotation_world_to_camera
    from geoloc.serve import row as R
    meta = R.meta_series(r, epsg, cfg["serve"]["conventions"], cfg["scoring"])
    geo = geometry_settings(cfg) or {}
    phi1 = float(meta.phi1) + float(rotation_deg)
    if geo.get("attitude_model") == "official":
        return rotation_world_to_camera_official(phi1 - 180.0, float(meta.pitch_dji), float(meta.roll_dji), geo.get("boresight_deg"), 0.0)
    return rotation_world_to_camera(phi1, float(meta.tilt_pitch_deg), float(meta.tilt_roll_deg))


def angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec())))


def main(argv=None) -> int:
    from geoloc.serve import row as R
    from geoloc.verify.pnp import R_MOUNT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the run folder (outputs/runs/<run_id>)")
    ap.add_argument("--metadata", default="data/high_altitude_kit/metadata.csv", help="the metadata.csv the run read")
    ap.add_argument("--epsg", type=int, default=32642, help="the map's UTM zone (the preprocess grid)")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args(argv)
    run = Path(a.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    df = pd.read_parquet(run / "per_image.parquet")
    meta = pd.read_csv(a.metadata, dtype=str).set_index("filename")
    missing = [c for c in POSE + PREC if c not in df]
    if missing:
        print("columns missing from per_image:", missing)
        return 1
    solved = df[np.isfinite(pd.to_numeric(df.sig_v_pnp_e, errors="coerce"))]
    status_ok = pd.to_numeric(solved.sig_v_pnp_ok, errors="coerce") == 1
    fin = solved[POSE].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    print(f"frames {len(df)}; with a PnP solution {len(solved)} (accepted {int(status_ok.sum())}); all {len(POSE)} pose columns finite on "
          f"{int(fin.sum())} / {len(solved)}")
    chain = pd.to_numeric(df.sig_v_prec_raw_pnp_ok, errors="coerce") == 1 if "sig_v_prec_raw_pnp_ok" in df else pd.Series(False, index=df.index)
    pf = df.loc[chain, PREC].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    print(f"precision chain with an accepted first solve: {int(chain.sum())} frames; sig_v_prec_ref_rv_* / _h finite on {int(pf.sum())}")
    from geoloc.coarse.query import rotation_offsets
    grid = rotation_offsets(cfg["coarse"]["rotation"])
    logged = "sig_v_pnp_cand_rotation_deg" in df
    print("candidate heading offset:", "logged (sig_v_pnp_cand_rotation_deg)" if logged else f"not logged; inferred from the grid {list(grid)}")
    rows = []
    for _, f in solved.iterrows():
        r = R.parse_row({k: v for k, v in meta.loc[f.filename].items()} | {"filename": f.filename})
        R0_log = Rotation.from_rotvec([f.sig_v_pnp_r0_rv_x, f.sig_v_pnp_r0_rv_y, f.sig_v_pnp_r0_rv_z]).as_matrix()
        Rs = Rotation.from_rotvec([f.sig_v_pnp_rv_x, f.sig_v_pnp_rv_y, f.sig_v_pnp_rv_z]).as_matrix()
        D = R_MOUNT @ (R0_log @ Rs.T) @ R_MOUNT.T
        d = np.degrees(Rotation.from_matrix(D).as_rotvec()) - [f.sig_v_pnp_d_roll_deg, f.sig_v_pnp_d_pitch_deg, f.sig_v_pnp_d_yaw_deg]
        offs = [float(f.sig_v_pnp_cand_rotation_deg)] if logged else grid
        err, off = min((angle_deg(rebuilt_r0(r, o, cfg, a.epsg), R0_log), float(o)) for o in offs)
        rows.append({"filename": f.filename, "cand_rotation_deg": off, "r0_err_deg": err, "body_offset_err_deg": float(np.abs(d).max())})
    E = pd.DataFrame(rows)
    first = E.head(a.n)
    print(f"candidate offsets used: {E.cand_rotation_deg.value_counts().sort_index().to_dict()}")
    print(f"R0 rebuilt from metadata + rotation + boresight vs logged: first {len(first)} frames: max {first.r0_err_deg.max():.2e} deg; "
          f"all {len(E)}: max {E.r0_err_deg.max():.2e} deg, frames > 1e-6 deg: {int((E.r0_err_deg > 1e-6).sum())}")
    print(f"logged rv / r0_rv vs logged d_roll / d_pitch / d_yaw: max |diff| {E.body_offset_err_deg.max():.2e} deg over {len(E)}")
    out = run / "pose_log_check.csv"
    E.to_csv(out, index=False)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
