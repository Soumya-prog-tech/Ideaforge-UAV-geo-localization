"""Per-frame heading and attitude offsets implied by the PnP pose of a run, relative to the metadata attitude, plus the run's position errors
in sigma (read-only; sizes the refiner's yaw hypotheses and perturbations, docs/analysis/refiner_design.md section c).

    PYTHONPATH=. python scripts/analysis/pnp_heading_offset.py --run outputs/runs/<run_id> [--metadata data/high_altitude_kit/metadata.csv]

Per frame whose first PnP solve was accepted (sig_v_pnp_ok = 1):
  R_meta   world -> camera rotation from the metadata alone: scripts/analysis/pose_log_check.rebuilt_r0 with candidate offset 0
           (serve's phi1 = yaw + heading offset - grid convergence, metadata pitch / roll, the run's boresight; equal to the logged R0 up to
           the coarse candidate's offset, which pose_log_check verifies)
  R_pnp    the logged solve (sig_v_pnp_rv_*); R_ref the precision chain's refined pose (sig_v_prec_ref_rv_*) where present
  heading_offset_deg   azimuth of the image-top direction (camera -y in the world, horizontal part) of R_pnp minus that of R_meta,
                       wrapped to [-180, 180); > 0 = clockwise seen from above (towards east from north)
  axis_tilt_deg        angle between the two optical axes (camera +z in the world): the tilt correction PnP applied
  cand_offset_deg      the coarse candidate's heading offset (inferred from the logged R0 on the coarse rotation grid)
Position error: the run's answer (lat, lon) vs (lat_true, lon_true), metres (haversine) and / sigma_m; for answered frames only. The true
position is used only to score (these numbers are not inputs to anything the pipeline decides).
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

BANDS = [(100, 600), (600, 1200), (1200, 2000), (2000, 3000)]


def wrap(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def top_azimuth_deg(R: np.ndarray) -> float:
    """Azimuth (deg, clockwise from grid north) of the image-top direction of world -> camera R (camera x right, y down, z forward)."""
    v = np.asarray(R, float).T @ np.array([0.0, -1.0, 0.0])
    return float(np.degrees(np.arctan2(v[0], v[1])))


def axis_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    a, b = np.asarray(Ra, float).T @ [0, 0, 1.0], np.asarray(Rb, float).T @ [0, 0, 1.0]
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def rv(f, prefix):
    v = [f[f"{prefix}_x"], f[f"{prefix}_y"], f[f"{prefix}_z"]]
    return Rotation.from_rotvec(v).as_matrix() if np.all(np.isfinite(v)) else None


def q(x, ps=(1, 5, 50, 95, 99)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return "n 0"
    return (f"n {len(x)}: mean {x.mean():+.2f}, sd {x.std():.2f}, " + ", ".join(f"p{p} {np.percentile(x, p):+.2f}" for p in ps)
            + f", min {x.min():+.2f}, max {x.max():+.2f}")


def main(argv=None) -> int:
    import pose_log_check as P
    from geoloc.coarse.query import rotation_offsets
    from geoloc.serve import row as R
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--metadata", default="data/high_altitude_kit/metadata.csv")
    ap.add_argument("--epsg", type=int, default=32642)
    a = ap.parse_args(argv)
    run = Path(a.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    df = pd.read_parquet(run / "per_image.parquet")
    meta = pd.read_csv(a.metadata, dtype=str).set_index("filename")
    grid = rotation_offsets(cfg["coarse"]["rotation"])
    rows = []
    for _, f in df.iterrows():
        rec = {"filename": f.filename, "alt": float(f.alt), "sigma_m": float(f.sigma_m), "answered": f.status == "match"}
        if rec["answered"]:
            rec["err_m"] = float(haversine_m(float(f.lat_true), float(f.lon_true), float(f.lat), float(f.lon)))
            rec["err_sigma"] = rec["err_m"] / rec["sigma_m"]
        if pd.to_numeric(f.get("sig_v_pnp_ok"), errors="coerce") == 1:
            r = R.parse_row(dict(meta.loc[f.filename]) | {"filename": f.filename})
            R_meta = P.rebuilt_r0(r, 0.0, cfg, a.epsg)
            R_pnp, R0 = rv(f, "sig_v_pnp_rv"), rv(f, "sig_v_pnp_r0_rv")
            rec["heading_offset_deg"] = float(wrap(top_azimuth_deg(R_pnp) - top_azimuth_deg(R_meta)))
            rec["axis_tilt_deg"] = axis_angle_deg(R_pnp, R_meta)
            rec["cand_offset_deg"] = float(min(grid, key=lambda o: P.angle_deg(P.rebuilt_r0(r, o, cfg, a.epsg), R0)))
            rec["d_roll_deg"], rec["d_pitch_deg"] = float(f.sig_v_pnp_d_roll_deg), float(f.sig_v_pnp_d_pitch_deg)
            rec["dh_frac"] = float(f.sig_v_pnp_dh_frac)
            R_ref = rv(f, "sig_v_prec_ref_rv")
            if R_ref is not None:
                rec["heading_offset_ref_deg"] = float(wrap(top_azimuth_deg(R_ref) - top_azimuth_deg(R_meta)))
        rows.append(rec)
    E = pd.DataFrame(rows)
    E["band"] = pd.cut(E.alt, [b[0] for b in BANDS] + [BANDS[-1][1]], right=False, labels=[f"{lo}-{hi}" for lo, hi in BANDS])
    S = E[E.heading_offset_deg.notna()]
    print(f"frames {len(E)}; accepted PnP {len(S)}; answered {int(E.answered.sum())}")
    print("heading offset (PnP - metadata), deg:", q(S.heading_offset_deg))
    print("  same, precision-chain refined pose:", q(S.heading_offset_ref_deg))
    h = S.heading_offset_deg.abs()
    print("  |offset| > 2 / 4 / 6 / 8 / 10 deg:", " / ".join(str(int((h > t).sum())) for t in (2, 4, 6, 8, 10)), f"of {len(S)}")
    print("  minus the coarse candidate offset:", q(S.heading_offset_deg - S.cand_offset_deg))
    print(f"  corr(offset, coarse offset) {np.corrcoef(S.heading_offset_deg, S.cand_offset_deg)[0, 1]:.3f};"
          f" coarse offset counts {S.cand_offset_deg.value_counts().sort_index().to_dict()}")
    for b, g in S.groupby("band", observed=True):
        print(f"  band {b}: {q(g.heading_offset_deg, (5, 50, 95))}")
    good = S[S.err_sigma <= 1]
    print("  answered within 1 sigma (scored subset):", q(good.heading_offset_deg))
    print("optical-axis tilt PnP vs metadata, deg:", q(S.axis_tilt_deg, (50, 90, 95, 99)))
    print("body d_roll, deg:", q(S.d_roll_deg, (5, 50, 95)))
    print("body d_pitch, deg:", q(S.d_pitch_deg, (5, 50, 95)))
    print("height (PnP - metadata) / height, %:", q(100 * S.dh_frac, (5, 50, 95)))
    A = E[E.answered]
    print("answer error / sigma (answered):", q(A.err_sigma, (50, 75, 90, 95, 99)))
    print("  > 1 / 2 / 3 / 5 sigma:", " / ".join(str(int((A.err_sigma > t).sum())) for t in (1, 2, 3, 5)), f"of {len(A)}")
    for b, g in A.groupby("band", observed=True):
        print(f"  band {b}: {q(g.err_sigma, (50, 90, 95))}; error m median {g.err_m.median():.1f}")
    out = run / "pnp_heading_offset.csv"
    E.to_csv(out, index=False)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
