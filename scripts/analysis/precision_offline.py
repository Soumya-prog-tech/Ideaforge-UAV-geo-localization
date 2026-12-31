"""Offline scoring of every precision-chain combination from ONE bench run with everything on (geoloc/verify/precision.py stage logs).

    PYTHONPATH=. python scripts/analysis/precision_offline.py --run <precision run id> [--base 29d0a8 --base b05674] [--out report.json]

Per frame, the position each combination would have answered with (UTM of the map; the run's logged sig_v_prec_* columns):
  none                     v_prec_raw                                         (exact: the first solve)
  refine                   v_prec_ref                                         (exact)
  refine+recentre          v_prec_after_rc                                    (exact)
  all (refine+rc+cons.)    v_prec_final (= the run's answer)                  (exact)
  recentre                 keep_better on the RAW values: the recentre pass's raw position if verified, within the limit (to the raw
                           first position), inliers >= the first, raw PnP RMSE not higher (both PnP ok; else the tile errors are not logged
                           for the first solve, so not kept)                  (approx.: the pass was centred on the refined position)
  consensus                median of the raw first position and the verified passes' raw positions   (approx.: passes centred on after_rc)
  refine+consensus         median of the refined first position and the passes' refined positions   (approx.: the same)
  recentre+consensus       median of the "recentre" position and the passes' raw positions          (approx.: the same)
The gate is not re-run: every combination is answered on the run's own answered frames (the precision chain does not change a gate input).
Frames the chain did not run on (no verified candidate: the answer is the coarse top-1) keep the run's own position in every combination.
Per combination: within 1 sigma (% of all frames with a position), imprecise count (answered, 1-8 sigma), median error in sigma per AGL
band (100-600, 600-1200, 1200-2000, 2000+; frames with a position), points / accuracy with the run's answers, the perfect-gate score.
Check: the "all" positions must reproduce the run's own err_m (printed).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench.metrics import score as B                          # noqa: E402

BANDS = [(100, 600), (600, 1200), (1200, 2000), (2000, 1e9)]
BAND_NAMES = ["100-600", "600-1200", "1200-2000", "2000+"]


def find_run(ref: str) -> Path:
    hits = sorted((REPO / "outputs/runs").glob(f"*{ref}*"))
    if len(hits) != 1:
        raise SystemExit(f"run {ref!r}: {len(hits)} matches in outputs/runs")
    return hits[0]


def col(df, name):
    return df[f"sig_{name}"].to_numpy(float) if f"sig_{name}" in df else np.full(len(df), np.nan)


def median_positions(df, first_e, first_n, which: str, passes: int):
    """Coordinate-wise median of the first position and the verified passes' `which` (raw | ref) positions."""
    E = [first_e]
    N = [first_n]
    for j in range(1, passes):
        ok = col(df, f"v_prec_cs{j}_verified") == 1
        E.append(np.where(ok, col(df, f"v_prec_cs{j}_{which}_e"), np.nan))
        N.append(np.where(ok, col(df, f"v_prec_cs{j}_{which}_n"), np.nan))
    E, N = np.vstack(E), np.vstack(N)
    has_cs = np.isfinite(col(df, "v_prec_cs_e"))
    with np.errstate(all="ignore"):
        me, mn = np.nanmedian(E, axis=0), np.nanmedian(N, axis=0)
    return np.where(has_cs, me, first_e), np.where(has_cs, mn, first_n)


def combos(df) -> dict:
    raw = (col(df, "v_prec_raw_e"), col(df, "v_prec_raw_n"))
    ref = (col(df, "v_prec_ref_e"), col(df, "v_prec_ref_n"))
    after_rc = (col(df, "v_prec_after_rc_e"), col(df, "v_prec_after_rc_n"))
    final = (col(df, "v_prec_final_e"), col(df, "v_prec_final_n"))
    # recentre alone on raw values (keep_better)
    rce, rcn = col(df, "v_prec_rc_raw_e"), col(df, "v_prec_rc_raw_n")
    shift = np.hypot(rce - raw[0], rcn - raw[1])
    keep = ((col(df, "v_prec_rc_verified") == 1) & (shift <= col(df, "v_prec_rc_limit_m"))
            & (col(df, "v_prec_rc_inliers") >= col(df, "v_prec_raw_inliers"))
            & (col(df, "v_prec_raw_pnp_ok") == 1) & np.isfinite(col(df, "v_prec_rc_rmse_raw"))
            & (col(df, "v_prec_rc_rmse_raw") <= col(df, "v_prec_raw_rmse_px")))
    rc_only = (np.where(keep, rce, raw[0]), np.where(keep, rcn, raw[1]))
    passes = 1 + max([j for j in range(1, 8) if f"sig_v_prec_cs{j}_raw_e" in df] or [0])
    return {"none": raw, "refine": ref, "recentre": rc_only, "consensus": median_positions(df, *raw, "raw", passes),
            "refine+recentre": after_rc, "refine+consensus": median_positions(df, *ref, "ref", passes),
            "recentre+consensus": median_positions(df, *rc_only, "raw", passes), "all": final}


def err_of(df, lat, lon) -> np.ndarray:
    """Error in metres exactly as bench measures it: the WGS84 geodesic distance to the truth (geoloc.eval.score.geodesic_m)."""
    from geoloc.eval.score import geodesic_m
    return np.asarray(geodesic_m(df.lat_true.to_numpy(float), df.lon_true.to_numpy(float), np.asarray(lat, float), np.asarray(lon, float)), float)


def err_utm(df, E, N, epsg: int) -> np.ndarray:
    from geoloc.geometry.crs import utm_to_latlon
    ok = np.isfinite(E) & np.isfinite(N)
    lat, lon = np.full(len(E), np.nan), np.full(len(E), np.nan)
    if ok.any():
        la, lo = utm_to_latlon(E[ok], N[ok], epsg)
        lat[ok], lon[ok] = la, lo
    return err_of(df, lat, lon)


def score_positions(df, err) -> dict:
    pos = np.isfinite(err)
    sig = df.sigma_m.to_numpy(float)
    ans = df.answered.to_numpy(bool) & pos
    s = B.score(err, sig, ans)
    pts = s.points.to_numpy(float)
    es = err / sig
    perfect = B.score(err, sig, pos)
    pp = perfect.points.to_numpy(float)
    alt = df.alt.to_numpy(float)
    out = {"frames_with_position": int(pos.sum()), "within_1sigma_pct_of_positions": float(100 * np.mean(es[pos] <= 1)),
           "imprecise_answered": int(np.sum(ans & (es > 1) & (es <= 8))), "wrong_answered": int(np.sum(ans & ~(es <= 8))),
           "points": float(pts.sum()), "accuracy": float(B.accuracy(pts)), "perfect_gate_points": float(np.sum(np.maximum(pp, 0)))}
    for name, (lo, hi) in zip(BAND_NAMES, BANDS):
        m = (alt >= lo) & (alt < hi) & pos
        out[f"n_{name}"] = int(m.sum())
        out[f"median_err_sigma_{name}"] = float(np.median(es[m])) if m.any() else float("nan")
        out[f"mean_err_sigma_{name}"] = float(np.mean(es[m])) if m.any() else float("nan")
        out[f"imprecise_answered_{name}"] = int(np.sum(m & ans & (es > 1) & (es <= 8)))
        out[f"within_1sigma_pct_{name}"] = float(100 * np.mean(es[m] <= 1)) if m.any() else float("nan")
        out[f"points_{name}"] = float(pts[(alt >= lo) & (alt < hi)].sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", action="append", default=[], help="other runs to score on their own answers (e.g. 29d0a8)")
    ap.add_argument("--epsg", type=int, default=32642)
    ap.add_argument("--out")
    a = ap.parse_args()
    d = find_run(a.run)
    df = pd.read_parquet(d / "per_image.parquet")
    C = combos(df)
    errs = {k: err_utm(df, *v, a.epsg) for k, v in C.items()}
    chain = np.isfinite(col(df, "v_prec_raw_e"))           # frames the chain ran on (a verified candidate); the others keep the run's answer
    chk = errs["all"] - df.err_m.to_numpy(float)
    run_err = df.err_m.to_numpy(float)
    errs = {k: np.where(chain, e, run_err) for k, e in errs.items()}
    rep = {"run": d.name, "frames_chain_ran": int(chain.sum()), "check_all_vs_run_err_m_max_abs": float(np.nanmax(np.abs(chk))) if np.isfinite(chk).any() else None,
           "check_frames_compared": int(np.isfinite(chk).sum()), "combos": {k: score_positions(df, e) for k, e in errs.items()}}
    for b in a.base:
        bd = pd.read_parquet(find_run(b) / "per_image.parquet")
        rep[f"base_{b}"] = score_positions(bd, err_of(bd, bd.lat, bd.lon))
        rep[f"base_{b}"]["check_vs_run_err_m_max_abs"] = float(np.nanmax(np.abs(err_of(bd, bd.lat, bd.lon) - bd.err_m.to_numpy(float))))
    print(json.dumps(rep, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
