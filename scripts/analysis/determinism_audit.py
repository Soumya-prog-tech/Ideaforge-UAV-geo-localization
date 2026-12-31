"""Run-to-run differences between two bench runs with the same settings (read-only): every frame whose answer, position or points
differ, attributed to the first pipeline stage where the two runs diverge.

    PYTHONPATH=. python scripts/analysis/determinism_audit.py --a b05674 --b ca49f4 [--b-stage none] [--out audit.csv]

--b-stage none: run b's position is its precision chain's first solve (sig_v_prec_raw_*; the run's own position where the chain did not run),
so b can carry the precision chain (it changes no gate input). Stages compared, in pipeline order:
  coarse     dino_candidates (DINO top-K list) or cfog_order or the coarse signals (s1, s2, z) differ          -> encoder / FFT numerics
  verify     the per-candidate (rank, inliers, verified) lists differ on a candidate both runs checked          -> matcher numerics (XoFTR TRT)
             (MAGSAC++ via cv2 USAC gives identical output for identical matches whatever the global RNG seed or call history,
             OpenCV 4.10, tested: docs/analysis/determinism_b05674_ca49f4.md; so a differing count means the matches differ)
  time       a hard timeout in one run only (checked first); or the lists agree where both checked but one run checked fewer: soft budget /
             early exit (an inlier rule, so its root cause is an inlier count that differs: reported as verify when the counts differ)
  position   same candidates and counts, the answering position differs (> 0.01 m)                            -> match coordinates (numerics)
  gate       same position, the answered flag differs                                                        -> a gate input differs (named)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precision_offline as PO                                # noqa: E402

GATE2 = ["E", "s1", "s2", "ratio_s1_s2", "diff_s1_s2", "z", "heat_mean", "heat_std", "spread_top_m", "best_rotation_deg", "rotation_sharpness",
         "best_polarity", "s1_normal", "s1_inverted", "pol_gap", "cfog_top1_rank_dino", "cfog_top1_fused", "cfog_top1_s", "v_verified", "v_n_checked",
         "v_n_verified", "v_rank", "v_inliers", "v_matches", "v_inlier_ratio", "v_reproj_px", "v_rotation_deg", "v_log_scale", "v_anisotropy",
         "v_shear", "v_plausible", "v_shift_m", "v_inliers_2nd", "v_inlier_margin", "v_n_plausible", "v_reranked", "v_polarity", "v_inlier_spread",
         "v_pnp_ok", "v_pnp_rmse_px", "v_pnp_datt_deg", "v_pnp_dh_frac", "v_pnp_anchor_dist_m", "sigma_m"]


def checks(s) -> list:
    if not isinstance(s, str) or not s:
        return []
    return [(c["rank"], c["inliers"], bool(c["verified"])) for c in json.loads(s)]


def same(x, y) -> bool:
    return (isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y)) or x == y


def gate_col(df, f):
    return df[f] if f in df else df.get(f"sig_{f}")


def attribute(ra, rb) -> tuple:
    if bool(ra.hard_deadline) != bool(rb.hard_deadline):
        return "time", f"hard timeout in run {'a' if ra.hard_deadline else 'b'} ({max(ra.seconds, rb.seconds):.1f} s; the other {min(ra.seconds, rb.seconds):.1f} s)"
    if ra.dino_candidates != rb.dino_candidates:
        return "coarse", "DINO candidate list differs"
    if ra.cfog_order != rb.cfog_order:
        return "coarse", "CFOG/MIND order differs (same DINO list)"
    for f in ("sig_s1", "sig_s2", "sig_z"):
        if not same(float(ra[f]), float(rb[f])):
            return "coarse", f"{f[4:]} differs, same candidate lists"
    ca, cb = checks(ra.verify_checks), checks(rb.verify_checks)
    n = min(len(ca), len(cb))
    for i in range(n):
        if ca[i] != cb[i]:
            what = f"candidate {i + 1} (rank {ca[i][0]}): inliers {ca[i][1]} vs {cb[i][1]}, verified {ca[i][2]} vs {cb[i][2]}"
            return "verify", what
    if len(ca) != len(cb):
        short, r = ("a", ra) if len(ca) < len(cb) else ("b", rb)
        why = "hard timeout" if r.hard_deadline else "soft budget" if r.soft_deadline else "early exit" if r.early_exit else "other stop"
        return "time", f"run {short} checked {min(len(ca), len(cb))} vs {max(len(ca), len(cb))} candidates: {why}"
    return None, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--b-stage", default="none", choices=["none", "run"])
    ap.add_argument("--epsg", type=int, default=32642)
    ap.add_argument("--out")
    a = ap.parse_args()
    A = pd.read_parquet(PO.find_run(a.a) / "per_image.parquet").set_index("filename")
    B = pd.read_parquet(PO.find_run(a.b) / "per_image.parquet").set_index("filename").loc[A.index]
    ea = A.err_m.to_numpy(float)
    if a.b_stage == "none":
        chain = np.isfinite(PO.col(B, "v_prec_raw_e"))
        eb = np.where(chain, PO.err_utm(B.reset_index(), PO.col(B, "v_prec_raw_e"), PO.col(B, "v_prec_raw_n"), a.epsg), B.err_m.to_numpy(float))
    else:
        eb = B.err_m.to_numpy(float)
    ans_a, ans_b = A.answered.to_numpy(bool), B.answered.to_numpy(bool)
    sb = PO.B.score(eb, B.sigma_m.to_numpy(float), ans_b & np.isfinite(eb)).points.to_numpy(float)
    pa = A.points.to_numpy(float)
    rows = []
    for i, f in enumerate(A.index):
        pos_diff = not (same(ea[i], eb[i]) or (np.isfinite(ea[i]) and np.isfinite(eb[i]) and abs(ea[i] - eb[i]) <= 0.01))
        if not (pos_diff or ans_a[i] != ans_b[i] or pa[i] != sb[i]):
            continue
        ra, rb = A.loc[f], B.loc[f]
        stage, what = attribute(ra, rb)
        if stage is None:
            if pos_diff:
                stage, what = "position", "same candidates and inlier counts; the answering position differs"
                if same(float(ra.sig_v_inliers), float(rb.sig_v_inliers)) and not same(float(ra.sig_v_matches), float(rb.sig_v_matches)):
                    what += f" (v_matches {ra.sig_v_matches:.0f} vs {rb.sig_v_matches:.0f})"
            else:
                stage = "gate"
                diffs = [g for g in GATE2 if g in ("E",) or f"sig_{g}" in A]
                d = [g for g in diffs if not same(float(gate_col(ra, g)), float(gate_col(rb, g)))]
                what = "gate inputs differing: " + ", ".join(d[:6]) if d else "no logged gate input differs"
        if stage == "verify" and same(float(ra.sig_v_matches), float(rb.sig_v_matches)) and not same(float(ra.sig_v_inliers), float(rb.sig_v_inliers)):
            what += " | chosen candidate: same v_matches count, different inliers (match coordinates differ: MAGSAC++ is deterministic, see the doc)"
        rows.append({"filename": f, "alt": ra.alt, "stage": stage, "detail": what, "answered_a": ans_a[i], "answered_b": ans_b[i],
                     "err_a": ea[i], "err_b": eb[i], "points_a": pa[i], "points_b": sb[i], "delta_points": sb[i] - pa[i],
                     "early_exit_a": bool(ra.early_exit), "early_exit_b": bool(rb.early_exit), "soft_a": bool(ra.soft_deadline),
                     "soft_b": bool(rb.soft_deadline), "hard_a": bool(ra.hard_deadline), "hard_b": bool(rb.hard_deadline),
                     "n_checked_a": len(checks(ra.verify_checks)), "n_checked_b": len(checks(rb.verify_checks))})
    D = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 110)
    print(f"frames {len(A)}; differing {len(D)}; points a {pa.sum():.0f}, b ({a.b_stage}) {sb.sum():.0f}, delta {sb.sum() - pa.sum():+.0f}")
    if len(D):
        print(D.groupby("stage").agg(frames=("stage", "size"), delta_points=("delta_points", "sum"),
                                     outcome_changed=("delta_points", lambda v: int((v != 0).sum()))).to_string())
        print(D.sort_values(["stage", "alt"])[["filename", "alt", "stage", "delta_points", "points_a", "points_b", "err_a", "err_b",
                                                "answered_a", "answered_b", "detail"]].round(1).to_string(index=False))
    if a.out:
        D.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
