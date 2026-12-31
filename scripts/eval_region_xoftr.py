"""A5: the fine stage on REAL ideaforge_dev with the coarse candidates of a finished run FIXED, for a given XoFTR weights file (base or region-tuned).

    export PYTHONPATH=.:scripts OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
    python scripts/eval_region_xoftr.py run --name base                                          # base weights (the run's own)      ~11 min
    python scripts/eval_region_xoftr.py run --name tuned --weights outputs/region_xoftr/run1/best.ckpt   # ~11 min
    python scripts/eval_region_xoftr.py compare --a base --b tuned                               # tables + paired sub_flight CIs

The run (default EXP-060+F4_fft_trt_nocroptta_S1coral) supplies the top-10 candidates (peak, rotation) and its config (verify settings, PnP, official attitude): only the fine stage is rerun
(pipeline.verify_candidates, as in the run). Rows: outputs/diagnostics/region_xoftr_gate/a5_<name>.parquet (per candidate) and a5_<name>_frames.parquet (per frame, with the verify signals).
Dev frames only. 'right' candidate = within 2 sigma of the truth; 'wrong' = more than 8 sigma.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

RUN = "EXP-060+F4_fft_trt_nocroptta_S1coral"
OUT = Path("outputs/diagnostics/region_xoftr_gate")


def cmd_run(a) -> int:
    from geoloc.eval.datasets import fine_image_path
    from geoloc.geometry.attitude import with_geometry
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.offline.map_store import PreparedMap
    from geoloc.verify.matchers import make_matcher
    from geoloc.verify.verify import verify_candidates
    R = Path("outputs/benchmark") / a.run / "ideaforge_dev"
    cfg = yaml.safe_load(open(R / "config.yaml"))
    v = cfg["verify"]
    if a.weights:
        v = {**v, "xoftr": {**(v.get("xoftr") or {}), "weights": a.weights}}
    p = pd.read_parquet(R / "per_image.parquet").sort_values("name").reset_index(drop=True)
    cand = pd.read_parquet(R / "candidates.parquet")
    meta = pd.read_parquet("data/processed/ideaforge_meta.parquet", filters=[("split", "==", "dev")]).set_index("filename")
    cam = with_geometry(yaml.safe_load(open("configs/cameras_ideaforge.yaml"))["cameras"], cfg)["IDEAFORGE_IR"]
    pmap = PreparedMap(Path("data/processed/maps/ideaforge_small_sat"), kind=v["map_kind"])
    matcher = make_matcher(v)
    te, tn, _ = latlon_to_utm(p.true_lat.to_numpy(), p.true_lon.to_numpy(), epsg=32643)
    p["te"], p["tn"] = te, tn
    sel = p.iloc[::a.every] if a.every > 1 else p
    OUT.mkdir(parents=True, exist_ok=True)
    crows, frows, t0 = [], [], time.time()
    for k, r in enumerate(sel.itertuples()):
        row = meta.loc[r.name].copy()
        row["name"] = r.name
        img = cv2.imread(str(fine_image_path(cfg, row)))[:, :, ::-1].copy()
        cc = cand[cand.name == r.name].sort_values("rank")
        peaks = [{"rank": int(q.rank), "e": float(q.e), "n": float(q.n), "score": float(q.score), "rotation_deg": float(q.rotation_deg)} for q in cc.itertuples()]
        res = verify_candidates(img, row, cam, pmap, peaks, matcher, v, cell_m=float(r.cell_m))
        for j, ck in enumerate(res.checks):
            d = np.hypot(ck.e - r.te, ck.n - r.tn) / r.sigma_m
            crows.append({"name": r.name, "rank": ck.rank, "dist_sigma": float(d), "n_inliers": int(ck.n_inliers), "verified": bool(ck.verified), "plausible": bool(ck.plausible),
                          "chosen": j == res.best, "time_s": ck.time_s, "inlier_ratio": ck.inlier_ratio, "pnp_status": (ck.pnp or {}).get("status", "")})
        ans = np.hypot(res.e - r.te, res.n - r.tn) / r.sigma_m
        frows.append({"name": r.name, "sub_flight": r.sub_flight, "agl": float(r.agl), "sigma_m": float(r.sigma_m), "ans_err_sigma": float(ans), "verified": res.best is not None,
                      **{k_: float(x) for k_, x in res.signals.items() if isinstance(x, (int, float, np.floating)) or np.isscalar(x)}})
        if (k + 1) % 25 == 0:
            print(f"{k + 1}/{len(sel)} frames, {(time.time() - t0) / (k + 1):.2f} s/frame", flush=True)
    pd.DataFrame(crows).to_parquet(OUT / f"a5_{a.name}.parquet")
    pd.DataFrame(frows).to_parquet(OUT / f"a5_{a.name}_frames.parquet")
    print(f"{len(frows)} frames in {time.time() - t0:.0f} s -> {OUT}")
    return 0


def ci(x_a, x_b, cl, n_boot=2000, seed=0):
    labels = pd.unique(cl)
    idx = {k: np.flatnonzero(cl == k) for k in labels}
    rng = np.random.default_rng(seed)
    d = np.asarray(x_b, float) - np.asarray(x_a, float)
    b = [np.mean(d[np.concatenate([idx[labels[j]] for j in rng.choice(len(labels), len(labels))])]) for _ in range(n_boot)]
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summarise(name: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    c = pd.read_parquet(OUT / f"a5_{name}.parquet")
    f = pd.read_parquet(OUT / f"a5_{name}_frames.parquet").sort_values("name").reset_index(drop=True)
    right = c.dist_sigma <= 2
    wrong = c.dist_sigma > 8
    has_truth = c.groupby("name").dist_sigma.min() <= 2                 # the truth is among the candidates
    ver_right = c[right].groupby("name").verified.any().reindex(has_truth.index[has_truth]).fillna(False)
    chosen = c[c.chosen]
    s = {"frames": len(f), "truth_in_top10": int(has_truth.sum()), "verified_given_truth_in_top10": float(ver_right.mean()),
         "inliers_right_median": float(c[right].n_inliers.median()), "inliers_wrong_median": float(c[wrong].n_inliers.median()),
         "inliers_right_q": [float(x) for x in c[right].n_inliers.quantile([.1, .5, .9])], "inliers_wrong_q": [float(x) for x in c[wrong].n_inliers.quantile([.1, .5, .9, .99])],
         "wrong_verified_share": float(c[wrong].verified.mean()), "wrong_chosen_frames": int((chosen.dist_sigma > 8).sum()),
         "refined_le1s": float((f.ans_err_sigma <= 1).mean()), "refined_1_2s": float(((f.ans_err_sigma > 1) & (f.ans_err_sigma <= 2)).mean()), "answer_gt8s": float((f.ans_err_sigma > 8).mean()),
         "time_per_candidate_s": float(c.time_s.median()), "pnp_ok_share_of_chosen": float((chosen.pnp_status == "ok").mean())}
    return s, c, f


def cmd_compare(a) -> int:
    sa, ca, fa = summarise(a.a)
    sb, cb, fb = summarise(a.b)
    out = {"a": {a.a: sa}, "b": {a.b: sb}, "paired_sub_flight": {}}
    for key, col, f in (("refined <=1 sigma", None, lambda d: (d.ans_err_sigma <= 1).to_numpy(float)), ("answer > 8 sigma", None, lambda d: (d.ans_err_sigma > 8).to_numpy(float)),
                        ("refined 1-2 sigma", None, lambda d: ((d.ans_err_sigma > 1) & (d.ans_err_sigma <= 2)).to_numpy(float))):
        out["paired_sub_flight"][key] = ci(f(fa), f(fb), fa.sub_flight.to_numpy())
    # distribution shift of the verify features of the chosen candidate (quantiles side by side)
    cols = [c for c in ("v_inliers", "v_inlier_ratio", "v_ratio_best_second", "v_inlier_margin", "v_inlier_spread", "v_pnp_rmse_px", "v_pnp_datt_deg", "v_n_verified", "v_rotation_deg", "v_log_scale") if c in fa and c in fb]
    shift = {}
    for c in cols:
        qa, qb = fa[c].quantile([.1, .5, .9]).tolist(), fb[c].quantile([.1, .5, .9]).tolist()
        shift[c] = {a.a: [round(x, 3) for x in qa], a.b: [round(x, 3) for x in qb], "median_change_pct": round(100 * (qb[1] - qa[1]) / (abs(qa[1]) + 1e-9), 1)}
    out["feature_shift"] = shift
    rows = [[k, f"{sa[k]:.3f}" if isinstance(sa[k], float) else sa[k], f"{sb[k]:.3f}" if isinstance(sb[k], float) else sb[k]] for k in sa if not k.endswith("_q")]
    md = ["| metric | " + a.a + " | " + a.b + " |", "|---|---|---|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    md += ["", "Paired sub_flight bootstrap, delta (b - a) [95 % CI]:", ""] + [f"- {k}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for k, v in out["paired_sub_flight"].items()]
    md += ["", "Verify-feature shift of the chosen candidate (q10 / q50 / q90):", "", "| feature | " + a.a + " | " + a.b + " | median change |", "|---|---|---|---|"]
    md += [f"| {c} | {v[a.a]} | {v[a.b]} | {v['median_change_pct']} % |" for c, v in shift.items()]
    (OUT / "a5_compare.json").write_text(json.dumps(out, indent=1, default=float))
    (OUT / "a5_compare.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "compare"])
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--name")
    ap.add_argument("--weights")
    ap.add_argument("--every", type=int, default=1, help="every N-th dev frame (smoke test)")
    ap.add_argument("--a")
    ap.add_argument("--b")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
