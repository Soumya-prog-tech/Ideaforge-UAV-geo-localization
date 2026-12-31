"""A2: why a run answered wrong. For every frame the run answered with < -20 points: the truth candidate (the top-10 coarse candidate nearest the truth), the chosen
candidate, XoFTR inliers, whether each verified and WHICH plausibility test failed (rerun of the fine stage on that candidate with the run's own config; dev frames only).

    export PYTHONPATH=.:scripts
    python scripts/audit_wrong_answers.py [--run EXP-060+F4_fft_trt_nocroptta_S1coral] [--json outputs/diagnostics/region_xoftr_gate_a2.json]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="EXP-060+F4_fft_trt_nocroptta_S1coral")
    ap.add_argument("--set", default="ideaforge_dev")
    ap.add_argument("--json", default="outputs/diagnostics/region_xoftr_gate_a2.json")
    a = ap.parse_args(argv)
    from geoloc.eval.datasets import fine_image_path
    from geoloc.geometry.attitude import with_geometry
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.offline.map_store import PreparedMap
    from geoloc.verify.matchers import make_matcher
    from geoloc.verify.verify import check_candidate, homography_checks
    R = Path("outputs/benchmark") / a.run / a.set
    cfg = yaml.safe_load(open(R / "config.yaml"))
    v, scoring = cfg["verify"], cfg["scoring"]
    p = pd.read_parquet(R / "per_image.parquet").sort_values("name").reset_index(drop=True)
    cand, chk = pd.read_parquet(R / "candidates.parquet"), pd.read_parquet(R / "checks.parquet")
    meta = pd.read_parquet("data/processed/ideaforge_meta.parquet", filters=[("split", "==", "dev")]).set_index("filename")
    cam = with_geometry(yaml.safe_load(open("configs/cameras_ideaforge.yaml"))["cameras"], cfg)["IDEAFORGE_IR"]
    pmap = PreparedMap(Path("data/processed/maps/ideaforge_small_sat"), kind=v["map_kind"])
    matcher = make_matcher(v)
    te, tn, _ = latlon_to_utm(p.true_lat.to_numpy(), p.true_lon.to_numpy(), epsg=32643)
    p["te"], p["tn"] = te, tn
    wrong = p[p.answer_oof.astype(bool) & (p.points_oof <= -20)]
    out = []
    for r in wrong.itertuples():
        cc = cand[cand.name == r.name].copy()
        cc["ds"] = np.hypot(cc.e - r.te, cc.n - r.tn) / r.sigma_m
        kk = chk[chk.name == r.name].set_index("rank")
        cc = cc.set_index("rank").join(kk[["n_inliers", "verified", "chosen"]])
        row = meta.loc[r.name].copy()
        row["name"] = r.name
        img = cv2.imread(str(fine_image_path(cfg, row)))[:, :, ::-1].copy()
        rec = {"name": r.name, "agl": float(r.agl), "err_sigma": float(r.err_sigma), "sub_flight": r.sub_flight, "answer": "coarse top-1" if not bool(cc.chosen.any()) else "verified candidate"}
        for tag, rk in (("truth", int(cc.ds.idxmin())), ("chosen", int(cc.index[cc.chosen.astype(bool)][0]) if bool(cc.chosen.any()) else None)):
            if rk is None:
                continue
            pk = cc.loc[rk]
            peak = {"rank": rk, "e": float(pk.e), "n": float(pk.n), "score": float(pk.score), "rotation_deg": float(pk.rotation_deg)}
            ck = check_candidate(img, row, cam, pmap, peak, matcher, v, float(r.verify_gsd_m), float(r.verify_margin_m), debug=False)
            pr, parts = ck.parts or {}, ck.parts or {}
            limits = v["plausible"]
            fails = [k for k, lim in (("rotation_deg", limits["max_rotation_deg"]), ("log_scale", limits["max_log_scale"]), ("anisotropy", limits["max_anisotropy"]),
                                      ("shear", limits["max_shear"]), ("perspective", limits["max_perspective"])) if k in parts and abs(parts[k]) > lim]
            rec[tag] = {"rank": rk, "dist_sigma": float(pk.ds), "n_inliers": int(ck.n_inliers), "verified": bool(ck.verified), "plausible": bool(ck.plausible),
                        "failed_checks": fails, "parts": {k: round(float(x), 3) for k, x in parts.items()}, "coarse_rotation_deg": peak["rotation_deg"],
                        "pnp": (ck.pnp or {}).get("status", "")}
        out.append(rec)
        print(json.dumps(rec, default=float))
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
