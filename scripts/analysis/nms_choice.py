"""Clean re-choice of the high-altitude NMS rule (radius_frac, pool k, above_m) on SYNTHETIC frames only (dataset-3/4; d1 has no frame above
351 m), user request 2026-11-29. Input: shards of `mind_rerank.py probe` (frames >= 600 m, SETTINGS grid), MIND re-rank at the fitted alpha.

Rule, fixed before the probe output was read: for every above_m in ABOVE and every setting, count the frames whose truth candidate is first
after the MIND re-rank when frames >= above_m use the setting and frames below use the default (first SETTINGS entry = 0.5 / 50, what P'
does without the rule). Highest count wins; ties go to the smaller change (higher above_m, then the setting listed earlier = wider radius,
smaller pool). Also reported: top-10 and per-band top-1.

    PYTHONPATH=$PWD python scripts/analysis/nms_choice.py --alpha 1.5 --set syn4p0_pr0:pr0of8:configs/datasets/pp_syn4_p0_ncf.yaml ... --out x.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_rerank as M  # noqa: E402

ABOVE = [600, 800, 1000, 1200, 1500]


def positions(label, ref, ds_yaml, alpha):
    from geoloc.geometry.crs import latlon_to_utm
    pr = pd.read_parquet(M.OUT / f"{label}_probe.parquet")
    rd = M.run_dir(REPO, ref)
    ds = yaml.safe_load((REPO / ds_yaml).read_text())
    man = json.loads(((REPO / ds["preprocess"]).resolve() / "map/manifest.json").read_text())
    epsg, ks = int(man["epsg"]), float(ds.get("truth_candidate_sigma", 8))
    per = pd.read_parquet(rd / "per_image.parquet").set_index("filename")
    meta = pd.read_csv(REPO / ds["metadata"]).set_index("filename")
    out = []
    for (fn, rf, k), g in pr.groupby(["filename", "radius_frac", "k"], sort=False):
        g = g.sort_values("rank")
        te, tn, _ = latlon_to_utm(float(meta.at[fn, "lat_gtruth"]), float(meta.at[fn, "lon_gtruth"]), epsg=epsg)
        truth = M.truth_marks(g.to_dict("records"), float(te), float(tn), ks * float(per.at[fn, "sigma_m"]))
        sm = g.s_mind.to_numpy(float)
        sm = np.where(np.isfinite(sm), sm, np.nanmin(sm) if np.isfinite(sm).any() else 0.0)
        out.append({"fn": fn, "alt": float(g.alt.iloc[0]), "rf": rf, "k": int(k), "pos": M.fused_pos(g.score.to_numpy(float), sm, alpha, truth)})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--set", action="append", required=True, help="label:ref:dataset_yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.concat([positions(*s.split(":"), a.alpha) for s in a.set], ignore_index=True)
    settings = [(float(rf), int(k)) for rf, k in M.SETTINGS]
    default = settings[0]
    piv = df.pivot_table(index=["fn", "alt"], columns=["rf", "k"], values="pos", aggfunc="first").reset_index()
    print(f"{len(piv)} synthetic frames >= 600 m; MIND alpha {a.alpha:g}", flush=True)
    rows = []
    for above in ABOVE:
        hi = piv.alt >= above
        for st in settings:
            pos = np.where(hi, piv[st], piv[default])
            rows.append({"above_m": above, "radius_frac": st[0], "k": st[1], "top1": int(np.sum(pos == 1)), "top10": int(np.sum(pos <= 10)),
                         "n": len(piv), "top1_ge1000": int(np.sum((pos == 1) & (piv.alt >= 1000))), "n_ge1000": int(np.sum(piv.alt >= 1000))})
    t = pd.DataFrame(rows)
    t.to_csv(a.out, index=False)
    print(t.to_string(index=False))
    order = {st: i for i, st in enumerate(settings)}
    t["tie"] = [(-r.above_m, order[(r.radius_frac, r.k)]) for r in t.itertuples()]
    best = t.sort_values(["top1", "tie"], ascending=[False, True]).iloc[0]
    if (best.radius_frac, best.k) == default:
        print(f"CHOSEN: no high-altitude rule (default {default} everywhere is best; top-1 {best.top1}/{best.n})")
    else:
        print(f"CHOSEN: high_alt_nms above_m {best.above_m}, radius_frac {best.radius_frac}, k {best.k} (top-1 {best.top1}/{best.n}; "
              f"default everywhere {int(t[(t.radius_frac == default[0]) & (t.k == default[1])].top1.iloc[0])})")


if __name__ == "__main__":
    main()
