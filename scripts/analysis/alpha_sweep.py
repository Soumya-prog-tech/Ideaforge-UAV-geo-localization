"""Clean re-choice of the re-rank fusion weights (MIND alpha, CFOG alpha) on fit data only (d1 + synthetic dataset-3/4), user request 2026-11-29.

Reuses scripts/analysis/mind_rerank.py (its truth-candidate rule, MIND window recovery, z-score fusion) on scored base runs, and sweeps alpha:
    fused order = z_dino + alpha * z_desc over each frame's pool; metric = the first truth candidate at position 1 (top-1) / within 10 (top-10),
    over frames whose pool holds a truth candidate. MIND uses the pessimistic and optimistic window recovery (both reported, choice on their mean).
Choice rule (fixed before looking): the alpha with the highest mean top-1 over the two domains (d1, synthetic), ties to the smaller alpha.

    PYTHONPATH=$PWD python scripts/analysis/alpha_sweep.py --set d1:d1clean:9bbdae:configs/datasets/pp_d1_ncf.yaml \
        --set syn:syn4p0_sh0:sh0of8:configs/datasets/pp_syn4_p0_ncf.yaml ... --out outputs/analysis/alpha_sweep.csv
No Pokhran evaluation frame is read.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_rerank as M  # noqa: E402

ALPHAS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


def frames(label, ref, ds_yaml):
    """Per frame: dino score, cfog score, mind pess / opt, truth flags (same construction as mind_rerank.frame_table)."""
    import json

    import yaml
    from geoloc.geometry.crs import latlon_to_utm
    sc = pd.read_parquet(M.OUT / f"{label}_score.parquet")
    rd = M.run_dir(REPO, ref)
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    nb = int(cfg["coarse"]["cfog"]["rot_neighbours"])
    ds = yaml.safe_load((REPO / ds_yaml).read_text())
    man = json.loads(((REPO / ds["preprocess"]).resolve() / "map/manifest.json").read_text())
    epsg, ks = int(man["epsg"]), float(ds.get("truth_candidate_sigma", 8))
    per = pd.read_parquet(rd / "per_image.parquet").set_index("filename")
    meta = pd.read_csv(REPO / ds["metadata"]).set_index("filename")
    out = []
    for fn, g in sc.groupby("filename", sort=False):
        g = g.sort_values("rank")
        te, tn, _ = latlon_to_utm(float(meta.at[fn, "lat_gtruth"]), float(meta.at[fn, "lon_gtruth"]), epsg=epsg)
        truth = M.truth_marks(g.to_dict("records"), float(te), float(tn), ks * float(per.at[fn, "sigma_m"]))
        if not truth.any():
            continue
        rv = M.recover(g, nb)
        out.append({"alt": float(per.at[fn, "alt"]), "s": g.score.to_numpy(float), "cfog": g.cfog_saved.to_numpy(float),
                    "pess": np.where(truth, rv["mind_lo"], rv["mind_hi"]), "opt": np.where(truth, rv["mind_hi"], rv["mind_lo"]), "truth": truth})
    return out


def rates(fr, desc, alpha):
    pos = np.array([M.fused_pos(f["s"], np.nan_to_num(f[desc], nan=np.nanmin(f[desc]) if np.isfinite(f[desc]).any() else 0.0), alpha, f["truth"])
                    for f in fr])
    return float(np.mean(pos == 1)), float(np.mean(pos <= 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="domain:label:ref:dataset_yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dom = {}
    for s in a.set:
        d, label, ref, ds = s.split(":")
        dom.setdefault(d, []).extend(frames(label, ref, ds))
    print({d: len(v) for d, v in dom.items()}, "frames with a truth candidate in the pool", flush=True)
    rows = []
    for desc in ("cfog", "pess", "opt"):
        for al in ALPHAS:
            r = {"desc": desc, "alpha": al}
            for d, fr in dom.items():
                r[f"{d}_top1"], r[f"{d}_top10"] = rates(fr, desc, al)
                hi = [f for f in fr if f["alt"] >= 1000]
                if hi:
                    r[f"{d}_ge1000_top1"] = rates(hi, desc, al)[0]
            r["mean_top1"] = float(np.mean([r[f"{d}_top1"] for d in dom]))
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(a.out, index=False)
    print(t.round(4).to_string(index=False))
    mind = t[t.desc.isin(["pess", "opt"])].groupby("alpha").mean_top1.mean()
    cf = t[t.desc == "cfog"].set_index("alpha").mean_top1
    pick = lambda s: float(s[s == s.max()].index.min())                                                  # noqa: E731
    print(f"CHOSEN (fit data only): MIND alpha {pick(mind):g} (mean top-1 {mind.max():.4f}); CFOG alpha {pick(cf):g} (mean top-1 {cf.max():.4f})")


if __name__ == "__main__":
    main()
