#!/usr/bin/env python
"""Offline sweep of the three-way coarse re-rank weights (geoloc/coarse/cfog_rerank.py, descriptor cfog+mind) on one logged run (CPU, seconds).

    PYTHONPATH=. python scripts/analysis/rerank3_sweep.py --run RUN.parquet --dataset syn_hw1x --groups GROUPS_DIR \
        [--check-2way OTHER.parquet] [--out DIR]

RUN.parquet = a per_image table of a cfog+mind run: every frame's pool (dino_candidates: rank, e, n, score, cfog, mind) with both
descriptor scores, so fused = z_dino + a_cfog z_cfog + a_mind z_mind (geoloc.coarse.cfog_rerank.zscore / fuse_all, the served functions)
can be recomputed for any pair; the pool itself does not depend on the weights.
Truth candidate = bench's definition (bench/metrics/frames.py): a pool entry whose centre is within truth_candidate_sigma x sigma_m of the
truth. Per frame and pair: r = the fused-order rank of the first truth candidate (NaN: none in the pool).
  top1  = share of frames with r == 1        top15 = share with r <= verify.top_k (15: the candidates verify tries)
over ALL frames of the run (frames with no truth in the pool count as misses for every pair, so the shares are comparable).

Choice rule (fixed before the run was looked at, 2026-11-30): the pair with the highest mean top1 over the spatial groups (GROUPS_DIR/<g>/
per_image.parquet: the 5 groups of 10 km squares used for the gate leave-one-out); ties (equal mean) -> the smaller a_cfog + a_mind, then the
smaller a_cfog. Out of fold: for each group, the pair chosen on the other groups by the same rule, scored on the held-out group.
Checks: at the run's own weights the recomputed order equals the logged cfog_order (every frame); with --check-2way (a MIND-only run of the
same frames), a_cfog 0, a_mind = that run's MIND alpha reproduces its logged order.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import itertools

from bench.core import experiment as X
from geoloc.coarse import cfog_rerank as C
from geoloc.geometry.crs import latlon_to_utm

GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
TOP_K = 15
BANDS = [0, 600, 1200, 2000, np.inf]


def pools(df: pd.DataFrame, epsg: int, k_sigma: float) -> list:
    """Per frame: dict(z_dino, z_cfog, z_mind (over the pool, rank order), truth (bool per entry), order (logged cfog_order))."""
    out = []
    te, tn, _ = latlon_to_utm(df.lat_true.to_numpy(float), df.lon_true.to_numpy(float), epsg=epsg)
    for i, r in enumerate(df.itertuples(index=False)):
        c = sorted(json.loads(r.dino_candidates or "[]"), key=lambda x: int(x["rank"]))
        if not c:
            out.append(None)
            continue
        g = lambda k, c=c: np.array([np.nan if x.get(k) is None else float(x[k]) for x in c])
        e, n = g("e"), g("n")
        truth = np.hypot(e - te[i], n - tn[i]) <= k_sigma * float(r.sigma_m)
        out.append({"z_dino": C.zscore(g("score")), "z_cfog": C.zscore(g("cfog")), "z_mind": C.zscore(g("mind")) if "mind" in c[0] else None,
                    "truth": truth, "order": json.loads(r.cfog_order or "[]")})
    return out


def order_of(p: dict, ac: float, am: float) -> np.ndarray:
    z = {"cfog": p["z_cfog"], "mind": p["z_mind"]}
    return np.argsort(-C.fuse_all(p["z_dino"], z, {"cfog": ac, "mind": am}), kind="stable")


def truth_rank(p, ac, am) -> float:
    if p is None or not p["truth"].any():
        return np.nan
    o = order_of(p, ac, am)
    return float(np.flatnonzero(p["truth"][o])[0] + 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--groups", required=True, type=Path)
    ap.add_argument("--run-alphas", type=float, nargs=2, default=(0.3, 0.3), metavar=("A_CFOG", "A_MIND"), help="the run's own weights")
    ap.add_argument("--check-2way", type=Path)
    ap.add_argument("--mind-alpha-2way", type=float, default=1.5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    ds = X.load_dataset(a.dataset)
    epsg = int(json.loads((Path(ds["preprocess"]) / "map/manifest.json").read_text())["epsg"])
    ks = float(ds.get("truth_candidate_sigma", 8))
    df = pd.read_parquet(a.run)
    assert (df.rerank_descriptor == "cfog+mind").all(), "not a cfog+mind run"
    P = pools(df, epsg, ks)

    # check 1: the logged order at the run's weights (from the run's dino_candidates "fused" order = cfog_order)
    ac0, am0 = a.run_alphas
    bad = sum(1 for p in P if p is not None and p["order"] and list(order_of(p, ac0, am0) + 1) != p["order"])
    print(f"check: recomputed order at the run's weights ({ac0:g}, {am0:g}) = logged cfog_order on "
          f"{sum(p is not None and bool(p['order']) for p in P) - bad} / {sum(p is not None and bool(p['order']) for p in P)} frames")
    if a.check_2way:
        o2 = pd.read_parquet(a.check_2way).set_index("filename")
        same = tot = 0
        for fn, p in zip(df.filename, P):
            if p is None or fn not in o2.index:
                continue
            logged = json.loads(o2.at[fn, "cfog_order"] or "[]")
            if logged:
                tot += 1
                same += list(order_of(p, 0.0, a.mind_alpha_2way) + 1) == logged
        print(f"check: (0, {a.mind_alpha_2way:g}) reproduces the MIND-only run's logged order on {same} / {tot} frames")

    R = {(ac, am): np.array([truth_rank(p, ac, am) for p in P]) for ac in GRID for am in GRID}
    alt = df.alt.to_numpy(float)
    group = pd.Series(index=df.filename, dtype=object)
    for gd in sorted(a.groups.iterdir()):
        group.loc[pd.read_parquet(gd / "per_image.parquet").filename] = gd.name
    group = group.to_numpy()
    assert pd.notna(group).all(), "a frame without a group"
    G = sorted(set(group))

    def rate(r, sel, k):
        return float(np.mean((r[sel] <= k) & np.isfinite(r[sel])))

    def choose(sel_groups):
        best = None
        for (ac, am), r in R.items():
            m = np.mean([rate(r, group == g, 1) for g in sel_groups])
            key = (-m, ac + am, ac)
            if best is None or key < best[0]:
                best = (key, (ac, am), m)
        return best[1], best[2]

    pick, m = choose(G)
    print(f"\nchosen pair (a_cfog, a_mind) = {pick}: mean top1 over {len(G)} groups {m:.4f}")
    ref = {"DINO only (0, 0)": (0.0, 0.0), "current MIND (0, 1.5)": (0.0, 1.5), f"chosen {pick}": pick}
    rows = []
    for name, pr in ref.items():
        r = R[pr]
        lo = list(itertools.pairwise(BANDS))
        for b0, b1 in lo + [(0, np.inf)]:
            sel = (alt >= b0) & (alt < b1)
            rows.append({"pair": name, "band": "all" if b1 == np.inf and b0 == 0 else f"{b0:g}-{b1:g}", "n": int(sel.sum()),
                         "top1": int(((r == 1) & sel).sum()), "top15": int(((r <= TOP_K) & sel).sum()), "rank>15": int(((r > TOP_K) & sel).sum()),
                         "no truth in pool": int((np.isnan(r) & sel).sum())})
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    oof = []
    for g in G:
        pr, _ = choose([h for h in G if h != g])
        sel = group == g
        oof.append({"held-out group": g, "n": int(sel.sum()), "pair chosen on the others": pr,
                    "top1 chosen": int((R[pr][sel] == 1).sum()), "top1 (0, 1.5)": int((R[(0.0, 1.5)][sel] == 1).sum()),
                    "top1 (0, 0)": int((R[(0.0, 0.0)][sel] == 1).sum())})
    oof = pd.DataFrame(oof)
    print("\nout of fold:\n" + oof.to_string(index=False))
    grid = pd.DataFrame([{"a_cfog": ac, "a_mind": am, "top1": int((r == 1).sum()), "top15": int((r <= TOP_K).sum()),
                          "mean_group_top1": np.mean([rate(r, group == g, 1) for g in G])} for (ac, am), r in R.items()])
    print("\ntop1 (frames) by a_cfog (rows) x a_mind (columns):\n" + grid.pivot(index="a_cfog", columns="a_mind", values="top1").to_string())
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        grid.to_csv(a.out / "grid.csv", index=False)
        tab.to_csv(a.out / "bands.csv", index=False)
        oof.to_csv(a.out / "out_of_fold.csv", index=False)
        (a.out / "choice.json").write_text(json.dumps({"a_cfog": pick[0], "a_mind": pick[1], "mean_group_top1": m, "run": str(a.run),
                                                       "rule": "max mean top1 over spatial groups; ties -> smaller sum, then smaller a_cfog"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
