"""Compare the per-candidate results of scripts/xoftr_variants.py runs: every pairing, the flipped candidates, and the time split.

    .venv/bin/python scripts/xoftr_variants_compare.py outputs/xoftr_tiles/variants/*.json [--min-inliers 15] [--out outputs/xoftr_tiles/variants/compare.json]

Pairings: for each pair of variants, over the candidates both have: verified-flag flips (A only / B only), inlier difference (median / p95 / max) and position
difference (median / p95 / max, metres) where both verified. `flipped candidates`: every candidate whose verified flag differs between at least two variants, with the
inliers each variant found and the distance of the inlier count to the verify threshold `--min-inliers`. Last: the median seconds per candidate split into stages.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

PARTS = ("render", "tensor", "backbone", "coarse", "fine", "heads", "net_other", "post", "ransac", "pnp", "other")


def q(s):
    s = pd.Series(s).dropna()
    return {"median": round(float(s.median()), 3), "p95": round(float(s.quantile(.95)), 3), "max": round(float(s.max()), 3)} if len(s) else {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--min-inliers", type=int, default=15)
    ap.add_argument("--out", default="outputs/xoftr_tiles/variants/compare.json")
    a = ap.parse_args(argv)
    runs = {}
    for f in a.files:
        d = json.loads(Path(f).read_text())
        if "rows" in d:
            runs[d["variant"]] = (pd.DataFrame(d["rows"]).set_index(["frame", "rank"]), d)
    names = list(runs)
    out = {"pairs": {}, "flipped": [], "time": {}}
    print("PRECISION FLAGS")
    for n in names:
        print(f"  {n:<16} {runs[n][1]['precision']}")
    print("\nPAIRINGS (A vs B; both-verified differences)")
    print(f"  {'A':<16} {'B':<16} {'flips':>5} {'A_only':>6} {'B_only':>6} {'inlier_diff med/p95/max':>26} {'position_diff_m med/p95/max':>30}")
    for x, y in itertools.combinations(names, 2):
        ix = runs[x][0].index.intersection(runs[y][0].index)
        A, B = runs[x][0].loc[ix], runs[y][0].loc[ix]
        both = A.verified & B.verified
        d = np.hypot(A.e - B.e, A.n - B.n)[both]
        di = (A.inliers - B.inliers).abs()[both]
        rec = {"candidates": len(ix), "flips": int((A.verified != B.verified).sum()), "A_only": int((A.verified & ~B.verified).sum()), "B_only": int((~A.verified & B.verified).sum()),
               "inlier_diff": q(di), "position_diff_m": q(d)}
        out["pairs"][f"{x} vs {y}"] = rec
        f3 = lambda r: "/".join(str(r.get(k, "-")) for k in ("median", "p95", "max"))      # noqa: E731
        print(f"  {x:<16} {y:<16} {rec['flips']:>5} {rec['A_only']:>6} {rec['B_only']:>6} {f3(rec['inlier_diff']):>26} {f3(rec['position_diff_m']):>30}")
    allv = pd.concat({n: runs[n][0].verified for n in names}, axis=1).dropna()
    inl = pd.concat({n: runs[n][0].inliers for n in names}, axis=1).loc[allv.index]
    nm = pd.concat({n: runs[n][0].n_matches for n in names}, axis=1).loc[allv.index]
    true = runs[names[0]][0].loc[allv.index].true_place
    flip = allv[allv.nunique(axis=1) > 1]
    print(f"\nFLIPPED CANDIDATES (verified flag differs between variants; verify threshold: {a.min_inliers} inliers + a plausible transform)")
    for (frame, rank), row in flip.iterrows():
        rec = {"frame": frame, "rank": int(rank), "true_place": bool(true.loc[(frame, rank)]),
               "variants": {n: {"verified": bool(row[n]), "inliers": int(inl.loc[(frame, rank), n]), "matches": int(nm.loc[(frame, rank), n]),
                                "plausible": bool(runs[n][0].loc[(frame, rank)].plausible)} for n in names}}
        gap = [abs(v["inliers"] - a.min_inliers) for v in rec["variants"].values()]
        rec["max_gap_to_threshold"] = int(max(gap))
        out["flipped"].append(rec)
        print(f"  {frame[:10]} {'TRUE ' if rec['true_place'] else 'wrong'} " + "  ".join(f"{n}:{v['inliers']}{'*' if v['verified'] else ''}/{v['matches']}m{'' if v['plausible'] else '(implausible)'}" for n, v in rec["variants"].items())
              + f"   gap to {a.min_inliers}: {rec['max_gap_to_threshold']}")
    print("  (* = verified, inliers/matches; borderline = every variant within a few inliers of the threshold)")
    print("\nSECONDS PER CANDIDATE, MEDIAN (second pass, CUDA synchronised)")
    print(f"  {'variant':<16} {'total':>7} " + " ".join(f"{p:>9}" for p in PARTS))
    for n in names:
        s = runs[n][1]["summary"]
        out["time"][n] = {"total": s["seconds_per_candidate_median"], **s["median_seconds_by_part"], "mean_total": s["seconds_per_candidate_mean"], "mean_by_part": s["mean_seconds_by_part"]}
        print(f"  {n:<16} {s['seconds_per_candidate_median']:>7.3f} " + " ".join(f"{s['median_seconds_by_part'][p]:>9.4f}" for p in PARTS))
    print("\nSECONDS PER CANDIDATE, MEAN")
    for n in names:
        s = runs[n][1]["summary"]
        print(f"  {n:<16} {s['seconds_per_candidate_mean']:>7.3f} " + " ".join(f"{s['mean_seconds_by_part'][p]:>9.4f}" for p in PARTS))
    Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
