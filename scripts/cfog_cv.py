"""Choose the CFOG fusion weight alpha and GSD divisor out of fold, from one coarse run with coarse.cfog enabled.

    python scripts/cfog_cv.py --run C2_pool --set ideaforge_dev [--group region_group] [--alphas 0 0.25 0.5 ...] [--name cfog_cv]

Needs a run whose per_image.parquet has the `cfog_pool` column (geoloc/coarse/cfog_rerank.py: every one of the K = 50 pool candidates'
DINOv2 z-score and CFOG score at each gsd_div). Fused = z_dino + alpha z_cfog(d), z-scored over the frame's K candidates (the same
formula the pipeline uses), so any (d, alpha) can be scored offline without rerunning the coarse search.

For every (d, alpha): top-1 within 1 sigma and 8 sigma, top-10 within 8 sigma (candidate error / sigma_m of the frame, truth =
true_lat / true_lon). Out of fold: for each held-out `--group` value (default region_group) the (d, alpha) with the best
top-1 within 8 sigma on the OTHER groups (ties: top-10, then the smaller alpha) is applied to the held-out frames; the pooled
held-out numbers are the honest estimate. The full curves (top-1 and top-10 against alpha, per d) are written too.
Writes outputs/diagnostics/<name>.md / .json / .png. Dev sets only; nothing is changed in the run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geoloc.coarse.cfog_rerank import zscore

ALPHAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, float("inf"))


def load_pool(per_image: pd.DataFrame, epsg: int = 32643):
    """[(frame row, e, n, z_dino (K,), {d: s_cfog (K,)}, err_sigma (K,))] for the frames with a pool."""
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    out = []
    for _, r in per_image.iterrows():
        pool = r.get("cfog_pool")
        if not isinstance(pool, str) or not pool:
            continue
        rows = json.loads(pool)
        te, tn = tr.transform(r.true_lon, r.true_lat)
        e = np.array([x["e"] for x in rows]); n = np.array([x["n"] for x in rows])
        err = np.hypot(e - te, n - tn) / float(r.sigma_m)
        ds = sorted({int(k.split("_d")[1]) for k in rows[0] if k.startswith("s_cfog_d")})
        sc = {d: np.array([np.nan if x[f"s_cfog_d{d}"] is None else x[f"s_cfog_d{d}"] for x in rows], float) for d in ds}
        out.append((r, np.array([x["z_dino"] for x in rows]), sc, err))
    return out


def metrics(pool, d: int, alpha: float) -> pd.DataFrame:
    """Per frame: top-1 within 1 / 8 sigma, top-10 within 8 sigma for the fused order at (d, alpha)."""
    recs = []
    for r, zd, sc, err in pool:
        zc = zscore(sc[d])
        f = zc if np.isinf(alpha) else zd + alpha * zc
        order = np.argsort(-f, kind="stable")
        recs.append({"name": r["name"], "top1_1s": err[order[0]] <= 1, "top1_8s": err[order[0]] <= 8,
                     "top10_8s": bool((err[order[:10]] <= 8).any()), "truth_in_pool": bool((err <= 8).any())})
    return pd.DataFrame(recs)


def sweep(pool, divs, alphas) -> dict:
    return {(d, a): metrics(pool, d, a) for d in divs for a in alphas}


def oof(pool, groups: np.ndarray, grid: dict) -> pd.DataFrame:
    """Out-of-fold choice by `groups`: per held-out group the best (d, alpha) on the other groups; returns the held-out frames' rows with
    the chosen setting."""
    names = np.array([r["name"] for r, *_ in pool])
    rows = []
    for g in sorted(set(groups)):
        te, tr = groups == g, groups != g
        best, best_key = None, None
        for (d, a), m in grid.items():
            mt = m[tr]
            key = (mt.top1_8s.mean(), mt.top10_8s.mean(), -(a if np.isfinite(a) else 1e9))
            if best_key is None or key > best_key:
                best, best_key = (d, a), key
        m = grid[best][te].copy()
        m["group"], m["chosen_d"], m["chosen_alpha"] = g, best[0], best[1]
        rows.append(m)
    return pd.concat(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="benchmark run name (outputs/benchmark/<run>/<set>)")
    ap.add_argument("--set", default="ideaforge_dev")
    ap.add_argument("--group", default="region_group")
    ap.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    ap.add_argument("--epsg", type=int, default=32643)
    ap.add_argument("--name", default="cfog_cv")
    a = ap.parse_args()
    if "test" in a.set:
        raise SystemExit("dev sets only")
    d = pd.read_parquet(Path("outputs/benchmark") / a.run / a.set / "per_image.parquet")
    pool = load_pool(d, a.epsg)
    if not pool:
        raise SystemExit(f"{a.run}: no cfog_pool column (run with coarse.cfog enabled)")
    divs = sorted(pool[0][2])
    grid = sweep(pool, divs, a.alphas)
    groups = d.set_index("name").loc[[r["name"] for r, *_ in pool], a.group].to_numpy()
    base = grid[(divs[0], 0.0)]
    cur = {k: [round(100 * m[c].mean(), 2) for c in ("top1_1s", "top1_8s", "top10_8s")] for k, m in grid.items()}
    o = oof(pool, groups, grid)
    out = {"run": a.run, "n": len(pool), "group": a.group, "divs": divs, "alphas": [str(x) for x in a.alphas],
           "curves": {f"d{d}": {str(al): cur[(d, al)] for al in a.alphas} for d in divs},
           "dino_only": [round(100 * base[c].mean(), 2) for c in ("top1_1s", "top1_8s", "top10_8s")],
           "pool_recall_8s": round(100 * base.truth_in_pool.mean(), 2),
           "oof": {"top1_1s": round(100 * o.top1_1s.mean(), 2), "top1_8s": round(100 * o.top1_8s.mean(), 2), "top10_8s": round(100 * o.top10_8s.mean(), 2),
                   "chosen": o.groupby("group")[["chosen_d", "chosen_alpha"]].first().reset_index().astype(str).to_dict("records")}}
    p = Path("outputs/diagnostics")
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{a.name}.json").write_text(json.dumps(out, indent=1))
    lines = [f"# CFOG alpha / GSD, out of fold by {a.group} ({a.run}, {len(pool)} frames)", "",
             f"DINOv2 only (alpha 0): top-1 <= 1s {out['dino_only'][0]}, <= 8s {out['dino_only'][1]}, top-10 <= 8s {out['dino_only'][2]}; "
             f"the K = 50 pool contains a candidate within 8 sigma for {out['pool_recall_8s']} % of the frames (the ceiling of any rerank).", "",
             f"Out of fold: top-1 <= 1s {out['oof']['top1_1s']}, <= 8s {out['oof']['top1_8s']}, top-10 <= 8s {out['oof']['top10_8s']}.", ""]
    for dd in divs:
        lines += [f"## GSD = cell / {dd}", "", "| alpha | top-1 <= 1s | top-1 <= 8s | top-10 <= 8s |", "|---|---|---|---|"]
        lines += [f"| {al} | " + " | ".join(str(x) for x in cur[(dd, al)]) + " |" for al in a.alphas]
        lines.append("")
    lines += ["## Chosen per held-out group", "", "| group | d | alpha |", "|---|---|---|"]
    lines += [f"| {r['group']} | {r['chosen_d']} | {r['chosen_alpha']} |" for r in out["oof"]["chosen"]]
    (p / f"{a.name}.md").write_text("\n".join(lines) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fin = [x for x in a.alphas if np.isfinite(x) and x > 0]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
        for dd in divs:
            for k, (c, t) in enumerate((("top1_8s", "top-1 within 8 sigma (%)"), ("top10_8s", "top-10 within 8 sigma (%)"))):
                ax[k].plot(fin, [100 * grid[(dd, x)][c].mean() for x in fin], marker="o", label=f"cell/{dd}")
                ax[k].axhline(100 * base[c].mean(), color="k", ls=":", lw=1)
                ax[k].set_xscale("log"); ax[k].set_xlabel("alpha"); ax[k].set_title(t, fontsize=9)
        ax[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(p / f"{a.name}.png", dpi=120)
    except Exception as e:                                                  # the figure is optional
        print("figure skipped:", e)
    print("\n".join(lines[:6]))
    print(f"wrote {p / a.name}.md/.json/.png")


if __name__ == "__main__":
    main()
