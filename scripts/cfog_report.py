"""Results table of the CFOG / preprocessing coarse runs, paired against a base run, with rescued / broken frames and vegetation.

    python scripts/cfog_report.py --base C0_pan_P4 --runs C1_pol_both C2_cfog C3_s1 ... [--set ideaforge_dev] [--name cfog_report]

Per run: coarse top-1 within 1 and 8 sigma, top-10 within 8 sigma, truth rank <= 10, median truth rank (gt_peak_rank) and median z of the truth
(the heat-map based diagnostics: a CFOG rerank changes the peaks, not the heat, so these two are the DINOv2 ones), mean coarse time per frame.
Against the base run (same frames): the change in top-1 within 8 sigma and in top-10 within 8 sigma with a 95 % cluster bootstrap CI
(10000 resamples of sub_flight, seed 0), and the frames RESCUED (top-1 within 8 sigma now, not in the base) and BROKEN (the reverse).
Vegetation (the NIR-polarity explanation): at the truth of every frame, the share of green pixels (chromatic ExG = 2g - r - b > 0.05, g = G /
(R + G + B)) in a 300 m x 300 m window of the OLD RGB map (ideaforge_small_sat, 2 m/px): mean over the rescued / broken / all frames.
Dev sets only. Writes outputs/diagnostics/<name>.md.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load(run: str, set_name: str) -> pd.DataFrame:
    return pd.read_parquet(Path("outputs/benchmark") / run / set_name / "per_image.parquet").set_index("name")


def table_row(run: str, d: pd.DataFrame) -> dict:
    return {"run": run, "n": len(d),
            "top1<=1s %": 100 * (d.coarse_err_sigma <= 1).mean(), "top1<=8s %": 100 * (d.coarse_err_sigma <= 8).mean(),
            "top10<=8s %": 100 * (d.top10_err_sigma <= 8).mean(), "truth rank<=10 %": 100 * (d.gt_peak_rank <= 10).mean(),
            "median rank": d.gt_peak_rank.median(), "median z": d.gt_truth_z.median(), "coarse s/img": d.t_coarse.mean()}


def boot_ci(x: np.ndarray, groups: np.ndarray, n_boot: int = 10000, seed: int = 0):
    """Mean and 95 % cluster-bootstrap CI of x resampling whole `groups`."""
    rng = np.random.default_rng(seed)
    u, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, weights=x, minlength=len(u))
    c = np.bincount(inv, minlength=len(u))
    idx = rng.integers(0, len(u), size=(n_boot, len(u)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def vegetation(d: pd.DataFrame, rgb_map="data/processed/maps/ideaforge_small_sat", half_m=150.0, epsg=32643) -> pd.Series:
    """Share of green pixels at each frame's truth in the old RGB map (NaN where the window is outside the map)."""
    from pyproj import Transformer
    from geoloc.offline.map_store import PreparedMap
    pm = PreparedMap(rgb_map, kind="rgb")
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    out = {}
    for name, r in d.iterrows():
        e, n = tr.transform(r.true_lon, r.true_lat)
        w = pm.read((e - half_m, n - half_m, e + half_m, n + half_m), gsd_m=2.0, resampling="average")
        rgb = w.data.astype(np.float32)[:, w.valid]
        if rgb.shape[1] < 100:
            out[name] = np.nan
            continue
        g = rgb / np.maximum(rgb.sum(0, keepdims=True), 1.0)
        out[name] = float(((2 * g[1] - g[0] - g[2]) > 0.05).mean())
    return pd.Series(out, name="veg")


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    fmt = lambda v: f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.values])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--set", default="ideaforge_dev")
    ap.add_argument("--group", default="sub_flight")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--no-veg", action="store_true", help="skip the vegetation measure (needs the old RGB map)")
    ap.add_argument("--name", default="cfog_report")
    a = ap.parse_args()
    if "test" in a.set:
        raise SystemExit("dev sets only")
    base = load(a.base, a.set)
    runs = {r: load(r, a.set) for r in a.runs}
    tbl = pd.DataFrame([table_row(a.base, base)] + [table_row(r, d) for r, d in runs.items()])
    veg = None if a.no_veg else vegetation(base)
    lines = [f"# CFOG / preprocessing coarse runs ({a.set}, base {a.base})", "", md(tbl), "",
             f"## Paired against {a.base} (95 % cluster bootstrap by {a.group}, {a.n_boot} resamples)", ""]
    paired = []
    for r, d in runs.items():
        d = d.reindex(base.index)
        g = base[a.group].to_numpy()
        row = {"run": r}
        for lab, col, thr in (("top-1 <= 8s", "coarse_err_sigma", 8), ("top-10 <= 8s", "top10_err_sigma", 8), ("top-1 <= 1s", "coarse_err_sigma", 1)):
            x = ((d[col] <= thr).astype(float) - (base[col] <= thr).astype(float)).to_numpy()
            m, lo, hi = boot_ci(x, g, a.n_boot)
            row[f"{lab} change (pts)"] = f"{100 * m:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"
        ok_b, ok_r = base.coarse_err_sigma <= 8, d.coarse_err_sigma <= 8
        row["rescued"], row["broken"] = int((~ok_b & ok_r).sum()), int((ok_b & ~ok_r).sum())
        if veg is not None:
            row["veg: rescued"] = float(veg[~ok_b & ok_r].mean()) if (~ok_b & ok_r).any() else np.nan
            row["veg: broken"] = float(veg[ok_b & ~ok_r].mean()) if (ok_b & ~ok_r).any() else np.nan
            row["veg: base misses"] = float(veg[~ok_b].mean())
            row["veg: all"] = float(veg.mean())
        paired.append(row)
    lines += [md(pd.DataFrame(paired)), ""]
    if veg is not None:
        ok_b = base.coarse_err_sigma <= 8
        lines += [f"Vegetation share (ExG > 0.05, old RGB map, 300 m window at the truth): frames the base run misses {veg[~ok_b].mean():.3f}, frames it gets right "
                  f"{veg[ok_b].mean():.3f}, all {veg.mean():.3f}. If the NIR polarity flip were the cause, the missed (and the rescued) frames would be the greener ones.", ""]
    p = Path("outputs/diagnostics")
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{a.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {p / a.name}.md")


if __name__ == "__main__":
    main()
