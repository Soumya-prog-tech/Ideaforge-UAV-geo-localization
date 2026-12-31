"""Heading-offset analysis of a check_normalisation --heading-sweep summary (dev sites only).

Usage:
    uv run python scripts/analyse_heading.py --summary outputs/normalisation/summary_01_06_08.csv

The sweep's best offset gives the measured image heading: true = phi1 + offset. This script
  1. tabulates the offset per site and flight leg;
  2. fits true = phi1 + a + b * crab, crab = wrap(phi2 - phi1), robustly (Huber), per site and
     pooled, on images with a clear sweep peak; pooled models are also scored leave-one-site-out;
  3. compares a with the WMM magnetic declination at each site on its flight date;
  4. reports the rotation search half-range that covers 95 % of images per correction model.
Also tests a compass-deviation model, offset = A + B sin(phi1) + C cos(phi1) (one-cycle
deviation of a magnetometer heading), and predicts its offsets for the other camera-A dev sites.
Prints markdown tables (for docs/HEADING_ANALYSIS.md) and saves the plot.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from pygeomag import GeoMag

# WMM release valid for a decimal year (each is valid for 5 years from its epoch)
WMM_FILES = [(2015.0, "wmm/WMM_2015v2.COF"), (2020.0, "wmm/WMM_2020.COF"),
             (2025.0, "wmm/WMM_2025.COF")]


def md(df: pd.DataFrame, nd: int = 1) -> str:
    """Markdown table (index as the first column), without the tabulate dependency."""
    df = df.round(nd).reset_index()
    rows = [list(map(str, df.columns)), ["---"] * df.shape[1]] + df.map(str).values.tolist()
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def decimal_year(ts: pd.Timestamp) -> float:
    start = pd.Timestamp(year=ts.year, month=1, day=1)
    return ts.year + (ts - start) / (pd.Timestamp(year=ts.year + 1, month=1, day=1) - start)


def declination_deg(lat: float, lon: float, alt_m: float, year: float) -> float:
    """WMM declination (deg, east positive): magnetic north is this far clockwise of true north."""
    epoch, cof = max((e, f) for e, f in WMM_FILES if e <= year)
    return GeoMag(coefficients_file=cof).calculate(glat=lat, glon=lon, alt=alt_m / 1000.0,
                                                   time=year).d


def huber_fit(X: np.ndarray, y: np.ndarray, c: float = 1.345, iters: int = 50) -> np.ndarray:
    """Robust least squares (Huber loss, IRLS, MAD scale). X: (n, p) design matrix."""
    w = np.ones(len(y))
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        sw = np.sqrt(w)
        beta_new = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        r = y - X @ beta_new
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-6)
        w = np.minimum(1.0, c * s / np.maximum(np.abs(r), 1e-12))
        if np.allclose(beta_new, beta, atol=1e-6):
            break
        beta = beta_new
    return beta_new


def spread(res) -> dict:
    """Residual statistics (deg): robust sigma, median |r|, p95 |r| (= 95 % search half-range)."""
    r = np.asarray(res, float)
    return {"n": len(r), "sigma_mad": 1.4826 * np.median(np.abs(r - np.median(r))),
            "median_abs": np.median(np.abs(r)), "p95_abs": np.quantile(np.abs(r), 0.95),
            "max_abs": np.abs(r).max()}


def load(summary: Path, cfg: dict) -> pd.DataFrame:
    d = pd.read_csv(summary, dtype={"site": str, "leg": str})
    if "sweep_offset_deg" not in d:
        raise SystemExit("summary has no sweep columns: rerun check_normalisation --heading-sweep")
    meta = pd.read_parquet(Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet")
    if (meta[meta.site.isin(d.site.unique())].split == "test").any():
        raise SystemExit("summary contains test-split sites; this analysis is dev-only")
    d = d.merge(meta[["filename", "phi2", "lat", "lon", "height_asl"]],
                left_on="name", right_on="filename")
    root = Path(cfg["paths"]["uav_visloc"])
    dates = pd.concat([pd.read_csv(root / s / f"{s}.csv", usecols=["filename", "date"])
                       for s in d.site.unique()])
    d = d.merge(dates, on="filename")
    d["crab"] = wrap180(d.phi2 - d.phi1)
    d["true_heading"] = wrap180(d.phi1 + d.sweep_offset_deg)
    return d


def site_declinations(d: pd.DataFrame) -> pd.Series:
    out = {}
    for site, g in d.groupby("site"):
        year = decimal_year(pd.Timestamp(g.date.iloc[0]))
        out[site] = declination_deg(g.lat.mean(), g.lon.mean(), g.height_asl.mean(), year)
    return pd.Series(out, name="declination_deg")


def clear_peak(d: pd.DataFrame, min_ncc: float, sweep_max: float) -> pd.Series:
    """Clear peak: NCC at the best offset well above the wrong-convention noise floor
    (~0.06-0.09), and the best offset not on the edge of the sweep (could be truncated)."""
    return (d.sweep_ncc >= min_ncc) & (d.sweep_offset_deg.abs() < sweep_max - 1e-6)


def leg_table(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["site", "leg"])
    return pd.DataFrame({
        "n": g.size(), "phi1_med": g.phi1.median(), "phi2_med": g.phi2.median(),
        "crab_med": g.crab.median(), "offset_med": g.sweep_offset_deg.median(),
        "offset_p25": g.sweep_offset_deg.quantile(0.25),
        "offset_p75": g.sweep_offset_deg.quantile(0.75),
        "true_minus_phi2_med": g.apply(lambda x: np.median(wrap180(x.true_heading - x.phi2)),
                                       include_groups=False)})


def design(x: pd.DataFrame) -> np.ndarray:
    return np.c_[np.ones(len(x)), x.crab.to_numpy()]


def deviation_design(phi1) -> np.ndarray:
    """One-cycle compass deviation terms: 1, sin(phi1), cos(phi1)."""
    p = np.radians(np.asarray(phi1, float))
    return np.c_[np.ones(len(p)), np.sin(p), np.cos(p)]


def evaluate_models(c: pd.DataFrame, decl: pd.Series):
    """Fits and residuals. Returns (per-site/pooled a,b fit table, model comparison table,
    deviation-model coefficients (A, B, C) per training set: 'all' and 'without <site>')."""
    fits = []
    for site, g in c.groupby("site"):
        a, b = huber_fit(design(g), g.sweep_offset_deg.to_numpy())
        r = g.sweep_offset_deg - (a + b * g.crab)
        fits.append({"fit": site, "a": a, "b": b, "decl": decl[site],
                     "inliers": int((np.abs(r) <= 2.5 * max(spread(r)["sigma_mad"], 1.0)).sum()),
                     **spread(r)})
    a, b = huber_fit(design(c), c.sweep_offset_deg.to_numpy())
    r = c.sweep_offset_deg - (a + b * c.crab)
    fits.append({"fit": "pooled", "a": a, "b": b, "decl": np.nan,
                 "inliers": int((np.abs(r) <= 2.5 * spread(r)["sigma_mad"]).sum()), **spread(r)})
    fits = pd.DataFrame(fits).set_index("fit")

    # residual of each correction model; pooled ones also leave-one-site-out (LOSO)
    y, dec = c.sweep_offset_deg, c.site.map(decl)
    res = {"none (phi1)": y,
           "a = declination": y - dec,
           "phi2 (b = 1)": y - c.crab,
           "phi2 + declination": y - c.crab - dec,
           "per-site a, b (in-sample)": pd.concat(
               [g.sweep_offset_deg - (fits.loc[s, "a"] + fits.loc[s, "b"] * g.crab)
                for s, g in c.groupby("site")]),
           "pooled a, b (in-sample)": y - (fits.loc["pooled", "a"] + fits.loc["pooled", "b"] * c.crab)}
    dev = {"all": huber_fit(deviation_design(c.phi1), y.to_numpy())}
    res["deviation A + B sin + C cos (in-sample)"] = y - deviation_design(c.phi1) @ dev["all"]
    loso_ab, loso_b, loso_dev, loso_dev_decl = [], [], [], []
    for site in c.site.unique():
        tr, te = c[c.site != site], c[c.site == site]
        a, b = huber_fit(design(tr), tr.sweep_offset_deg.to_numpy())
        loso_ab.append(te.sweep_offset_deg - (a + b * te.crab))
        (b,) = huber_fit(tr[["crab"]].to_numpy(), (tr.sweep_offset_deg - tr.site.map(decl)).to_numpy())
        loso_b.append(te.sweep_offset_deg - (te.site.map(decl) + b * te.crab))
        dev[f"without {site}"] = k = huber_fit(deviation_design(tr.phi1), tr.sweep_offset_deg.to_numpy())
        loso_dev.append(te.sweep_offset_deg - deviation_design(te.phi1) @ k)
        k = huber_fit(deviation_design(tr.phi1)[:, 1:],
                      (tr.sweep_offset_deg - tr.site.map(decl)).to_numpy())
        loso_dev_decl.append(te.sweep_offset_deg - te.site.map(decl)
                             - deviation_design(te.phi1)[:, 1:] @ k)
    res["pooled a, b (leave-one-site-out)"] = pd.concat(loso_ab)
    res["a = decl, pooled b (leave-one-site-out)"] = pd.concat(loso_b)
    res["deviation A + B sin + C cos (leave-one-site-out)"] = pd.concat(loso_dev)
    res["deviation, A = decl (leave-one-site-out)"] = pd.concat(loso_dev_decl)
    models = pd.DataFrame({k: spread(v) for k, v in res.items()}).T
    dev = pd.DataFrame(dev, index=["A", "B", "C"]).T
    return fits, models, dev


def plot(d: pd.DataFrame, clear: pd.Series, fits: pd.DataFrame, decl: pd.Series,
         dev: pd.DataFrame, path: Path):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = dict(zip(sorted(d.site.unique()), ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
    markers = {"000": "^", "090": ">", "180": "v", "270": "<"}
    rng = np.random.default_rng(0)
    for (site, leg), g in d.groupby(["site", "leg"]):
        jit = rng.uniform(-0.4, 0.4, len(g))  # offsets are on a 2 deg grid: jitter to separate
        cl = clear[g.index]
        ax.scatter(g.crab[cl], g.sweep_offset_deg[cl] + jit[cl], c=colors[site],
                   marker=markers.get(leg, "o"), s=40, label=f"{site} leg {leg}")
        ax.scatter(g.crab[~cl], g.sweep_offset_deg[~cl] + jit[~cl], facecolors="none",
                   edgecolors=colors[site], marker=markers.get(leg, "o"), s=40, alpha=0.6)
        for a_, x_ in ((ax2, g.phi1),):
            a_.scatter(x_[cl], g.sweep_offset_deg[cl] + jit[cl], c=colors[site],
                       marker=markers.get(leg, "o"), s=40, label=f"{site} leg {leg}")
            a_.scatter(x_[~cl], g.sweep_offset_deg[~cl] + jit[~cl], facecolors="none",
                       edgecolors=colors[site], marker=markers.get(leg, "o"), s=40, alpha=0.6)
    x = np.linspace(d.crab.min() - 2, d.crab.max() + 2, 50)
    for site, col in colors.items():
        xs = d.crab[d.site == site]
        xx = np.linspace(xs.min() - 2, xs.max() + 2, 20)
        ax.plot(xx, fits.loc[site, "a"] + fits.loc[site, "b"] * xx, c=col, lw=1)
        ax.axhline(decl[site], c=col, ls=":", lw=1)
    ax.plot(x, fits.loc["pooled", "a"] + fits.loc["pooled", "b"] * x, c="k", lw=1.5,
            label="pooled fit")
    ax.plot(x, x, c="gray", ls="--", lw=1, label="true = phi2 (offset = crab)")
    ax.axhline(0, c="gray", lw=0.5)
    ax.set_xlabel("crab = phi2 - phi1 (deg)")
    ax.set_ylabel("best heading offset vs phi1 (deg)")
    ax.set_title("Heading-sweep offset vs metadata crab angle (dev sites)\n"
                 "filled: clear peak; hollow: excluded; solid lines: per-site fit; "
                 "dotted: WMM declination", fontsize=9)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax.grid(alpha=0.3)

    p = np.linspace(-180, 180, 361)
    for name, k in dev.iterrows():
        ax2.plot(p, deviation_design(p) @ k.to_numpy(), c="k" if name == "all" else "gray",
                 lw=1.5 if name == "all" else 0.8, ls="-" if name == "all" else "--",
                 label="pooled fit" if name == "all" else name)
    for site, col in colors.items():
        ax2.axhline(decl[site], c=col, ls=":", lw=1)
    ax2.axhline(0, c="gray", lw=0.5)
    ax2.set_xlim(-180, 180)
    ax2.set_xticks(range(-180, 181, 45))
    ax2.set_xlabel("phi1 (deg)")
    ax2.set_ylabel("best heading offset vs phi1 (deg)")
    ax2.set_title("Same offsets vs phi1, with the deviation model A + B sin(phi1) + C cos(phi1)\n"
                  "black: fit on all; dashed: leave-one-site-out fits; dotted: WMM declination",
                  fontsize=9)
    ax2.legend(fontsize=7, ncol=2, loc="lower left")
    ax2.grid(alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--summary", default="outputs/normalisation/summary_01_06_08.csv")
    ap.add_argument("--min-ncc", type=float, default=0.15, help="clear-peak NCC threshold")
    ap.add_argument("--sweep-max", type=float, default=30.0, help="sweep half-range used (deg)")
    ap.add_argument("--plot", default="docs/figures/heading_offset_vs_crab.png")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    d = load(Path(args.summary), cfg)
    decl = site_declinations(d)
    clear = clear_peak(d, args.min_ncc, args.sweep_max)
    c = d[clear]

    print("## Declination (WMM)\n")
    print(pd.DataFrame({"date": d.groupby("site").date.first(), "declination_deg": decl}).rename_axis("site")
          .pipe(md, 2))
    print(f"\n## Per site and leg, all images (n={len(d)})\n")
    print(md(leg_table(d)))
    print(f"\n## Per site and leg, clear peaks only (n={len(c)}; NCC >= {args.min_ncc}, "
          f"|offset| < {args.sweep_max})\n")
    print(md(leg_table(c)))
    print("\nexcluded:", ", ".join(f"{r.name}({r.sweep_offset_deg:+.0f}, {r.sweep_ncc:.3f})"
                                   for r in d[~clear].itertuples()))

    fits, models, dev = evaluate_models(c, decl)
    print("\n## Fits: offset = a + b * crab (Huber)\n")
    print(md(fits, 2))
    print("\n## Deviation model offset = A + B sin(phi1) + C cos(phi1) (Huber)\n")
    print(md(dev, 2))
    print("\n## Residual heading error by correction model (deg; p95_abs = 95 % search half-range)\n")
    print(md(models))

    for thr in (0.12, 0.20):  # sensitivity of the conclusions to the clear-peak threshold
        cc = d[clear_peak(d, thr, args.sweep_max)]
        m = evaluate_models(cc, decl)[1]
        print(f"\nthreshold {thr}: n={len(cc)}\n" + md(m[["n", "sigma_mad", "p95_abs"]]))

    # falsifiable prediction for the other calibrated dev sites (not used in any fit)
    meta = pd.read_parquet(Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet")
    other = meta[(meta.split == "dev") & (meta.camera_id == "A") & ~meta.site.isin(d.site)
                 & (meta["flags"].fillna("") == "")].copy()
    if len(other):
        other["leg"] = ((other.phi2 / 90.0).round().astype(int) * 90 % 360).map("{:03d}".format)
        g = other.groupby(["site", "leg"])
        pred = pd.DataFrame({"n_images": g.size(), "phi1_med": g.phi1.median(),
                             "crab_med": g.apply(lambda x: np.median(wrap180(x.phi2 - x.phi1)),
                                                 include_groups=False)})
        pred["predicted_offset"] = deviation_design(pred.phi1_med) @ dev.loc["all"].to_numpy()
        pred = pred[pred.n_images >= 20]
        print("\n## Deviation-model prediction for the other camera-A dev sites (legs >= 20 images)\n")
        print(md(pred))

    plot(d, clear, fits, decl, dev, Path(args.plot))
    print(f"\nwrote {args.plot}")


if __name__ == "__main__":
    main()
