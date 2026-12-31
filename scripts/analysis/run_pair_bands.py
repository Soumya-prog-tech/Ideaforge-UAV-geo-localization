"""Compare two bench runs of the same frames, per altitude band: mean / SD of the position offset (position - truth, E and N in metres of
the map's UTM grid), within 1 sigma, points, perfect-gate score, frames gained / lost, and the PnP height vs metadata (sig_v_pnp_dh_frac).

    PYTHONPATH=. python scripts/analysis/run_pair_bands.py --a outputs/runs/<run A> --b outputs/runs/<run B> [--epsg 32642] [--csv out_prefix]

Positions: every frame's (lat, lon) (has_position; answered or not), offset = UTM(lat, lon) - UTM(lat_true, lon_true), summarised over
LOCATED frames (err_sigma <= 8, precision_offline's bound; far-off positions would swamp the means): mean, SD and median of dE, dN (m) and
mean dE, dN / sigma, per run on its own located frames, and paired on the frames located in both runs. Bands:
scripts/analysis/precision_offline.BANDS (100-600, 600-1200, 1200-2000, 2000+ m). within 1 sigma: err_sigma <= 1 over frames with a
position. Perfect gate: sum over frames with a position of max(points_if_answered, 0) (precision_offline's perfect_gate_points).
Gained / lost: frames whose points differ between the runs (B - A). PnP height: median of sig_v_pnp_dh_frac over frames with
sig_v_pnp_ok = 1. The truth is used only to score.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def load(run: Path, epsg: int) -> pd.DataFrame:
    from geoloc.geometry.crs import latlon_to_utm
    df = pd.read_parquet(run / "per_image.parquet").set_index("filename")
    e, n, _ = latlon_to_utm(df.lat.to_numpy(float), df.lon.to_numpy(float), epsg)
    et, nt, _ = latlon_to_utm(df.lat_true.to_numpy(float), df.lon_true.to_numpy(float), epsg)
    df["dE"], df["dN"] = e - et, n - nt
    return df


def band_of(alt: pd.Series) -> pd.Series:
    from precision_offline import BAND_NAMES, BANDS
    out = pd.Series(index=alt.index, dtype=object)
    for name, (lo, hi) in zip(BAND_NAMES, BANDS):
        out[(alt >= lo) & (alt < hi)] = name
    return out


def summary(df: pd.DataFrame, located: pd.Series | None = None) -> pd.DataFrame:
    rows = []
    pos = df.has_position.astype(bool)
    loc = (df.err_sigma <= 8) & pos if located is None else located
    for name, g in [("all", df)] + list(df.groupby(band_of(df.alt), sort=False)):
        p = g[loc.loc[g.index]]
        q = g[pos.loc[g.index]]
        ok = pd.to_numeric(g.sig_v_pnp_ok, errors="coerce") == 1
        rows.append({"band": name, "n": len(g), "mean_dE_m": p.dE.mean(), "mean_dN_m": p.dN.mean(), "sd_dE_m": p.dE.std(), "sd_dN_m": p.dN.std(),
                     "med_dE_m": p.dE.median(), "med_dN_m": p.dN.median(), "n_located": len(p),
                     "mean_dE_sigma": (p.dE / p.sigma_m).mean(), "mean_dN_sigma": (p.dN / p.sigma_m).mean(),
                     "within_1sigma_pct": 100 * (q.err_sigma <= 1).mean(), "answered": int(g.answered.sum()), "points": g.points.sum(),
                     "perfect_gate": np.maximum(q.points_if_answered, 0).sum(),
                     "pnp_dh_median_pct": 100 * pd.to_numeric(g.sig_v_pnp_dh_frac[ok], errors="coerce").median(), "pnp_ok": int(ok.sum())})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--epsg", type=int, default=32642)
    ap.add_argument("--csv", help="write <prefix>_own.csv, _paired.csv, _scores.csv")
    x = ap.parse_args(argv)
    A, B = load(Path(x.a), x.epsg), load(Path(x.b), x.epsg)
    assert set(A.index) == set(B.index), "the runs cover different frames"
    B = B.loc[A.index]
    sa, sb = summary(A), summary(B)
    t = sa.merge(sb, on=["band", "n"], suffixes=("_a", "_b"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    off = ("n_located", "mean_dE_m", "mean_dN_m", "sd_dE_m", "sd_dN_m", "med_dE_m", "med_dN_m", "mean_dE_sigma", "mean_dN_sigma")
    rest = ("within_1sigma_pct", "answered", "points", "perfect_gate", "pnp_dh_median_pct", "pnp_ok")
    cols_off = ["band", "n"] + [f"{c}_{s}" for c in off for s in ("a", "b")]
    cols = ["band", "n"] + [f"{c}_{s}" for c in rest for s in ("a", "b")]
    print("offsets over each run's own located frames (err_sigma <= 8):\n" + t[cols_off].round(2).to_string(index=False))
    both = (A.err_sigma <= 8) & (B.err_sigma <= 8) & A.has_position.astype(bool) & B.has_position.astype(bool)
    pa, pb = summary(A, both), summary(B, both)
    tp = pa.merge(pb, on=["band", "n"], suffixes=("_a", "_b"))
    print("\npaired: frames located in both runs:\n" + tp[cols_off].round(2).to_string(index=False))
    print("\n" + t[cols].round(3).to_string(index=False))
    d = (B.points - A.points)
    ch = d[d != 0]
    print(f"\nframes with different points: {len(ch)}; gained {int((ch > 0).sum())} (+{ch[ch > 0].sum():.0f}), "
          f"lost {int((ch < 0).sum())} ({ch[ch < 0].sum():.0f}); net {d.sum():+.0f}")
    st = pd.crosstab(A.status, B.status)
    print("status A (rows) x B (cols):\n" + st.to_string())
    det = pd.DataFrame({"band": band_of(A.alt), "status_a": A.status, "status_b": B.status, "points_a": A.points, "points_b": B.points,
                        "err_sigma_a": A.err_sigma, "err_sigma_b": B.err_sigma, "reason_b": B.reason})[d != 0]
    print("\nchanged frames by band (gained / lost, points):")
    for bnd, g in det.groupby("band"):
        dd = g.points_b - g.points_a
        print(f"  {bnd}: gained {int((dd > 0).sum())} (+{dd[dd > 0].sum():.0f}), lost {int((dd < 0).sum())} ({dd[dd < 0].sum():.0f})")
    wrong = B[(B.answered.astype(bool)) & (B.err_sigma > 8)]
    print(f"wrong answers in B: {len(wrong)} " + str(wrong[["alt", "err_sigma", "points", "reason"]].round(2).to_dict("index")))
    if x.csv:
        for name, z in (("own", t[cols_off]), ("paired", tp[cols_off]), ("scores", t[cols])):
            z.to_csv(f"{x.csv}_{name}.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
