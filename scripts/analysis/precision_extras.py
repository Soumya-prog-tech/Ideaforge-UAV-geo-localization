"""Precision run extras: per band mean E/N offset and SD for "none" vs "all" (frames the chain ran on and within 4 sigma under "none",
the same frames for both); v_consensus_spread_m vs the actual error (Spearman, AUC for answered > 1 sigma vs other signals, quartiles);
time per frame median / p95 / max / mean per stage from the STAGES lines of run.log, for the run and a baseline.

    PYTHONPATH=. python scripts/analysis/precision_extras.py --run ca49f4 --base b05674
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precision_offline as PO                                # noqa: E402

BANDS = list(zip(PO.BANDS, PO.BAND_NAMES))


def offsets(d, C, epsg):
    from geoloc.geometry.crs import latlon_to_utm
    te, tn, _ = latlon_to_utm(d.lat_true, d.lon_true, epsg)
    chain = np.isfinite(PO.col(d, "v_prec_raw_e"))
    es_none = PO.err_utm(d, *C["none"], epsg) / d.sigma_m.to_numpy(float)
    alt = d.alt.to_numpy(float)
    rows = []
    for (lo, hi), nm in BANDS:
        m = chain & (alt >= lo) & (alt < hi) & (es_none <= 4)
        r = {"band": nm, "n": int(m.sum()), "sigma_median_m": float(np.median(d.sigma_m[m]))}
        for k in ("none", "all"):
            dE, dN = C[k][0][m] - te[m], C[k][1][m] - tn[m]
            r.update({f"{k}_mean_E": dE.mean(), f"{k}_mean_N": dN.mean(), f"{k}_sd_E": dE.std(ddof=1), f"{k}_sd_N": dN.std(ddof=1)})
        rows.append(r)
    return pd.DataFrame(rows)


def spread(d):
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    sp, err, es = PO.col(d, "v_consensus_spread_m"), d.err_m.to_numpy(float), d.err_sigma.to_numpy(float)
    m = np.isfinite(sp) & np.isfinite(err) & (PO.col(d, "v_prec_cs_used") >= 2)
    ans = d.answered.to_numpy(bool) & m
    y = es[ans] > 1
    out = {"frames": int(m.sum()), "spearman_err_m": stats.spearmanr(sp[m], err[m])[0], "spearman_err_sigma": stats.spearmanr(sp[m], es[m])[0],
           "answered": int(ans.sum()), "answered_gt_1sigma": int(y.sum()), "auc_spread": roc_auc_score(y, sp[ans])}
    for nm, c, sign in (("v_inliers", "sig_v_inliers", -1), ("v_pnp_rmse_px", "sig_v_pnp_rmse_px", 1), ("E", "E", -1)):
        x = sign * d[c].to_numpy(float)[ans]
        ok = np.isfinite(x)
        out[f"auc_{nm}"] = roc_auc_score(y[ok], x[ok])
    t = pd.DataFrame({"q": pd.qcut(sp[m], 4), "spread": sp[m], "err_m": err[m], "es": es[m]})
    q = t.groupby("q", observed=True).agg(n=("es", "size"), spread_med=("spread", "median"), err_m_med=("err_m", "median"),
                                          err_sigma_med=("es", "median"), gt1sigma_pct=("es", lambda v: 100 * np.mean(v > 1)))
    return out, q


def stages(log: Path) -> pd.DataFrame:
    rows = []
    for line in open(log):
        if " STAGES " in line:
            rows.append({k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", line.split(".png", 1)[1])})
    s = pd.DataFrame(rows)
    cols = [c for c in ("total", "decode", "coarse", "cfog", "verify", "v_match", "v_pnp", "v_refine", "v_recentre", "v_consensus", "gate") if c in s]
    return pd.DataFrame({c: [s[c].median(), s[c].quantile(0.95), s[c].max(), s[c].mean()] for c in cols}, index=["median", "p95", "max", "mean"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", default="b05674")
    ap.add_argument("--epsg", type=int, default=32642)
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    d = pd.read_parquet(PO.find_run(a.run) / "per_image.parquet")
    print(offsets(d, PO.combos(d), a.epsg).round(2).to_string(index=False))
    out, q = spread(d)
    print({k: round(float(v), 3) for k, v in out.items()})
    print(q.round(2).to_string())
    for r in (a.run, a.base):
        log = PO.find_run(r) / "run.log"
        print(r, "hard timeouts", log.read_text().count("HARD TIMEOUT"))
        print(stages(log).round(3).to_string())
    print("refine accepted", int(np.nansum(PO.col(d, "v_prec_ref_ok"))), "| recentre kept", int(np.nansum(PO.col(d, "v_prec_rc_used"))),
          "| consensus passes skipped", int(np.nansum(PO.col(d, "v_prec_cs_skipped"))), "| chain frames", int(np.isfinite(PO.col(d, "v_prec_raw_e")).sum()))


if __name__ == "__main__":
    main()
