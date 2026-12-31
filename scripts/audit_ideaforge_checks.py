"""Audit checks A-C from the per-frame outputs of a benchmark run. Reads only; no benchmark, no encoder.

    PYTHONPATH=. <python> scripts/audit_ideaforge_checks.py --run outputs/benchmark/EXP-060/ideaforge_dev \
        --root <data/reference> --out outputs/diagnostics/ideaforge_audit/checks.json

A  tier confound: per altitude tier the position blocks, altitude plateaus, metadata row order (is a tier one
   flight?), the coarse level and canvas size the adaptive logic chose, and a land-cover proxy from the map bands.
B  systematic bias of the answered frames: error vector pred - truth in the map frame (E, N) and in the body frame
   (forward = image top, right), mean / median / spread, and its slope against pitch, roll and altitude.
C  low-altitude fine failures: 100-130 m frames whose true place is among the checked candidates but not verified:
   inliers and the failure reason, from checks.parquet (the verifier's per-candidate record; there is no text log).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy import stats

TIERS = [("100-130", 100.0, 130.0), ("130-260", 130.0, 260.0), ("260-351", 260.0, 351.0)]
MIN_MATCHES, MIN_INLIERS = 8, 15          # verify.min_matches, verify.min_inliers (configs/default.yaml)


def tier_of(a):
    for n, lo, hi in TIERS:
        if lo <= a < hi or (hi == 351.0 and a <= hi):
            return n


def load(run: Path, meta_path: Path):
    d = pd.read_parquet(run / "per_image.parquet")
    m = pd.read_parquet(meta_path).set_index("filename")
    d = d.join(m[["phi1", "tilt_pitch_deg", "tilt_roll_deg", "yaw_dji", "pitch_dji", "roll_dji", "region_group", "sub_flight",
                  "texture_tag"]], on="name", rsuffix="_m")
    d["tier"] = d.agl.map(tier_of)
    tf = Transformer.from_crs(4326, 32643, always_xy=True)
    d["e_true"], d["n_true"] = tf.transform(d.true_lon.to_numpy(), d.true_lat.to_numpy())
    d["e_pred"], d["n_pred"] = tf.transform(d.answer_lon.to_numpy(), d.answer_lat.to_numpy())
    return d, tf


def plateaus(t: pd.DataFrame) -> list:
    """Altitude plateaus (frames within 6 m of each other, sorted) of a tier: size, position extent, how strip-like
    the positions are (principal-axis length / width of the position cloud) and the spread of the heading phi1.
    The reference data has no flight id, so a plateau is the best available stand-in for one flight line."""
    out, a = [], np.sort(t.agl.to_numpy())
    edges = np.concatenate([[0], np.flatnonzero(np.diff(a) > 6) + 1, [len(a)]])
    for lo, hi in zip(edges[:-1], edges[1:]):
        lvl = a[lo:hi]
        g = t[(t.agl >= lvl.min()) & (t.agl <= lvl.max())]
        if len(g) < 8:
            continue
        xy = np.stack([g.e_true, g.n_true], 1)
        ev = np.sort(np.linalg.eigvalsh(np.cov(xy.T)))[::-1]
        ph = np.radians(g.phi1.to_numpy())
        out.append({"alt_m": [round(float(lvl.min()), 1), round(float(lvl.max()), 1)], "n": int(len(g)),
                    "extent_km": [round(float(np.ptp(xy[:, 0])) / 1000, 2), round(float(np.ptp(xy[:, 1])) / 1000, 2)],
                    "elongation": round(float(np.sqrt(ev[0] / max(ev[1], 1e-9))), 1),
                    "heading_resultant_length": round(float(np.hypot(np.cos(ph).mean(), np.sin(ph).mean())), 2),
                    "blocks_500m": int(g.region_group.nunique())})
    return out


# ---- A -----------------------------------------------------------------------------------------------------------
def landcover(src, lims, e, n, half_m: float, px: float = 3.0):
    """Shares of vegetation / water / bright(built or bare) in the box of half side half_m around (e, n), bands read
    at ~px m/px. Thresholds are global statistics of the tile (see tile_stats): a proxy, not a classification."""
    w = int(2 * half_m / px)
    win = rasterio.windows.from_bounds(e - half_m, n - half_m, e + half_m, n + half_m, src.transform)
    a = src.read([1, 4], window=win, out_shape=(2, w, w), boundless=True, fill_value=0, resampling=rasterio.enums.Resampling.average).astype(np.float32)
    ok = (a > 0).all(0)
    if ok.sum() < 50:
        return dict(veg=np.nan, water=np.nan, bright=np.nan)
    r, nir = a[0][ok], a[1][ok]
    ndvi = (nir - r) / (nir + r)
    return dict(veg=float((ndvi > lims["ndvi_veg"]).mean()), water=float((nir < lims["nir_water"]).mean()),
                bright=float(((r > lims["red_bright"]) & (ndvi < 0.15)).mean()))


def tile_stats(src) -> dict:
    a = src.read([1, 4], out_shape=(2, src.height // 16, src.width // 16), resampling=rasterio.enums.Resampling.average).astype(np.float32)
    ok = (a > 0).all(0)
    r, nir = a[0][ok], a[1][ok]
    return dict(ndvi_veg=0.3, nir_water=float(np.percentile(nir, 3)), red_bright=float(np.percentile(r, 90)))


def check_a(d: pd.DataFrame, root: Path, meta_all: pd.DataFrame, raw_order: pd.DataFrame) -> dict:
    out = {}
    # metadata row order: do consecutive rows of metadata.csv sit close together on the ground?
    tf = Transformer.from_crs(4326, 32643, always_xy=True)
    e, n = tf.transform(raw_order.lon_gtruth.to_numpy(), raw_order.lat_gtruth.to_numpy())
    step = np.hypot(np.diff(e), np.diff(n))
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(e))
    rstep = np.hypot(np.diff(e[perm]), np.diff(n[perm]))
    out["row_order"] = {"median_step_m": float(np.median(step)), "median_step_random_order_m": float(np.median(rstep)),
                        "share_steps_over_250m": float((step > 250).mean()),
                        "reading": "csv order follows the flight" if np.median(step) < 0.2 * np.median(rstep) else "csv order is not a track order"}
    out["tracks_total"] = "not recoverable: metadata.csv has no flight id and its row order is shuffled"
    sat = next((root / "small_sat_area").glob("PNEO3_*.tif"))
    with rasterio.open(sat) as src:
        lims = tile_stats(src)
        out["landcover_thresholds"] = lims
        lc = []
        for _, r in d.iterrows():
            half = r.agl * np.tan(np.radians(77.2527 / 2)) * 0.8
            lc.append(landcover(src, lims, r.e_true, r.n_true, float(half)))
    d = pd.concat([d, pd.DataFrame(lc, index=d.index)], axis=1)
    for name, _, _ in TIERS:
        t = d[d.tier == name]
        top_alt = t.agl.round(-1).value_counts().head(5)
        other = d[d.tier != name]
        bb = lambda x: [float(x.e_true.min()), float(x.e_true.max()), float(x.n_true.min()), float(x.n_true.max())]  # noqa: E731
        out[name] = {
            "n_dev": int(len(t)),
            "region_groups_500m": t.region_group.value_counts().to_dict(),
            "n_region_groups": int(t.region_group.nunique()), "top_group_share": float(t.region_group.value_counts(normalize=True).iloc[0]),
            "altitude_plateaus_10m": {str(int(k)): int(v) for k, v in top_alt.items()},
            "plateaus": plateaus(t),
            "extent_km": [round((bb(t)[1] - bb(t)[0]) / 1000, 2), round((bb(t)[3] - bb(t)[2]) / 1000, 2)],
            "share_of_frames_in_groups_shared_with_other_tiers": float(t.region_group.isin(set(other.region_group)).mean()),
            "cell_m": t.cell_m.value_counts().to_dict(), "canvas_n_median": float(t.query_cells.median()),
            "canvas_n_range": [int(t.query_cells.min()), int(t.query_cells.max())],
            "texture_tag": t.texture_tag.value_counts().to_dict(),
            "landcover_proxy_mean": {k: round(float(t[k].mean()), 3) for k in ("veg", "water", "bright")},
        }
    return out, d


# ---- B -----------------------------------------------------------------------------------------------------------
def body_frame(de, dn, phi1_deg):
    """Forward = image top (heading phi1, clockwise from grid north); right = phi1 + 90."""
    p = np.radians(phi1_deg)
    return de * np.sin(p) + dn * np.cos(p), de * np.cos(p) - dn * np.sin(p)


def spread(x) -> dict:
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "median": float(np.median(x)), "std": float(x.std(ddof=1)) if len(x) > 1 else float("nan"),
            "mad": float(1.4826 * np.median(np.abs(x - np.median(x)))), "sem": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")}


def slope(x, y) -> dict:
    if len(x) < 5 or np.ptp(x) == 0:
        return {"slope": float("nan"), "r": float("nan"), "p": float("nan")}
    r = stats.linregress(x, y)
    return {"slope": float(r.slope), "r": float(r.rvalue), "p": float(r.pvalue)}


def bias(a: pd.DataFrame) -> dict:
    de, dn = (a.e_pred - a.e_true).to_numpy(), (a.n_pred - a.n_true).to_numpy()
    fw, rt = body_frame(de, dn, a.phi1.to_numpy())
    out = {"n": int(len(a)), "E": spread(de), "N": spread(dn), "forward": spread(fw), "right": spread(rt),
           "err_m": spread(np.hypot(de, dn))}
    sens = {}
    for comp, v in (("E", de), ("N", dn), ("forward", fw), ("right", rt)):
        sens[comp] = {x: slope(a[col].to_numpy(float), v) for x, col in
                      (("pitch_deg", "tilt_pitch_deg"), ("roll_deg", "tilt_roll_deg"), ("alt_m", "agl"))}
    out["slopes"] = sens
    out["sign_error_signature_m_per_deg_at_median_alt"] = float(2 * np.radians(1) * a.agl.median())
    return out


def check_b(d: pd.DataFrame) -> dict:
    ans = d[d.answer_oof.astype(bool)]
    ok = ans[ans.err_sigma <= 8]
    out = {"answered_all": bias(ans), "answered_within_8sigma": bias(ok)}
    out["within_8sigma_verified_only"] = bias(ok[ok.v_verified == 1])
    out["within_8sigma_coarse_only"] = bias(ok[ok.v_verified != 1]) if (ok.v_verified != 1).sum() > 5 else {"n": int((ok.v_verified != 1).sum())}
    for name, _, _ in TIERS:
        t = ok[ok.tier == name]
        out[name] = {"within_8sigma": bias(t), "n_answered": int((ans.tier == name).sum())}
    return out


# ---- C -----------------------------------------------------------------------------------------------------------
def reason(row) -> str:
    if row.n_matches < MIN_MATCHES:
        return "too few matches (<8, no fit)"
    if row.n_inliers == 0:
        return "no consensus (>=8 matches, 0 inliers or no fit)"
    if row.n_inliers < MIN_INLIERS:
        return "too few inliers (1-14)"
    if not row.plausible:
        return "implausible transform"
    return "verified"


def check_c(d: pd.DataFrame, run: Path, tier: str = "100-130") -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    cand = pd.read_parquet(run / "candidates.parquet")
    chk = pd.read_parquet(run / "checks.parquet")
    rows = []
    t = d[d.tier == tier]
    for _, r in t.iterrows():
        c = cand[cand.name == r["name"]].copy()
        c = c[c["rank"] <= 5]
        c["dist"] = np.hypot(c.e - r.e_true, c.n - r.n_true)
        near = c[c.dist <= 8 * r.sigma_m]
        if near.empty:
            rows.append(dict(name=r["name"], truth_in_top5=False))
            continue
        k = near.sort_values("rank").iloc[0]
        ch = chk[(chk.name == r["name"]) & (chk["rank"] == k["rank"])].iloc[0]
        rows.append(dict(name=r["name"], truth_in_top5=True, truth_rank=int(k["rank"]), truth_dist_m=float(k.dist),
                         rotation_deg=float(k.rotation_deg), n_matches=int(ch.n_matches), n_inliers=int(ch.n_inliers),
                         inlier_ratio=float(ch.inlier_ratio), plausible=bool(ch.plausible), verified=bool(ch.verified),
                         frame_verified_elsewhere=bool(r.v_verified == 1), fallback_ran=bool(r.get("v_fallback", 0) == 1),
                         agl=float(r.agl), tilt=float(np.hypot(r.tilt_pitch_deg, r.tilt_roll_deg)), texture=r.texture_tag,
                         cell_m=float(r.cell_m), verify_gsd_m=float(r.verify_gsd_m), polarity=float(r.v_polarity)))
    df = pd.DataFrame(rows)
    top5 = df[df.truth_in_top5.astype(bool)].copy()
    for c in ("verified", "plausible", "frame_verified_elsewhere", "fallback_ran"):
        top5[c] = top5[c].astype(bool)
    fail = top5[~top5.verified].copy()
    fail["reason"] = fail.apply(reason, axis=1)
    summary = {"tier": tier, "n_frames": int(len(df)), "truth_in_top5": int(len(top5)), "truth_candidate_verified": int(top5.verified.sum()),
               "truth_candidate_unverified": int(len(fail)),
               "of_which_frame_verified_a_different_candidate": int(fail.frame_verified_elsewhere.sum()),
               "reason_counts": fail.reason.value_counts().to_dict(),
               "inliers": {"median": float(fail.n_inliers.median()), "share_zero": float((fail.n_inliers == 0).mean()),
                           "p75": float(fail.n_inliers.quantile(.75)), "max": int(fail.n_inliers.max())},
               "matches": {"median": float(fail.n_matches.median()), "p25": float(fail.n_matches.quantile(.25)), "p75": float(fail.n_matches.quantile(.75))},
               "verified_truth_inliers_median": float(top5[top5.verified].n_inliers.median()),
               "verified_truth_matches_median": float(top5[top5.verified].n_matches.median()),
               "fallback_ran_share_of_failures": float(fail.fallback_ran.mean()),
               "by_texture": fail.texture.value_counts().to_dict(), "by_cell_m": fail.cell_m.value_counts().to_dict(),
               "tilt_median_fail": float(fail.tilt.median()), "tilt_median_verified": float(top5[top5.verified].tilt.median()),
               "agl_median_fail": float(fail.agl.median()), "agl_median_verified": float(top5[top5.verified].agl.median()),
               "verify_gsd_m_median": float(fail.verify_gsd_m.median()), "cell_note": "level 8 m chosen for most of the tier"}
    return summary, fail, top5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="the reference folder (read-only)")
    ap.add_argument("--meta", type=Path, default=Path("data/processed/ideaforge_meta.parquet"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    d, _ = load(a.run, a.meta)
    raw = pd.read_csv(a.root / "images" / "metadata.csv")
    A, d = check_a(d, a.root, None, raw)
    B = check_b(d)
    C, fail, top5 = check_c(d, a.run)
    top5.to_csv(a.out.with_name("fine_lowalt_top5.csv"), index=False)
    fail.to_csv(a.out.with_name("fine_fail_lowalt.csv"), index=False)
    a.out.write_text(json.dumps({"A": A, "B": B, "C": C}, indent=1, default=float))
    print(json.dumps({"A": A, "C": C}, indent=1, default=float))


if __name__ == "__main__":
    main()
