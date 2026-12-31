"""Failure analysis of a coarse-search run (dev only; the pipeline itself is unchanged).

Usage (after scripts/run_coarse.py):
    uv run python scripts/analyse_coarse_failures.py --run outputs/coarse/dev_every3 \
        --sweep-run outputs/coarse/dev_sweep

Reads <run>/{signals,candidates}.csv (and the optional --sweep-run, a run_coarse --sweep-images
run, for heading recovery on all Stage 4 images) and writes:
  <run>/failure_analysis.md   tables (also appended to <run>/report.md, replacing an older copy)
  <run>/failures.csv          one row per failure with its flags and primary category
  <run>/failures/<category>/<name>.png   example panels (photo vs map at truth and at top-1,
                                         heatmap, rotation curves)
Sections:
  1. heading recovery per site and flight leg; GPU timing per stage
  2. failures = no top-10 candidate within 100 m. Each is re-run through coarse_locate (same
     config) to get the best score within 100 m of the truth, s(truth), and its rotation.
     Flags: low_texture (texture tag low: water, forest, bare fields); rot_edge (the best
     rotation near the truth is +-28 AND clearly better than the rest of the curve there, by
     >= ROT_GAIN over its median: the heading is beyond the searched range; a flat curve on a
     featureless photo puts the argmax anywhere, so it does not count);
     map_edge (truth closer than half the footprint width to nodata or the map border, or
     the truth placement was not allowed); lookalike (s(truth) >= 0.9 s1); appearance
     (s(truth) < 0.9 s1: the truth itself scores poorly). Primary category = the first flag
     in that order.
  3. near misses = truth within 100 m at rank 2..10: rank histogram and score gap to rank 1
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from geoloc.coarse.query import rotation_offsets
from geoloc.coarse.search import coarse_locate, correlate, rotation_curve
from geoloc.coarse.window import allowed_mask, placement_centres, placement_of_centre
from geoloc.geometry.camera import intrinsics_from_config
from geoloc.geometry.crs import latlon_to_utm, utm_to_pixel
from geoloc.io.uav_visloc import decode_reduction, drone_image_path, read_drone_image
from geoloc.offline.features import Dinov2Encoder, load_feature_level, store_for
from geoloc.offline.map_store import PreparedMap

CATEGORIES = ["map_edge", "low_texture", "rot_edge", "lookalike", "appearance"]
ROT_GAIN = 0.02         # rot_edge needs the score near the truth this much above its median
LOCAL_M = 100.0          # "near the truth" radius for s(truth)
MARK = "<!-- failure analysis -->"


def md(df: pd.DataFrame, nd: int = 2) -> str:
    """Markdown table (index as the first column)."""
    df = df.round(nd).reset_index()
    rows = [list(map(str, df.columns)), ["---"] * df.shape[1]] + \
        [[str(v) for v in row] for row in df.values.tolist()]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def sweep_table(norm_dir: Path) -> pd.DataFrame:
    """name -> Stage 4 sweep offset and flight leg (phi2 rounded to 90 deg)."""
    out = []
    for p in sorted(norm_dir.glob("summary_*.csv")):
        d = pd.read_csv(p, dtype={"site": str, "leg": str})
        if "sweep_offset_deg" in d:
            out.append(d[["name", "sweep_offset_deg", "leg"]])
    return pd.concat(out).drop_duplicates("name").set_index("name")


def heading_section(sig: pd.DataFrame, sweep: pd.DataFrame, source: str) -> list[str]:
    h = sig.drop(columns=["sweep_offset_deg"], errors="ignore").join(sweep, on="name",
                                                                     how="inner")
    h = h.dropna(subset=["best_rotation_deg"])
    if h.empty:
        return [f"### Heading recovery ({source}): no image with a Stage 4 sweep", ""]
    h["diff"] = (h.best_rotation_deg - h.sweep_offset_deg).abs()
    h["ok"] = h.gt_err_top1_m < 100

    def agg(g):
        ok = g[g.ok]
        return pd.Series({"n": len(g), "sweep_median": g.sweep_offset_deg.median(),
                          "best_rot_median": g.best_rotation_deg.median(),
                          "median_abs_diff": g["diff"].median(),
                          "within_4": (g["diff"] <= 4).mean(),
                          "top1_ok": len(ok),
                          "within_4_if_top1_ok": (ok["diff"] <= 4).mean() if len(ok) else np.nan})

    t = h.groupby(["site", "leg"]).apply(agg, include_groups=False)
    t.loc[("all", ""), :] = agg(h)
    t[["n", "top1_ok"]] = t[["n", "top1_ok"]].astype(int)
    return [f"### Heading recovery per site and leg ({source}, {len(h)} images)", "",
            "Leg = φ2 rounded to 90°. Offsets are degrees added to φ1. 'within_4' = "
            "|best rotation − sweep| ≤ 4° (the search step).", "", md(t, 2), ""]


def timing_section(sig: pd.DataFrame, n_imgs: int) -> list[str]:
    cols = ["decode_s", "normalise_s", "encode_s", "window_s", "correlate_s", "peaks_s",
            "total_s"]
    sig = sig.assign(map_size=np.where(sig.site.isin(["08", "09"]), "large (08, 09)", "small"))
    rows = {}
    for label, g in [("all", sig)] + list(sig.groupby("map_size")):
        for c in cols:
            rows[(label, c[:-2])] = {"median_ms": 1000 * g[c].median(),
                                     "p90_ms": 1000 * g[c].quantile(0.9)}
    t = pd.DataFrame(rows).T.unstack(0)
    t.columns = [f"{a} {b}" for a, b in t.columns]
    t = t.reindex([c[:-2] for c in cols])
    return ["### GPU timing per image (ms)", "",
            "normalise = 15 warps; encode = DINOv2 on 15 canvases (one batch); correlate = "
            "window to GPU + 2 conv2d + copy back; peaks = allowed mask, max over rotations, "
            "NMS and signals (CPU). The first image includes CUDA warm-up.", "",
            md(t, 0), ""]


def edge_distance_m(grid, e, n) -> float:
    """Distance (m) from (e, n) to the nearest invalid cell or the grid border."""
    v = np.pad(np.asarray(grid.valid), 1).astype(np.uint8)
    d = cv2.distanceTransform(v, cv2.DIST_L2, 5)[1:-1, 1:-1]
    col, row = utm_to_pixel(e, n, grid.transform)
    r, c = int(np.floor(row)), int(np.floor(col))
    if not (0 <= r < d.shape[0] and 0 <= c < d.shape[1]):
        return 0.0
    return float(d[r, c] * grid.cell_m)


def rerun(r, cam, grid, prior_en, ccfg, enc, radius, root):
    """coarse_locate again, plus the per-rotation scores (for the curves) and s(truth)."""
    cell = float(ccfg["cell_m"])
    img = read_drone_image(drone_image_path(root, r.site, r["name"]),
                           decode_reduction(r.agl / intrinsics_from_config(cam)[0, 0],
                                            cell / enc.patch_px))
    q, res = coarse_locate(img, r, cam, grid, prior_en, ccfg, enc, radius)
    win = res.window
    scores, counts = correlate(win.features, win.valid, q.features, q.valid,
                               fp16=ccfg["search"]["fp16"])
    ok = allowed_mask(win, counts, q.valid.sum(axis=(1, 2)), q.n, radius,
                      ccfg["window"]["min_map_overlap"])
    scores = np.where(ok, scores, -np.inf)
    te, tn, _ = latlon_to_utm(r.lat, r.lon, epsg=grid.epsg)
    ty, tx = placement_of_centre(win, te, tn, q.n)
    ty, tx = int(round(float(ty))), int(round(float(tx)))
    rad = LOCAL_M / cell
    yy, xx = np.mgrid[0:res.heat.shape[0], 0:res.heat.shape[1]]
    near = (yy - ty) ** 2 + (xx - tx) ** 2 <= rad ** 2
    hv = np.where(near, res.heat, -np.inf)
    s_truth, rot_truth, yx_truth = np.nan, np.nan, (ty, tx)
    if np.isfinite(hv).any():
        y, x = np.unravel_index(int(np.argmax(hv)), hv.shape)
        s_truth, rot_truth, yx_truth = float(hv[y, x]), float(q.offsets_deg[res.rot_idx[y, x]]), (y, x)
    curve_truth = rotation_curve(scores, yx_truth, rad)
    return {"q": q, "res": res, "true_en": (float(te), float(tn)), "s_truth": s_truth,
            "rot_truth": rot_truth, "curve_truth": curve_truth, "yx_truth": yx_truth}


def map_crop(pm, e, n, half_m, gsd):
    w = pm.read((e - half_m, n - half_m, e + half_m, n + half_m), gsd)
    return np.transpose(w.data, (1, 2, 0))


def outline(img, mask, color):
    out = img.copy()
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, color, 2)
    return out


def save_panel(path, r, rr, pm, prior_en, radius, title):
    q, res = rr["q"], rr["res"]
    off = list(q.offsets_deg)
    k1 = off.index(res.peaks[0]["rotation_deg"])
    kt = off.index(rr["rot_truth"]) if np.isfinite(rr["rot_truth"]) else k1
    half, gsd = q.n * q.cell_m / 2, q.cell_m / 14
    te, tn = rr["true_en"]
    p0 = res.peaks[0]
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    ax[0, 0].imshow(outline(q.canvases[kt], q.valid_px[kt], (255, 220, 0)))
    ax[0, 0].set_title(f"photo at the truth's best rotation ({off[kt]:+.0f}°)")
    ax[0, 1].imshow(outline(map_crop(pm, te, tn, half, gsd), q.valid_px[kt], (255, 220, 0)))
    ax[0, 1].set_title(f"map at TRUTH  s(truth) = {rr['s_truth']:.3f}")
    ax[1, 0].imshow(outline(q.canvases[k1], q.valid_px[k1], (255, 60, 60)))
    ax[1, 0].set_title(f"photo at the top-1 rotation ({off[k1]:+.0f}°)")
    ax[1, 1].imshow(outline(map_crop(pm, p0["e"], p0["n"], half, gsd), q.valid_px[k1],
                            (255, 60, 60)))
    ax[1, 1].set_title(f"map at TOP-1  s1 = {p0['score']:.3f}")
    for a in (ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]):
        a.axis("off")
    # heatmap in km relative to the prior
    win = res.window
    e_cols, _ = placement_centres(win, 0, np.arange(res.heat.shape[1]), q.n)
    _, n_rows = placement_centres(win, np.arange(res.heat.shape[0]), 0, q.n)
    ext = [(e_cols[0] - prior_en[0]) / 1e3, (e_cols[-1] - prior_en[0]) / 1e3,
           (n_rows[-1] - prior_en[1]) / 1e3, (n_rows[0] - prior_en[1]) / 1e3]
    a = ax[0, 2]
    im = a.imshow(np.where(np.isfinite(res.heat), res.heat, np.nan), extent=ext,
                  cmap="viridis", origin="upper")
    fig.colorbar(im, ax=a, fraction=0.046)
    a.add_patch(plt.Circle((0, 0), radius / 1e3, fill=False, ls="--", color="k"))
    for p in res.peaks:
        a.annotate(str(p["rank"]), ((p["e"] - prior_en[0]) / 1e3, (p["n"] - prior_en[1]) / 1e3),
                   color="red", fontsize=9, ha="center", va="center", weight="bold")
    a.plot((te - prior_en[0]) / 1e3, (tn - prior_en[1]) / 1e3, "*", ms=16, mfc="gold", mec="k")
    a.set_title("heatmap (km from prior): ★ truth, numbers = top-K")
    a = ax[1, 2]
    a.plot(off, res.curve, "o-", color="tab:red", label="near top-1")
    a.plot(off, rr["curve_truth"], "s-", color="goldenrod", label="near truth")
    if np.isfinite(r.sweep_offset_deg):
        a.axvline(r.sweep_offset_deg, color="gray", ls=":", label="Stage 4 sweep")
    a.set_xlabel("heading offset added to φ1 (°)")
    a.set_ylabel("best score")
    a.legend()
    a.set_title("score vs rotation")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def pick(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """n rows spread evenly over the name order (covers sites and flight parts)."""
    df = df.sort_values("name")
    return df.iloc[np.unique(np.linspace(0, len(df) - 1, min(n, len(df))).round().astype(int))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--sweep-run", help="run_coarse --sweep-images output, for heading recovery")
    ap.add_argument("--examples", type=int, default=10)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    ccfg = cfg["coarse"]
    radius = float(cfg["prior"]["radius_m"])
    run = Path(args.run)
    cameras = yaml.safe_load(open(cfg["uav_visloc"]["cameras"]))["cameras"]
    meta = pd.read_parquet(Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet")
    if meta[meta.filename.isin(pd.read_csv(run / "signals.csv").name)].split.eq("test").any():
        raise SystemExit("dev only: this run contains test-split images")
    priors = pd.read_parquet(Path(cfg["paths"]["processed"]) / "priors_uav_visloc.parquet"
                             ).set_index("name")
    store, root = Path(cfg["paths"]["map_store"]), Path(cfg["paths"]["uav_visloc"])
    sweep = sweep_table(Path(cfg["paths"]["outputs"]) / "normalisation")
    sig = pd.read_csv(run / "signals.csv", dtype={"site": str})
    cands = pd.read_csv(run / "candidates.csv")
    n = len(sig)
    out = [MARK, "", f"## Failure analysis ({run.name}, {n} images)", ""]

    # ---- 1. heading and timing ---------------------------------------------------------------
    out += heading_section(sig, sweep, run.name)
    if args.sweep_run:
        out += heading_section(pd.read_csv(Path(args.sweep_run) / "signals.csv",
                                           dtype={"site": str}), sweep, Path(args.sweep_run).name)
    out += timing_section(sig, n)

    # ---- 2. failures -------------------------------------------------------------------------
    m = meta.set_index("filename")
    sig = sig.join(m[["lat", "lon", "phi1", "phi2", "camera_id"]], on="name")
    sig["leg"] = (np.round(sig.phi2 / 90.0).astype(int) * 90 % 360).map("{:03d}".format)
    grids, edge = {}, []
    for s, g in sig.groupby("site"):
        grids[s] = load_feature_level(store_for(cfg, s), float(ccfg["cell_m"]),
                                      use_dim=ccfg.get("use_dim"))
        for r in g.itertuples():
            e, nn, _ = latlon_to_utm(r.lat, r.lon, epsg=grids[s].epsg)
            edge.append((r.Index, edge_distance_m(grids[s], float(e), float(nn))))
    sig["edge_dist_m"] = pd.Series(dict(edge))
    fail = sig[sig.gt_first_rank_100m.isna()].copy()
    print(f"{len(fail)} failures: re-running coarse_locate for s(truth) and the panels ...")

    enc = Dinov2Encoder(cfg["features"]["model"], fp16=cfg["features"]["fp16"])
    pms = {}

    def rerun_image(name: str):
        """Re-run one image (nothing is cached: one re-run holds ~80 MB of canvases and
        window, so keeping all failures in memory does not fit)."""
        row = sig.loc[sig["name"] == name].iloc[0]
        pr = priors.loc[name]
        pe, pn, _ = latlon_to_utm(pr.prior_lat, pr.prior_lon, epsg=grids[row.site].epsg)
        prior_en = (float(pe), float(pn))
        return row, rerun(row, cameras[row.camera_id], grids[row.site], prior_en, ccfg, enc,
                          radius, root), prior_en

    fail[["s_truth", "rot_truth", "rot_gain", "s1_rerun"]] = np.nan
    for i, r in enumerate(fail.itertuples()):
        _, rr, _ = rerun_image(r.name)
        ct = rr["curve_truth"]
        gain = float(np.nanmax(ct) - np.nanmedian(ct)) if np.isfinite(ct).any() else np.nan
        fail.loc[r.Index, ["s_truth", "rot_truth", "rot_gain", "s1_rerun"]] = \
            [rr["s_truth"], rr["rot_truth"], gain, rr["res"].peaks[0]["score"]]
        del rr
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(fail)}", flush=True)
    rmax = float(np.abs(rotation_offsets(ccfg["rotation"])).max())
    fail["low_texture"] = fail.texture_tag.eq("low")
    fail["rot_edge"] = (fail.rot_truth.abs() >= rmax - 1e-6) & (fail.rot_gain >= ROT_GAIN)
    fail["winner_rot_edge"] = fail.best_rotation_deg.abs() >= rmax - 1e-6
    fail["map_edge"] = (fail.edge_dist_m < 0.5 * fail.footprint_w_m) | \
        ~fail.gt_truth_allowed.astype(bool)
    fail["lookalike"] = fail.s_truth >= 0.9 * fail.s1
    fail["appearance"] = ~fail.lookalike
    fail["primary"] = fail[CATEGORIES].idxmax(axis=1)
    fail.to_csv(run / "failures.csv", index=False)

    out += [f"### Failures: no top-10 candidate within 100 m ({len(fail)} of {n}, "
            f"{len(fail) / n:.1%})", "",
            f"s(truth) = best heatmap score within {LOCAL_M:g} m of the truth (re-run; s1 "
            f"reproduces to {np.nanmax(np.abs(fail.s1_rerun - fail.s1)):.1e}). Primary "
            f"category = first flag in the order {', '.join(CATEGORIES)}.", ""]
    prim = pd.crosstab(fail.site, fail.primary).reindex(columns=CATEGORIES, fill_value=0)
    prim["failures"] = prim.sum(axis=1)
    prim["images"] = sig.groupby("site").size()
    prim["failure_rate"] = prim.failures / prim.images
    prim.loc["all"] = prim.sum(numeric_only=True)
    prim.loc["all", "failure_rate"] = len(fail) / n
    ints = CATEGORIES + ["failures", "images"]
    prim[ints] = prim[ints].astype(int)
    out += ["**Primary category per site**", "", md(prim, 3), ""]
    flags = fail.groupby("site")[CATEGORIES + ["winner_rot_edge"]].sum()
    flags.loc["all"] = flags.sum()
    out += ["**All flags per site** (an image can have several)", "", md(flags.astype(int)), ""]
    base = sig.assign(low=sig.texture_tag.eq("low"),
                      edge=sig.edge_dist_m < 0.5 * sig.footprint_w_m,
                      failed=sig.gt_first_rank_100m.isna())
    rates = pd.DataFrame({
        "share of all images": [base.low.mean(), base.edge.mean()],
        "failure rate when flagged": [base[base.low].failed.mean(), base[base.edge].failed.mean()],
        "failure rate otherwise": [base[~base.low].failed.mean(), base[~base.edge].failed.mean()]},
        index=pd.Index(["low_texture", "map_edge"], name="flag"))
    out += ["**Base rates over all images**", "", md(rates, 3), ""]
    nl = base[~base.low].groupby("site").agg(images=("failed", "size"),
                                             failure_rate=("failed", "mean"),
                                             query_cells=("query_cells", "median"),
                                             agl_m=("agl", "median"))
    out += ["**Failure rate of images that are NOT low texture**", "", md(nl, 3), ""]
    out += ["**Score at the truth vs the winner (failures)**", "",
            md(fail.groupby("primary")[["s1", "s_truth"]].median()
               .assign(ratio=lambda d: d.s_truth / d.s1).reindex(CATEGORIES).dropna(), 3), ""]
    f8 = fail[fail.site == "08"]
    if len(f8):
        t8 = f8.groupby("leg").agg(failures=("name", "size"),
                                   rot_truth_median=("rot_truth", "median"),
                                   rot_edge=("rot_edge", "sum"),
                                   low_texture=("low_texture", "sum"),
                                   s1=("s1", "median"), s_truth=("s_truth", "median"))
        t8["images"] = sig[sig.site == "08"].groupby("leg").size()
        out += ["**Site 08 by flight leg**", "", md(t8, 3), ""]

    # ---- 3. near misses ----------------------------------------------------------------------
    near = sig[sig.gt_first_rank_100m.between(2, 10)].copy()
    first = cands.merge(near[["name", "gt_first_rank_100m"]], on="name")
    first = first[first["rank"] == first.gt_first_rank_100m].set_index("name").score
    near["s_hit"] = near.name.map(first)
    near["gap"] = near.s1 - near.s_hit
    near["rel_gap"] = near.gap / near.s1
    hist = near.gt_first_rank_100m.astype(int).value_counts().sort_index()
    out += [f"### Near misses: truth in the top-10 but not top-1 ({len(near)} of {n}, "
            f"{len(near) / n:.1%})", "",
            "Rank = first candidate within 100 m. Gap = s1 − its score. These are what step 4 "
            "(verification) can recover.", "",
            md(pd.DataFrame({"images": hist, "cumulative": hist.cumsum()}).rename_axis("rank")),
            "", md(near.groupby(near.gt_first_rank_100m.astype(int))[["gap", "rel_gap"]]
                   .median().rename_axis("rank"), 3), "",
            f"Median gap {near.gap.median():.3f} (p90 {near.gap.quantile(0.9):.3f}); median "
            f"relative gap {near.rel_gap.median():.1%}. Per site: "
            + ", ".join(f"{s} {c}" for s, c in near.groupby("site").size().items()), ""]

    # ---- 4. examples -------------------------------------------------------------------------
    ex = []
    groups = [(c, fail[fail.primary == c]) for c in CATEGORIES] + [("near_miss", near)]
    for cat, g in groups:
        for r in pick(g, args.examples).itertuples():
            row, rr, prior_en = rerun_image(r.name)
            if r.site not in pms:
                pms[r.site] = PreparedMap(Path(cfg["paths"]["maps"]) / r.site)
            path = run / "failures" / cat / f"{Path(r.name).stem}.png"
            title = (f"{r.name} · {cat} · texture {row.texture_tag} · AGL {row.agl:.0f} m · "
                     f"top-1 error {row.gt_err_top1_m:.0f} m · s1 {row.s1:.3f} · "
                     f"s(truth) {rr['s_truth']:.3f} · edge {row.edge_dist_m:.0f} m")
            save_panel(path, row, rr, pms[r.site], prior_en, radius, title)
            ex.append({"category": cat, "name": r.name, "png": str(path)})
    pd.DataFrame(ex).to_csv(run / "failure_examples.csv", index=False)
    out += ["### Examples", "", f"{len(ex)} panels under `{run}/failures/<category>/` "
            "(list: failure_examples.csv). In the Coarse search explorer pick the same site and "
            "image name to explore one live.", ""]

    text = "\n".join(out)
    (run / "failure_analysis.md").write_text(text)
    rep = (run / "report.md").read_text()
    rep = rep.split(MARK)[0].rstrip() + "\n\n" + text
    (run / "report.md").write_text(rep)
    print(text)


if __name__ == "__main__":
    main()
