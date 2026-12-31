"""Stage 6a: coarse search (online steps 2-3) at one feature level, dev split.

Usage:
    uv run python scripts/run_coarse.py --split dev --every 3            # the dev run
    uv run python scripts/run_coarse.py --split dev --every 3 --limit 20 # smoke test
    uv run python scripts/run_coarse.py --split dev --site 06 --every 10
    uv run python scripts/run_coarse.py --split dev --sweep-images       # heading recovery

For each image (camera-A dev sites with a feature store; every N-th frame per site):
  query grids at every heading offset (geoloc.coarse.query) -> map window around the
  simulated prior (geoloc.coarse.window) -> masked cosine correlation, max over rotations,
  NMS top-K (geoloc.coarse.search). The prior comes from data/processed/priors_uav_visloc.parquet
  (scripts/make_priors.py); the truth is used only to score.

Writes outputs/coarse/<run>/:
  candidates.csv   name, rank, latitude, longitude, score, rotation_deg   (evaluate.py --candidates)
  predictions.csv  top-1 answered for every image (coarse-only baseline; confidence = s1 clipped
                   to [0, 1], NOT calibrated)                             (evaluate.py --pred)
  signals.csv      per-image signals + timings; gt_* columns use the truth (analysis only)
  report.md        Recall@K by site / texture / large maps, heading recovery, timings
Test-split sites are refused unless --confirm-test.
"""

import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.coarse.query import rotation_offsets
from geoloc.coarse.search import coarse_locate
from geoloc.eval.diagnostics import sweep_offsets, truth_diagnostics
from geoloc.eval.report import large_map_sites
from geoloc.eval.score import geodesic_m, recall_at_k, recall_by_group
from geoloc.geometry.camera import intrinsics_from_config
from geoloc.geometry.crs import latlon_to_utm, utm_to_latlon
from geoloc.io.output import write_predictions
from geoloc.io.uav_visloc import decode_reduction, drone_image_path, read_drone_image
from geoloc.offline.features import load_feature_level, store_dir
from geoloc.train.spectradino.encoder import make_query_encoder


def select_images(meta, cfg, split, sites, every, limit, only=None):
    """Rows of the split (minus eval.exclude_flags), every N-th frame per site in filename
    order (or exactly the names in `only`); with limit, that many spread evenly."""
    rows = meta[meta.split == split]
    for f in cfg["eval"]["exclude_flags"]:
        rows = rows[~rows["flags"].str.split("|").apply(lambda fl, f=f: f in fl)]
    if sites:
        rows = rows[rows.site.isin(sites)]
    if only is not None:
        rows = rows[rows.filename.isin(only)].sort_values("filename")
    else:
        rows = pd.concat([g.sort_values("filename").iloc[::every]
                          for _, g in rows.groupby("site", sort=True)])
    if limit and limit < len(rows):
        rows = rows.iloc[np.unique(np.linspace(0, len(rows) - 1, limit).round().astype(int))]
    return rows.reset_index(drop=True)


def pct(v):
    return "–" if pd.isna(v) else f"{v:.1%}"


def recall_md(table: pd.DataFrame, ds) -> str:
    """Markdown: one row per (group, K) or K, columns n + within_d."""
    cols = [f"within_{d:g}m" for d in ds]
    idx = list(table.index.names)
    t = table.reset_index()
    head = "| " + " | ".join(idx + (["n"] if "n" in t else []) + [f"<{d:g} m" for d in ds]) + " |"
    lines = [head, "|" + "---|" * (len(idx) + ("n" in t) + len(ds))]
    for _, r in t.iterrows():
        cells = [f"{r[i]:g}" if isinstance(r[i], float) else str(r[i]) for i in idx] \
            + ([str(int(r.n))] if "n" in t else [])
        lines.append("| " + " | ".join(cells + [pct(r[c]) for c in cols]) + " |")
    return "\n".join(lines)


def write_report(out_dir, sig, cands, truth, header, rcfg, large_sites, timings_cols):
    ks, ds = rcfg["recall_k"], rcfg["recall_d_m"]
    t = truth.copy()
    t["map_size"] = np.where(t.site.isin(large_sites), "large (08, 09)", "small")
    md = [f"# Coarse search: {header['run_name']}", ""]
    md += [f"- **{k}**: {v}" for k, v in header.items() if k != "run_name"]
    md += ["", "## Recall@K (any of the top K candidates within d of the truth)", "",
           recall_md(recall_at_k(cands, t, ks, ds), ds)]
    for col, title in (("site", "site"), ("texture_tag", "texture tag"),
                       ("map_size", "map size")):
        md += ["", f"### By {title}", "", recall_md(recall_by_group(cands, t, ks, ds, col), ds)]

    md += ["", "## Heading: best rotation vs the Stage 4 sweep", ""]
    h = sig.dropna(subset=["sweep_offset_deg", "best_rotation_deg"])
    if len(h):
        h = h.assign(diff=(h.best_rotation_deg - h.sweep_offset_deg).abs())
        md += ["Stage 4 measured the heading offset (phi1 + offset) by gradient NCC at the true "
               "position in 2° steps; the coarse search tries offsets in "
               f"{header['rotations']}. |difference| ≤ 4° counts as recovered.", "",
               "| images | n | median abs diff | within 2° | within 4° | within 8° |",
               "|---|---|---|---|---|---|"]
        for label, g in (("all with a sweep", h), ("top-1 < 100 m", h[h.gt_err_top1_m < 100]),
                         ("top-1 ≥ 100 m", h[h.gt_err_top1_m >= 100])):
            if len(g):
                md.append(f"| {label} | {len(g)} | {g['diff'].median():.1f}° | "
                          f"{pct((g['diff'] <= 2).mean())} | {pct((g['diff'] <= 4).mean())} | "
                          f"{pct((g['diff'] <= 8).mean())} |")
    else:
        md.append("_No image of this run is in the Stage 4 heading-sweep summaries._")

    md += ["", "## Truth diagnostics (gt_* columns)", "",
           f"- truth placement allowed: {pct(sig.gt_truth_allowed.mean())}",
           f"- median share of allowed placements scoring above the truth: "
           f"{sig.gt_truth_frac_above.median():.2%}",
           f"- median top-1 error: {sig.gt_err_top1_m.median():.0f} m", ""]
    md += ["## Signals: median by top-1 outcome", "",
           "| signal | top-1 < 100 m | top-1 ≥ 100 m |", "|---|---|---|"]
    ok = sig.gt_err_top1_m < 100
    for c in ("s1", "s2", "ratio_s1_s2", "diff_s1_s2", "z", "spread_top_m", "rotation_sharpness"):
        md.append(f"| {c} | {sig[c][ok].median():.3f} | {sig[c][~ok].median():.3f} |")

    md += ["", "## Timings per image (s)", "", "| stage | median | p90 |", "|---|---|---|"]
    for c in timings_cols:
        md.append(f"| {c[:-2]} | {sig[c].median():.3f} | {sig[c].quantile(0.9):.3f} |")
    (out_dir / "report.md").write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--every", type=int, default=3, help="every N-th frame per site")
    ap.add_argument("--limit", type=int, help="at most this many images (smoke test)")
    ap.add_argument("--site", nargs="+", help="restrict to these sites")
    ap.add_argument("--sweep-images", action="store_true",
                    help="instead of every N-th frame, the images Stage 4 measured the heading "
                         "of (outputs/normalisation/summary_*.csv): the heading-recovery check")
    ap.add_argument("--run-name")
    ap.add_argument("--store", help="feature store root (default: config paths.map_store)")
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test:
        ap.error("the test split is locked: pass --confirm-test only for final reports")

    cfg = yaml.safe_load(open(args.config))
    ccfg, rcfg = cfg["coarse"], cfg["coarse"]["report"]
    cell = float(ccfg["cell_m"])
    radius = float(cfg["prior"]["radius_m"])
    cameras = yaml.safe_load(open(cfg["uav_visloc"]["cameras"]))["cameras"]
    splits = yaml.safe_load(open(cfg["uav_visloc"]["splits"]))
    processed = Path(cfg["paths"]["processed"])
    meta = pd.read_parquet(processed / "uav_visloc_meta.parquet")
    priors = pd.read_parquet(processed / "priors_uav_visloc.parquet").set_index("name")
    store = Path(args.store or cfg["paths"]["map_store"])
    root = Path(cfg["paths"]["uav_visloc"])
    sweep = sweep_offsets(Path(cfg["paths"]["outputs"]) / "normalisation")

    rows = select_images(meta, cfg, args.split, args.site, args.every, args.limit,
                         only=set(sweep.index) if args.sweep_images else None)
    kind = cfg["features"].get("map_kind", "rgb")
    proj = cfg["features"].get("projection", "pca")
    missing = sorted(s for s in rows.site.unique()
                     if not (store_dir(s, kind, store, proj) / "manifest.json").exists())
    if missing:
        raise SystemExit(f"no feature store for sites {missing} (run scripts/encode_map.py)")
    run_name = args.run_name or (f"{args.split}_" + ("sweep" if args.sweep_images
                                                      else f"every{args.every}")
                                 + (f"_n{args.limit}" if args.limit else ""))
    out_dir = Path(rcfg["out_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} images from sites {sorted(rows.site.unique())} -> {out_dir}")

    enc = make_query_encoder(cfg)
    print(f"encoder on {enc.device} (fp16={enc.fp16})")
    grids, sig_rows, cand_rows, pred_rows = {}, [], [], []
    t_all = time.time()
    for i, r in rows.iterrows():
        if r.site not in grids:
            grids = {r.site: load_feature_level(store_dir(r.site, kind, store, proj), cell,  # one site
                                                use_dim=ccfg.get("use_dim"))}         # at a time
        grid = grids[r.site]
        cam = cameras[r.camera_id]
        t0 = time.perf_counter()
        native_gsd = r.agl / intrinsics_from_config(cam)[0, 0]
        img = read_drone_image(drone_image_path(root, r.site, r.filename),
                               decode_reduction(native_gsd, cell / enc.patch_px))
        t_dec = time.perf_counter() - t0
        pr = priors.loc[r.filename]
        pe, pn, _ = latlon_to_utm(pr.prior_lat, pr.prior_lon, epsg=grid.epsg)
        q, res = coarse_locate(img, r, cam, grid, (float(pe), float(pn)), ccfg, enc, radius)
        total = time.perf_counter() - t0
        rec = {"name": r.filename, "site": r.site, "texture_tag": r.texture_tag, "agl": r.agl,
               "query_cells": q.n, "footprint_w_m": q.footprint_m[0],
               "footprint_h_m": q.footprint_m[1], "prior_dist_m": pr.prior_dist_m,
               "sweep_offset_deg": sweep.get(r.filename, np.nan)}
        if res is None or not res.peaks:
            rec.update({"n_peaks": 0, "decode_s": t_dec, "total_s": total})
            sig_rows.append(rec)
            pred_rows.append({"name": r.filename, "status": "no_match", "latitude": np.nan,
                              "longitude": np.nan, "confidence": np.nan})
            print(f"[{i + 1}/{len(rows)}] {r.filename}: no allowed placement")
            continue
        e = np.array([p["e"] for p in res.peaks])
        n = np.array([p["n"] for p in res.peaks])
        lat, lon = utm_to_latlon(e, n, grid.epsg)
        err = geodesic_m(r.lat, r.lon, lat, lon)
        for p, la, lo in zip(res.peaks, lat, lon):
            cand_rows.append({"name": r.filename, "rank": p["rank"], "latitude": float(la),
                              "longitude": float(lo), "score": p["score"],
                              "rotation_deg": p["rotation_deg"]})
        pred_rows.append({"name": r.filename, "status": "matched", "latitude": float(lat[0]),
                          "longitude": float(lon[0]),
                          "confidence": float(np.clip(res.peaks[0]["score"], 0, 1))})
        te, tn, _ = latlon_to_utm(r.lat, r.lon, epsg=grid.epsg)
        hit = np.nonzero(err < 100)[0]
        rec.update(res.signals)
        rec.update({f"curve_{o:+.0f}": c for o, c in zip(res.offsets_deg, res.curve)})
        rec.update(truth_diagnostics(res, q, (float(te), float(tn))))
        rec.update({"gt_err_top1_m": float(err[0]),
                    "gt_first_rank_100m": int(hit[0]) + 1 if len(hit) else np.nan,
                    "decode_s": t_dec, **res.timings, "total_s": total})
        sig_rows.append(rec)
        print(f"[{i + 1}/{len(rows)}] {r.filename}: top-1 err {err[0]:7.0f} m, s1 "
              f"{res.signals['s1']:.3f}, z {res.signals['z']:5.1f}, rot "
              f"{res.signals['best_rotation_deg']:+.0f} (sweep {rec['sweep_offset_deg']:+.0f}), "
              f"{total:.2f} s", flush=True)

    sig = pd.DataFrame(sig_rows)
    cands = pd.DataFrame(cand_rows, columns=["name", "rank", "latitude", "longitude", "score",
                                             "rotation_deg"])
    cands.to_csv(out_dir / "candidates.csv", index=False, float_format="%.8f")
    write_predictions(pd.DataFrame(pred_rows), out_dir / "predictions.csv")
    sig.to_csv(out_dir / "signals.csv", index=False)

    truth = rows.rename(columns={"filename": "name"})[["name", "lat", "lon", "site",
                                                       "texture_tag"]]
    tcols = [c for c in ("decode_s", "normalise_s", "encode_s", "window_s", "correlate_s",
                         "peaks_s", "total_s") if c in sig]
    offs = rotation_offsets(ccfg["rotation"])
    header = {"run_name": run_name, "split": args.split, "images": len(rows),
              "sites": ", ".join(sorted(rows.site.unique())),
              "frames": ("Stage 4 heading-sweep images" if args.sweep_images
                         else f"every {args.every}") + (f", limited to {args.limit}"
                                                        if args.limit else ""),
              "cell": f"{cell:g} m (query at {cell / enc.patch_px:.3f} m/px)",
              "rotations": f"{offs[0]:+.0f}…{offs[-1]:+.0f}° step {ccfg['rotation']['step_deg']}°"
                           f" ({len(offs)})",
              "fill": ccfg["query"]["fill"], "prior radius": f"{radius:g} m",
              "device": enc.device, "wall time": f"{time.time() - t_all:.0f} s",
              "created": dt.datetime.now().isoformat(timespec="seconds")}
    write_report(out_dir, sig, cands, truth, header, rcfg, large_map_sites(splits), tcols)
    print(f"\nwrote {out_dir}/{{candidates,predictions,signals}}.csv and report.md")
    print((out_dir / "report.md").read_text())


if __name__ == "__main__":
    main()
