"""Step 4: verify the candidates of a coarse run (point matching + MAGSAC++), dev split.

Usage:
    uv run python scripts/run_verify.py --coarse-run outputs/coarse/dev_every3
    uv run python scripts/run_verify.py --coarse-run outputs/coarse/dev_every3 --limit 20
    uv run python scripts/run_verify.py --coarse-run outputs/coarse/dev_every3 --matcher sift

Reads <coarse run>/candidates.csv and signals.csv (scripts/run_coarse.py), so coarse search
is not repeated. For each image: the top `verify.top_k` candidates are checked
(geoloc.verify.verify_candidates) on the prepared map of its site; the answer is the
verified candidate with the most inliers, else the coarse top-1. The truth is used only to
score.

Writes outputs/verify/<run>/:
  checks.csv       one row per checked candidate: inliers, homography parts, refined position
  candidates.csv   refined answer as rank 1, then the coarse candidates  (evaluate.py --candidates)
  predictions.csv  the answer for every image (matched; confidence = inliers / (inliers +
                   min_inliers), NOT calibrated: step 5 replaces it)   (evaluate.py --pred)
  signals.csv      coarse signals + verification signals (v_*) + timings; gt_* use the truth
  report.md        Recall@1 coarse vs verified, by site / texture, inliers right vs wrong, timings
Test-split images are refused unless --confirm-test.
"""

import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.eval.score import geodesic_m
from geoloc.geometry.camera import intrinsics_from_config
from geoloc.geometry.crs import latlon_to_utm, utm_to_latlon
from geoloc.io.output import write_predictions
from geoloc.io.uav_visloc import decode_reduction, drone_image_path, read_drone_image
from geoloc.offline.map_store import PreparedMap
from geoloc.verify.matchers import make_matcher
from geoloc.verify.verify import verify_candidates, verify_gsd

CHECK_COLS = ["rank", "score", "rotation_deg", "n_matches", "n_inliers", "inlier_ratio",
              "reproj_px", "plausible", "verified", "shift_m", "time_s"]


def pct(v):
    return "–" if pd.isna(v) else f"{v:.1%}"


def recall_table(sig: pd.DataFrame, by: str | None, ds) -> str:
    """Markdown: Recall@1 within d for the coarse top-1 and the verified answer."""
    groups = [("all", sig)] if by is None else list(sig.groupby(by, sort=True))
    head = "| " + (by or "images") + " | n | " + " | ".join(
        f"coarse <{d:g} m | verified <{d:g} m" for d in ds) + " |"
    lines = [head, "|" + "---|" * (2 + 2 * len(ds))]
    for g, d in groups:
        cells = []
        for dd in ds:
            cells += [pct((d.gt_err_coarse_m < dd).mean()), pct((d.gt_err_m < dd).mean())]
        lines.append(f"| {g} | {len(d)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(out_dir: Path, sig: pd.DataFrame, header: dict, ds) -> None:
    md = [f"# Verification: {header['run_name']}", ""]
    md += [f"- **{k}**: {v}" for k, v in header.items() if k != "run_name"]
    md += ["", "## Recall@1 (the answer within d of the truth)", "", recall_table(sig, None, ds)]
    for col in ("site", "texture_tag"):
        md += ["", f"### By {col}", "", recall_table(sig, col, ds)]

    ok = sig.gt_err_m < 100
    v = sig.v_verified > 0
    md += ["", "## Is 'verified' trustworthy? (answer within 100 m)", "",
           "| | n | answer < 100 m | median inliers |", "|---|---|---|---|"]
    for label, m in (("verified", v), ("not verified (coarse top-1 kept)", ~v)):
        d = sig[m]
        md.append(f"| {label} | {len(d)} | {pct(ok[m].mean()) if len(d) else '–'} | "
                  f"{d.v_inliers.median() if len(d) else float('nan'):.0f} |")
    md += ["", "Median inliers of the chosen candidate: "
           f"{sig.v_inliers[ok].median():.0f} when right (< 100 m), "
           f"{sig.v_inliers[~ok].median():.0f} when wrong.",
           "", "## Rank of the chosen candidate (verified images)", ""]
    if v.any():
        ranks = sig[v].v_rank.value_counts().sort_index()
        md += ["| coarse rank | images |", "|---|---|"]
        md += [f"| {int(k)} | {n} |" for k, n in ranks.items()]
    else:
        md.append("_none verified_")
    md += ["", "## Time per image (s)", "", "| stage | median | p90 |", "|---|---|---|"]
    for col, label in (("v_time_s", "verify (all candidates)"),
                       ("total_s", "total (coarse + verify)")):
        md.append(f"| {label} | {sig[col].median():.3f} | {sig[col].quantile(0.9):.3f} |")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def tiles_desc(vcfg: dict) -> str:
    """The tile GSD and margin rules of config `verify`, for the console and the report."""
    if vcfg.get("gsd_mode", "fixed") == "adaptive":
        gsd = (f"adaptive GSD (max of {vcfg['gsd_min_m']} m, native / {vcfg['max_upsample']}, "
               f"footprint / {vcfg['target_px']} px)")
    else:
        gsd = f"{vcfg['gsd_m']} m/px"
    return (f"{gsd}, margin max({vcfg['margin_min_m']} m, {vcfg['margin_cells']} x coarse cell)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--coarse-run", required=True, help="outputs/coarse/<run> directory")
    ap.add_argument("--limit", type=int, help="at most this many images (smoke test)")
    ap.add_argument("--site", nargs="+", help="restrict to these sites")
    ap.add_argument("--matcher", help="override config verify.matcher")
    ap.add_argument("--run-name")
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    vcfg = cfg["verify"]
    if args.matcher:
        vcfg["matcher"] = args.matcher
    coarse_dir = Path(args.coarse_run)
    cands = pd.read_csv(coarse_dir / "candidates.csv", dtype={"name": str})
    csig = pd.read_csv(coarse_dir / "signals.csv", dtype={"name": str, "site": str})
    cameras = yaml.safe_load(open(cfg["uav_visloc"]["cameras"]))["cameras"]
    meta = pd.read_parquet(Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet")
    meta = meta.set_index("filename")
    root, maps_root = Path(cfg["paths"]["uav_visloc"]), Path(cfg["paths"]["maps"])

    names = [n for n in csig.name if n in set(cands.name)]
    if args.site:
        names = [n for n in names if meta.loc[n, "site"] in args.site]
    if (meta.loc[names, "split"] == "test").any() and not args.confirm_test:
        ap.error("the run contains locked test-split images: pass --confirm-test")
    if args.limit and args.limit < len(names):
        names = [names[i] for i in np.unique(np.linspace(0, len(names) - 1, args.limit)
                                             .round().astype(int))]
    run_name = args.run_name or f"{coarse_dir.name}_{vcfg['matcher']}" + \
        (f"_n{args.limit}" if args.limit else "")
    out_dir = Path(vcfg["report"]["out_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(names)} images from {coarse_dir} -> {out_dir}")

    matcher = make_matcher(vcfg)
    print(f"matcher {matcher.name}, top_k {vcfg['top_k']}, tiles: {tiles_desc(vcfg)}")
    maps, check_rows, cand_rows, pred_rows, sig_rows = {}, [], [], [], []
    csig = csig.set_index("name")
    t_all = time.time()
    for i, name in enumerate(names):
        r = meta.loc[name].copy()
        r["filename"] = name
        if r.site not in maps:
            maps = {r.site: PreparedMap(maps_root / r.site, kind=vcfg["map_kind"])}
        pmap = maps[r.site]
        cam = cameras[r.camera_id]
        t0 = time.perf_counter()
        native_gsd = r.agl / intrinsics_from_config(cam)[0, 0]
        img = read_drone_image(drone_image_path(root, r.site, name),
                               decode_reduction(native_gsd, verify_gsd(r.agl, cam, vcfg)))
        c = cands[cands.name == name].sort_values("rank")
        e, n, _ = latlon_to_utm(c.latitude.values, c.longitude.values, epsg=pmap.epsg)
        peaks = [{"rank": int(k), "e": float(ee), "n": float(nn), "score": float(s),
                  "rotation_deg": float(rot)}
                 for k, ee, nn, s, rot in zip(c["rank"], np.atleast_1d(e), np.atleast_1d(n),
                                              c.score, c.rotation_deg)]
        cell = csig.loc[name].get("cell_m", cfg["coarse"]["cell_m"])
        res = verify_candidates(img, r, cam, pmap, peaks, matcher, vcfg, float(cell))
        total = time.perf_counter() - t0

        lat, lon = utm_to_latlon(res.e, res.n, pmap.epsg)
        err = float(geodesic_m(r.lat, r.lon, lat, lon))
        err_coarse = float(geodesic_m(r.lat, r.lon, c.latitude.iloc[0], c.longitude.iloc[0]))
        for ck in res.checks:
            la, lo = utm_to_latlon(ck.e_ref, ck.n_ref, pmap.epsg) if np.isfinite(ck.e_ref) \
                else (np.nan, np.nan)
            check_rows.append({"name": name, **{k: getattr(ck, k) for k in CHECK_COLS},
                               **{f"h_{k}": v for k, v in ck.parts.items()},
                               "ref_latitude": float(la), "ref_longitude": float(lo)})
        cand_rows.append({"name": name, "rank": 1, "latitude": float(lat),
                          "longitude": float(lon), "score": res.signals.get("v_inliers", 0)})
        for k, row in enumerate(c.itertuples(), 2):
            cand_rows.append({"name": name, "rank": k, "latitude": row.latitude,
                              "longitude": row.longitude, "score": row.score})
        inl = res.signals.get("v_inliers", 0)
        pred_rows.append({"name": name, "status": "matched", "latitude": float(lat),
                          "longitude": float(lon),
                          "confidence": inl / (inl + float(vcfg["min_inliers"]))})
        sig_rows.append({"name": name, **csig.loc[name].to_dict(), **res.signals,
                         "gt_err_m": err, "gt_err_coarse_m": err_coarse,
                         "verify_total_s": total, "total_s": csig.loc[name].get("total_s", 0)
                         + total})
        print(f"[{i + 1}/{len(names)}] {name}: coarse {err_coarse:7.0f} m -> {err:7.0f} m, "
              f"{'verified' if res.best is not None else 'not verified'} "
              f"(rank {res.signals.get('v_rank', float('nan')):.0f}, inliers {inl}), "
              f"{total:.2f} s", flush=True)

    sig = pd.DataFrame(sig_rows)
    pd.DataFrame(check_rows).to_csv(out_dir / "checks.csv", index=False)
    pd.DataFrame(cand_rows).to_csv(out_dir / "candidates.csv", index=False, float_format="%.8f")
    write_predictions(pd.DataFrame(pred_rows), out_dir / "predictions.csv")
    sig.to_csv(out_dir / "signals.csv", index=False)
    header = {"run_name": run_name, "coarse run": str(coarse_dir), "images": len(names),
              "matcher": vcfg["matcher"], "top_k": vcfg["top_k"],
              "tiles": tiles_desc(vcfg),
              "verified": f"plausible H and >= {vcfg['min_inliers']} inliers",
              "wall time": f"{time.time() - t_all:.0f} s",
              "created": dt.datetime.now().isoformat(timespec="seconds")}
    write_report(out_dir, sig, header, vcfg["report"]["recall_d_m"])
    print(f"\nwrote {out_dir}/{{checks,candidates,predictions,signals}}.csv and report.md")
    print((out_dir / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
