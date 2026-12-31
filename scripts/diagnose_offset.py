"""Hypothesis A: the "common thermal offset". Do the cells of a thermal query collapse onto one
direction after the map's PCA and L2 normalisation, while map cells stay varied?
(geoloc/eval/failure.py; notebooks/05_failure_diagnosis.ipynb)

Usage:
    uv run python scripts/diagnose_offset.py                        # every thermal_quick frame
    uv run python scripts/diagnose_offset.py --limit 60             # a spread subset (quick look)
    uv run python scripts/diagnose_offset.py --center self --out outputs/diagnosis/offset_center
                                                                    # after query self-centring
    CUDA_VISIBLE_DEVICES="" uv run python scripts/diagnose_offset.py --limit 60   # CPU only

Per frame (true heading phi1, the run's level, the run's encoder / PCA / fill): the query cells
(n x n canvas) and a random map window of the same size at the same level:
  q_cos_mean / m_cos_mean  mean |cos| between each cell and its own set's mean direction
  q_mean_norm / m_mean_norm  norm of the mean of the unit cell vectors (1 = all identical)
  q_pre_offset             |mean| / mean |x| of the query tokens after the map's PCA, before
                           normalisation; m_pre_offset the same for map crops encoded the same
                           way (the map's PCA is centred on map tokens, so ~0 expected)
Dataset level: the mean query direction (all / day / night) vs the map's mean direction
(cosine), and where on the map that direction lives: the 1 % of 8 m map cells best aligned with
it, their share of water-like / low-texture / (near-)no-data cells vs the map overall.
Writes outputs/diagnosis/offset/ (per_frame.parquet, cos_values.npz, directions.npz,
summary.json). Runtime: ~0.1 s per frame on a GPU, ~0.5-1 s on the CPU.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.coarse.query import build_query
from geoloc.eval import datasets as ds
from geoloc.eval import failure as fl
from geoloc.eval.coarse_replay import load_run
from geoloc.geometry.crs import latlon_to_utm
from geoloc.offline.features import Dinov2Encoder, load_feature_level, store_for
from geoloc.offline.map_store import PreparedMap
from geoloc.pipeline import Pipeline

RUN = "outputs/benchmark/thermal_rgb_adapt_rot4_prior/thermal_quick"


def spread(df: pd.DataFrame, k: int | None) -> pd.DataFrame:
    df = df.sort_values("name").reset_index(drop=True)
    if not k or k >= len(df):
        return df
    return df.iloc[np.unique(np.linspace(0, len(df) - 1, k).round().astype(int))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--limit", type=int, help="frames, spread over the set (default all)")
    ap.add_argument("--map-crops", type=int, default=100, help="map crops encoded as reference")
    ap.add_argument("--near-m", type=float, default=16.0, help="near no-data: closer than this")
    ap.add_argument("--center", choices=["none", "self"],
                    help="coarse.query.center for the query cells (default: the run's)")
    ap.add_argument("--out", default="outputs/diagnosis/offset")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    run = load_run(args.run)
    cfg = run.cfg
    rng = np.random.default_rng(int(cfg["seed"]))
    meta = pd.read_parquet(ds.meta_path(cfg)).set_index("filename", drop=False)
    priors = pd.read_parquet(ds.priors_path(cfg)).set_index("name")
    cams = yaml.safe_load(open(ds.cameras_path(cfg)))["cameras"]
    enc = Dinov2Encoder(cfg["features"]["model"], fp16=cfg["features"]["fp16"])
    m = ds.map_name(cfg, meta.iloc[0])
    grids = {}
    pm_rgb = PreparedMap(Path(cfg["paths"]["maps"]) / m, kind="rgb", num_threads=8)
    frames = spread(run.images, args.limit)
    recs, qvals, mvals = [], {"day": [], "night": []}, {"day": [], "night": []}
    sums = {}
    for i, im in enumerate(frames.itertuples()):
        cell = float(im.cell_m)
        if cell not in grids:
            grids[cell] = load_feature_level(store_for(cfg, m), cell,
                                             use_dim=cfg["coarse"].get("use_dim"))
        g = grids[cell]
        row = meta.loc[im.name]
        cam = cams[row.camera_id]
        ccfg = {**cfg["coarse"], "cell_m": cell, "rotation": {"max_deg": 0, "step_deg": 1}}
        if args.center:
            ccfg["query"] = {**ccfg["query"], "center": args.center}
        pipe = Pipeline({**cfg, "coarse": ccfg}, {cell: g}, None, enc, None)
        img = pipe.decode(ds.image_path(cfg, row), row, cam, cell)
        pr = priors.loc[im.name]
        pe, pn, _ = latlon_to_utm(float(pr.prior_lat), float(pr.prior_lon), epsg=g.epsg)
        q = build_query(img, row, cam, ccfg, g.pca, enc, g.epsg, (float(pe), float(pn)))
        qf, qv = q.features[0], q.valid[0]
        proj = g.pca.project(enc(q.canvases[:1]))[0]
        win = fl.random_window(g.features, g.valid, q.n, rng)
        mf, mv = win if win is not None else (qf * 0, qv * False)
        dn = row.day_night
        qc, mc = fl.cos_to_own_mean(qf, qv), fl.cos_to_own_mean(mf, mv)
        qvals[dn].append(qc)
        mvals[dn].append(mc)
        x = qf[qv].astype(np.float64)
        for key in (("all", cell), (dn, cell)):
            s = sums.setdefault(key, [np.zeros(x.shape[1]), 0])
            s[0] += x.sum(axis=0)
            s[1] += len(x)
        rec = {"name": im.name, "day_night": dn, "area": row.area, "cell_m": cell, "n": q.n,
               "q_valid": int(qv.sum()), "q_cos_mean": float(qc.mean()),
               "m_cos_mean": float(mc.mean()) if len(mc) else np.nan,
               "q_mean_norm": fl.unit_mean(qf, qv)[1], "m_mean_norm": fl.unit_mean(mf, mv)[1],
               "q_pre_offset": fl.pre_norm_offset(proj, qv),
               "gt_peak_rank": getattr(im, "gt_peak_rank", np.nan),
               "gt_truth_z": getattr(im, "gt_truth_z", np.nan)}
        if i < args.map_crops:      # the map's own tokens through the same encoder path
            from geoloc.viz.priors import map_patch
            pts = fl.random_valid_points(_rast_stub(g), 1, rng)
            if len(pts):
                crop, _ = map_patch(pm_rgb, pts[0, 0], pts[0, 1], q.n * cell / 2, cell / 14)
                crop = crop[:q.n * 14, :q.n * 14]
                if crop.shape[:2] == (q.n * 14, q.n * 14):
                    mp = g.pca.project(enc(crop[None]))[0]
                    rec["m_pre_offset"] = fl.pre_norm_offset(mp, np.ones((q.n, q.n), bool))
        recs.append(rec)
        if (i + 1) % 25 == 0 or i + 1 == len(frames):
            print(f"  {i + 1}/{len(frames)} frames, {time.perf_counter() - t0:.0f} s", flush=True)
    df = pd.DataFrame(recs)

    # dataset-mean directions and where they live on the map (8 m, the most used level)
    level = float(df.cell_m.mode().iloc[0])
    g = grids[level]
    r = fl.rasters_for_grid(PreparedMap(Path(cfg["paths"]["maps"]) / m, kind="rgb", num_threads=8),
                            load_feature_level(store_for(cfg, m), 8.0), 2.0,
                            cache="outputs/diagnosis/map_rasters_2m.npz")
    map_dir, map_norm = fl.unit_mean(g.features, g.valid)
    k = int(round(level / 8.0))
    tex_cell = fl.block_mean(r.texture_cell, k) if k > 1 else r.texture_cell
    rows, cols = g.valid.shape
    tex_cell, water_cell = tex_cell[:rows, :cols], (fl.block_mean(r.water_cell.astype(float), k) >= 0.5
                                                     if k > 1 else r.water_cell)[:rows, :cols]
    yy, xx = np.mgrid[0:rows, 0:cols]
    cx, cy = r.to_px(g.transform.c + (xx + 0.5) * level, g.transform.f - (yy + 0.5) * level)
    dist_c = r.dist_invalid_m[np.clip(cy.astype(int), 0, r.valid.shape[0] - 1),
                              np.clip(cx.astype(int), 0, r.valid.shape[1] - 1)]
    vv = np.asarray(g.valid)
    masks = {"water": water_cell, "low_texture": tex_cell < np.quantile(tex_cell[vv], 0.10),
             "near_nodata": dist_c < args.near_m}
    summary, dirs = {"level_m": level, "map_mean_norm": map_norm, "frames": len(df)}, {}
    for split in ("all", "day", "night"):
        s = sums.get((split, level))
        if s is None:
            continue
        d = s[0] / s[1]
        qnorm = float(np.linalg.norm(d))
        d = d / qnorm
        dirs[split] = d
        cmap = fl.direction_cos(g.features, g.valid, d)
        dirs[f"cosmap_{split}"] = cmap.astype(np.float16)
        sub = df if split == "all" else df[df.day_night == split]
        summary[split] = {
            "frames": int(len(sub)), "q_cos_mean": float(sub.q_cos_mean.mean()),
            "m_cos_mean": float(sub.m_cos_mean.mean()), "q_mean_norm": float(sub.q_mean_norm.mean()),
            "m_mean_norm": float(sub.m_mean_norm.mean()),
            "q_pre_offset": float(sub.q_pre_offset.mean()),
            "m_pre_offset": float(sub.m_pre_offset.mean()) if "m_pre_offset" in sub else None,
            "dataset_query_mean_norm": qnorm,
            "cos_query_mean_vs_map_mean": float(d @ map_dir),
            "top1pct_cells": fl.top_share(cmap, masks, vv, frac=0.01)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "per_frame.parquet", index=False)
    np.savez_compressed(out / "cos_values.npz",
                        **{f"q_{k_}": np.concatenate(v) for k_, v in qvals.items() if v},
                        **{f"m_{k_}": np.concatenate(v) for k_, v in mvals.items() if v})
    np.savez_compressed(out / "directions.npz", map_mean=map_dir, level_m=level, **dirs)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=lambda v: round(float(v), 4)))
    print(f"wrote {out} in {time.perf_counter() - t0:.0f} s")


def _rast_stub(g):
    """Minimal MapRasters-like view of a feature grid's validity for random_valid_points."""
    from types import SimpleNamespace
    return SimpleNamespace(valid=np.asarray(g.valid), gsd_m=float(g.cell_m), left=float(g.transform.c),
                           top=float(g.transform.f),
                           to_px=lambda e, n: ((np.asarray(e) - g.transform.c) / g.cell_m,
                                               (g.transform.f - np.asarray(n)) / g.cell_m))


if __name__ == "__main__":
    main()
