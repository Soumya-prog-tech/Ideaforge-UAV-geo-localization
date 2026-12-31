"""T1 checks for DINOv2: the new-PCA simulation and the PCA inventory (geoloc/eval/t1_pca.py).

    uv run python scripts/t1_checks.py pca-info                    # Check 1a/1b: the PCAs the frames use, matched components
    uv run python scripts/t1_checks.py raw-queries                 # 384-d query tokens of the cached frames  (~5 min, GPU)
    uv run python scripts/t1_checks.py raw-map --cells 8 16        # the map's blended 384-d tokens          (~3 min, GPU, RAM 3 GB)
    uv run python scripts/t1_checks.py newpca --variants m1 coral_frame ridge nce_place   # Check 1c, per held-out area

Everything is written under outputs/t1_checks/. The map store and its PCA files are only read.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.coarse import qtransform as qt
from geoloc.eval import t1_pca as tp
from geoloc.eval.t1 import Cache, fold_table
from geoloc.eval.t1_eval import MAP_SITE, RUNS, Env
from geoloc.eval.t1_variants import build_fns
from geoloc.offline.features import PCA, Dinov2Encoder, load_feature_level, store_for
from geoloc.offline.map_store import PreparedMap

ENCODER = "dinov2"
OUT = tp.ROOT


def stored_pcas(env: Env) -> dict:
    """{cell_m: PCA} of every level of the map store, read from its manifest."""
    d = store_for(env.cfg, MAP_SITE)
    man = json.loads((d / "manifest.json").read_text())
    return {float(l["cell_m"]): PCA.from_dict(l["pca"]) for l in man["levels"]}


def cmd_pca_info(a, env, cache):
    pcas = stored_pcas(env)
    idx = cache.index
    folds = fold_table(idx.area)
    out = {"map": MAP_SITE, "store": str(store_for(env.cfg, MAP_SITE)), "levels": {}}
    for c, p in sorted(pcas.items()):
        out["levels"][f"{c:g}"] = {"n_samples": p.n_samples, "dim": int(p.components.shape[0]),
                                   "var_kept": float(p.explained_variance_ratio.sum()),
                                   "frames": int((idx.cell_m == c).sum())}
    out["frames_by_area_level"] = {f"{ar}|{c:g}": int(n) for (ar, c), n in idx.groupby(["area", "cell_m"]).size().items()}
    out["folds"] = folds
    out["matched"] = {f"{x:g} vs {y:g} m": tp.matched_components(pcas[x], pcas[y]) for x, y in [(8.0, 16.0), (4.0, 8.0), (4.0, 16.0)]}
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / "pca_info.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_raw_queries(a, env, cache):
    t0 = time.time()
    tp.build_raw_queries(RUNS[ENCODER], cache, OUT / "q_raw" / ENCODER, limit=a.limit)
    raw = tp.RawCache(OUT / "q_raw" / ENCODER, cache)
    pcas = stored_pcas(env)
    rng = np.random.default_rng(0)
    pick = rng.choice(raw.frames, min(300, len(raw.frames)), replace=False)
    cos = []
    for i in pick:
        tok, valid = raw.frame(int(i))
        mine = tp.project_canvases(tok, valid, pcas[float(cache.index.iloc[int(i)].cell_m)])
        ref, _ = cache.frame(int(i))
        c = (mine * ref).sum(-1)[valid]
        cos.append(c)
    c = np.concatenate(cos)
    rep = {"frames_checked": int(len(pick)), "cells": int(len(c)), "cos_min": float(c.min()), "cos_p1": float(np.percentile(c, 1)),
           "cos_median": float(np.median(c)), "seconds": time.time() - t0}
    (OUT / "q_raw" / ENCODER / "validation.json").write_text(json.dumps(rep, indent=1))
    print("raw queries vs the cache (projected with the store's own PCA):", rep)


def cmd_raw_map(a, env, cache):
    fcfg = env.cfg["features"]
    pm = PreparedMap(tp.MAP_DIR, "rgb", num_threads=4)
    enc = Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])
    (OUT / "map_raw").mkdir(parents=True, exist_ok=True)
    for c in a.cells:
        g = load_feature_level(store_for(env.cfg, MAP_SITE), c, use_dim=env.ccfg.get("use_dim"))
        raw = tp.encode_raw_level(pm, enc, c, fcfg, np.asarray(g.valid))
        rep = tp.check_raw_level(raw, g)
        np.save(OUT / "map_raw" / f"l{int(c):03d}m_raw.npy", raw)
        (OUT / "map_raw" / f"l{int(c):03d}m_check.json").write_text(json.dumps(rep, indent=1))
        print(f"{c:g} m raw map vs the stored features (stored PCA):", rep)


def cmd_refit_check(a, env, cache):
    """Does the PCA fit used for the simulation reproduce the store's own PCA when given the whole map?"""
    fcfg = env.cfg["features"]
    pm = PreparedMap(tp.MAP_DIR, "rgb", num_threads=4)
    enc = Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])
    stored = stored_pcas(env)
    rep = {}
    for c in a.cells:
        mine = tp.fit_region_pca(pm, enc, fcfg, pm.bounds, c)
        rep[f"{c:g}"] = {**tp.matched_components(stored[c], mine), "var_kept_stored": float(stored[c].explained_variance_ratio.sum()),
                         "var_kept_refit": float(mine.explained_variance_ratio.sum())}
        print(f"{c:g} m whole-map refit vs stored PCA:", rep[f"{c:g}"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "refit_check.json").write_text(json.dumps(rep, indent=1))


def cmd_newpca(a, env, cache):
    fcfg = env.cfg["features"]
    pm = PreparedMap(tp.MAP_DIR, "rgb", num_threads=4)
    enc = Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])
    raw_q = tp.RawCache(OUT / "q_raw" / ENCODER, cache)
    stored = stored_pcas(env)
    folds = fold_table(cache.index.area)
    root = Path(a.transforms)
    res = OUT / "newpca"
    res.mkdir(parents=True, exist_ok=True)
    for area, k in sorted(folds.items(), key=lambda t: t[1]):
        if a.folds and k not in a.folds:
            continue
        dest = res / f"rows_fold{k}_{a.tag}.parquet"
        if dest.exists():
            print(f"[t1 checks] fold {k} ({area}): done, skipped")
            continue
        t0 = time.time()
        frames = np.flatnonzero((cache.index.area == area).to_numpy())
        levels = sorted(set(cache.index.cell_m.iloc[frames]))
        bounds = tp.fold_bounds(cache.index, area, pm.bounds)
        pcas, new_feats, info = {}, {}, {}
        for c in levels:
            pcas[c] = tp.fit_region_pca(pm, enc, fcfg, bounds, c)
            raw = np.load(OUT / "map_raw" / f"l{int(c):03d}m_raw.npy", mmap_mode="r")
            valid = np.asarray(env.level(c).grid.valid)
            new_feats[c] = tp.reproject_map(raw, valid, pcas[c], env.device)
            info[f"{c:g}"] = tp.matched_components(stored[c], pcas[c])
        env_p = tp.EnvPCA(env, new_feats)
        pc = tp.ProjectedCache(raw_q, pcas)
        fns = build_fns(env_p, a.variants, root, folds)
        rows = __import__("geoloc.eval.t1_eval", fromlist=["evaluate"]).evaluate(env_p, pc, fns, frames)
        rows["fold"] = k
        rows.to_parquet(dest)
        (res / f"pca_fold{k}.json").write_text(json.dumps({"area": area, "bounds": bounds, "matched_vs_stored": info,
                                                            "frames": int(len(frames))}, indent=1))
        s = rows.groupby("variant", sort=False).r1.mean().round(3).to_dict()
        print(f"[t1 checks] fold {k} ({area}) {len(frames)} frames, {time.time() - t0:.0f} s: R@1 {s}  PCA vs stored: "
              + ", ".join(f"{c} m median |cos| {v['median_abs_cos']:.2f}" for c, v in info.items()))
        del env_p, new_feats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pca-info", "raw-queries", "raw-map", "refit-check", "newpca"])
    ap.add_argument("--cache", default="outputs/t1_cache")
    ap.add_argument("--transforms", default=str(qt.ROOT))
    ap.add_argument("--cells", nargs="+", type=float, default=[8.0, 16.0])
    ap.add_argument("--variants", nargs="+", default=["none", "m1", "coral_frame", "coral_pool", "ridge", "nce_place"])
    ap.add_argument("--folds", nargs="*", type=int)
    ap.add_argument("--tag", default="v1", help="newpca: rows file tag (a fold with this tag is skipped when it exists)")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cache = Cache(Path(a.cache) / ENCODER)
    env = Env(ENCODER)
    {"pca-info": cmd_pca_info, "raw-queries": cmd_raw_queries, "raw-map": cmd_raw_map, "refit-check": cmd_refit_check, "newpca": cmd_newpca}[a.cmd](a, env, cache)


if __name__ == "__main__":
    main()
