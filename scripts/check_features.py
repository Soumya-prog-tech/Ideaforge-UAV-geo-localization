"""Checks of an O3 feature grid: tile seams and self-matching.

Usage (after scripts/encode_map.py --site 06):
    uv run python scripts/check_features.py --site 06 --cell 16
    uv run python scripts/check_features.py --site 06 --cell 8 --region-km 1.5

1. Seam test (encodes a sub-region of the map, nothing stored):
   a. stitched: encode the region twice with tile layouts shifted by half a stride, same
      PCA; cosine of the same cells' features. Should be high (> 0.9).
   b. raw tiles: pairs of single tiles overlapping with a shift; cosine of the same cell's
      raw 384-d tokens, binned by how close the cell is to a tile edge. If edges are worse
      than centres, edge down-weighting (Hann) is justified.
2. Self-match: 20 random valid windows of 30 x 30 cells as queries, brute-force cosine search
   over the stored grid:
   a. copy: the window cut from the grid itself (must find itself exactly);
   b. re-encoded: the window's map pixels encoded again as one fresh tile and projected with
      the stored PCA (what a query will go through). Found = top-1 within 1 cell.
Writes outputs/features/check_<site>_<cell>m.csv and prints the tables.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.offline.features import (Dinov2Encoder, cell_valid_fraction, encode_level,
                                     grid_spec, load_feature_level, read_cells,
                                     window_similarity)
from geoloc.offline.map_store import PreparedMap

EDGE_BINS = [0, 1, 2, 4, 7, 10, 100]


def seam_test(pm, enc, fcfg, cell, region_km, rng):
    l, b, r, t = pm.bounds
    cx, cy = (l + r) / 2, (b + t) / 2
    h = region_km * 500
    bounds = (max(l, cx - h), max(b, cy - h), min(r, cx + h), min(t, cy + h))
    S = fcfg["stride_patches"]
    a = encode_level(pm, enc, cell, fcfg, bounds_utm=bounds)
    s = encode_level(pm, enc, cell, fcfg, bounds_utm=bounds, pca=a.pca,
                     origin_offset=(S // 2, S // 2))
    m = a.valid & s.valid
    cos = np.sum(a.features[m].astype(np.float32) * s.features[m].astype(np.float32), -1)
    stitched = {"cells": int(m.sum()), "median": float(np.median(cos)),
                "p05": float(np.percentile(cos, 5)), "min": float(cos.min())}

    # raw single tiles: tile A at (r0, c0), tile B shifted by k cells; compare shared cells
    T, p = fcfg["tile_patches"], enc.patch_px
    grid = a.grid
    rows = []
    for k in (S // 2, S):
        for _ in range(12):
            r0 = int(rng.integers(0, max(1, grid.rows - T - k)))
            c0 = int(rng.integers(0, max(1, grid.cols - T - k)))
            img, vpx = read_cells(pm, grid, r0, c0, T + k, T + k, p, fcfg["resampling"])
            ok = cell_valid_fraction(vpx, p) >= fcfg["min_valid_frac"]
            ta = enc(img[None, :T * p, :T * p])[0]
            tb = enc(img[None, k * p:, k * p:])[0]
            fa, fb = ta[k:, k:], tb[:T - k, :T - k]            # the shared cells
            fa = fa / np.linalg.norm(fa, axis=-1, keepdims=True)
            fb = fb / np.linalg.norm(fb, axis=-1, keepdims=True)
            c = np.sum(fa * fb, -1)
            ii, jj = np.mgrid[k:T, k:T]                          # positions in tile A
            da = np.minimum.reduce([ii, jj, T - 1 - ii, T - 1 - jj])
            db = np.minimum.reduce([ii - k, jj - k, T - 1 - (ii - k), T - 1 - (jj - k)])
            v = ok[k:T, k:T]
            rows.append(pd.DataFrame({"cos": c[v], "edge_dist": np.minimum(da, db)[v],
                                      "shift": k}))
    raw = pd.concat(rows)
    raw["edge_bin"] = pd.cut(raw.edge_dist, EDGE_BINS, right=False)
    by_edge = raw.groupby("edge_bin", observed=True).cos.agg(["count", "median",
                                                              lambda x: x.quantile(0.1)])
    by_edge.columns = ["cells", "median_cos", "p10_cos"]
    return stitched, by_edge, raw


def self_match(pm, enc, fcfg, store, cell, n, size, rng):
    g = load_feature_level(store, cell)
    F = g.features                     # float16 memmap; converted on the GPU
    V = np.asarray(g.valid)
    T, p = fcfg["tile_patches"], enc.patch_px
    grid = grid_spec(pm.bounds, cell)
    assert grid.transform == g.transform, "grid mismatch: re-encode the map"
    out, tries = [], 0
    while len(out) < n and tries < 2000:
        tries += 1
        y = int(rng.integers(0, g.valid.shape[0] - size + 1))
        x = int(rng.integers(0, g.valid.shape[1] - size + 1))
        qv = V[y:y + size, x:x + size]
        if qv.mean() < 0.9:
            continue
        rec = {"row": y, "col": x}
        # (a) copy from the grid; (b) the same map pixels re-encoded as one tile (window centred)
        pad = (T - size) // 2
        img, vpx = read_cells(pm, grid, y - pad, x - pad, T, T, p, fcfg["resampling"])
        tok = enc(img[None])[0][pad:pad + size, pad:pad + size]
        q = g.pca.project(tok)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        copy = np.asarray(F[y:y + size, x:x + size], np.float32)
        for kind, query in (("copy", copy), ("reencoded", q)):
            s = window_similarity(F, query, qv)
            iy, ix = np.unravel_index(int(np.argmax(s)), s.shape)
            far = s.copy()
            far[max(0, iy - 5):iy + 6, max(0, ix - 5):ix + 6] = -np.inf
            rec.update({f"{kind}_err_cells": float(np.hypot(iy - y, ix - x)),
                        f"{kind}_peak": float(s[iy, ix]), f"{kind}_second": float(far.max()),
                        f"{kind}_at_truth": float(s[y, x])})
        out.append(rec)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--site", required=True)
    ap.add_argument("--cell", type=float, default=16)
    ap.add_argument("--region-km", type=float, default=2.0, help="seam-test region size")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--size", type=int, default=30, help="self-match window (cells)")
    ap.add_argument("--store", help="feature store root (default: config paths.map_store)")
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    fcfg = cfg["features"]
    meta = pd.read_parquet(Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet")
    if (meta[meta.site == args.site].split == "test").any() and not args.confirm_test:
        raise SystemExit(f"site {args.site} is in the locked test split (use --confirm-test)")
    store = Path(args.store or cfg["paths"]["map_store"]) / args.site
    pm = PreparedMap(Path(cfg["paths"]["maps"]) / args.site, num_threads=fcfg["read_threads"])
    enc = Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])
    rng = np.random.default_rng(cfg["seed"])

    stitched, by_edge, _ = seam_test(pm, enc, fcfg, args.cell, args.region_km, rng)
    print(f"\n1a. Stitched grids, tile layouts shifted by half a stride ({stitched['cells']} cells): "
          f"cosine median {stitched['median']:.3f}, p05 {stitched['p05']:.3f}, "
          f"min {stitched['min']:.3f}")
    print("\n1b. Raw single-tile tokens of the same cell from two overlapping tiles, by distance "
          "of the cell to the nearest tile edge (cells):")
    print(by_edge.round(3).to_string())

    sm = self_match(pm, enc, fcfg, store, args.cell, args.n, args.size, rng)
    print(f"\n2. Self-match: {len(sm)} windows of {args.size}x{args.size} cells, brute-force "
          "cosine over the whole grid")
    for kind in ("copy", "reencoded"):
        found = (sm[f"{kind}_err_cells"] <= 1).mean()
        print(f"  {kind:9s}: found (top-1 within 1 cell) {found:.0%}, median peak "
              f"{sm[f'{kind}_peak'].median():.3f}, median best elsewhere (>5 cells away) "
              f"{sm[f'{kind}_second'].median():.3f}, worst error "
              f"{sm[f'{kind}_err_cells'].max():.1f} cells")
    out = Path(cfg["paths"]["outputs"]) / "features"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"check_{args.site}_{int(args.cell)}m.csv"
    sm.to_csv(path, index=False)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
