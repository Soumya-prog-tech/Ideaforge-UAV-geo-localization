"""T1: cache of the pre-statistics query cells, the area folds, and the reader (docs/experiments T1).

    build_cache(run_dir, out_dir, "thermal_dev_every3")     # scripts/t1_cache.py
    cache = Cache("outputs/t1_cache/dinov2"); feats, valid = cache.frame(i)

What is cached, per frame and per encoder: the query cells exactly as coarse.query.stats receives them,
i.e. the output of geoloc.coarse.query.build_query with stats none: the encoder's tokens -> the map
level's PCA -> L2 -> self-centring (center_cells), for every rotation, with the valid mask; plus the
ground-truth placement and the frame's area. The encode path is the benchmark's: Pipeline.decode and
build_query with the run's own config (fill, rotations, level choice). Only the valid cells are stored
(float16, ~half of the canvas), in one binary file with an index, so the whole set is a memmap:

    cells.bin    float16 (N, 128)    valid cells of all frames and rotations, C order
    valid.bin    uint8                (R, n, n) valid masks, concatenated
    index.parquet                      one row per frame: name, area, site, sub_flight, cell_m, n, R, offsets,
                                       footprint, truth (e, n), GT placement (grid cell of the canvas top-left, gy gx,
                                       and the window cell y x), GT rotation (the best allowed rotation at the GT
                                       placement for these cells) and its score, offsets into the two files.

Folds: leave one area out, the gate's (confidence.cv_group: region_group). fold k = the k-th area in sorted order.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

D_CELLS = 128
AREA_COLUMN = "region_group"


def fold_table(areas) -> dict:
    """{area: fold index}, areas sorted (so the numbering never depends on the frame order)."""
    return {a: k for k, a in enumerate(sorted({str(a) for a in areas}))}


class Cache:
    """Reader of one encoder's cache (see the module doc)."""

    def __init__(self, root):
        self.root = Path(root)
        self.index = pd.read_parquet(self.root / "index.parquet").reset_index(drop=True)
        self.cells = np.memmap(self.root / "cells.bin", np.float16, "r").reshape(-1, D_CELLS)
        self.valid_bin = np.memmap(self.root / "valid.bin", np.uint8, "r")
        self.meta = json.loads((self.root / "meta.json").read_text())

    def __len__(self):
        return len(self.index)

    def frame(self, i: int):
        """(features (R, n, n, 128) float32, 0 at invalid cells; valid (R, n, n) bool)."""
        r = self.index.iloc[i]
        R, n = int(r.R), int(r.n)
        valid = np.asarray(self.valid_bin[r.valid_off:r.valid_off + R * n * n], bool).reshape(R, n, n)
        feats = np.zeros((R, n, n, D_CELLS), np.float32)
        feats[valid] = self.cells[r.cell_off:r.cell_off + r.nvalid]
        return feats, valid

    def gt_canvas(self, i: int):
        """The GT-rotation canvas of frame i: (cells (m, 128) float32 of the valid cells, valid (n, n))."""
        f, v = self.frame(i)
        k = int(self.index.gt_rot.iloc[i])
        return f[k][v[k]], v[k]


def build_cache(run_dir, out_dir, set_name: str = "thermal_dev_every3", limit: int | None = None, device=None,
                root=Path("."), log=print) -> Path:
    """Encode the frames of `set_name` with the config of the finished benchmark run `run_dir` (its coarse
    settings, encoder and map; stats none is forced) and write the cache. Resumable: frames already in
    <out_dir>/index.jsonl are skipped."""
    from geoloc.coarse.query import build_query
    from geoloc.coarse.window import SearchWindow, placement_of_centre, window_cells
    from geoloc.eval import datasets as ds
    from geoloc.eval.benchmark import deep_merge, select_set
    from geoloc.eval.coarse_replay import Replay, load_run
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.pipeline import Pipeline
    from geoloc.eval.t1_common import placement_score, window_at

    run = load_run(run_dir)
    cfg = deep_merge(run.cfg, {"coarse": {"query": {"stats": "none", "center": "self"}}})
    rp = Replay(cfg, root, device)
    probe = Pipeline(cfg, {}, None, rp.encoder, None)
    rows = select_set(rp.meta.reset_index(drop=True), cfg, set_name, ds.sets(cfg)[set_name], ds.extra_flags(cfg))
    if limit and limit < len(rows):
        rows = rows.iloc[np.unique(np.linspace(0, len(rows) - 1, limit).round().astype(int))].reset_index(drop=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jl = out / "index.jsonl"
    prev = [json.loads(ln) for ln in jl.read_text().splitlines()] if jl.exists() else []
    done = {p["name"] for p in prev}
    for fname, size in (("cells.bin", sum(p["nvalid"] for p in prev) * D_CELLS * 2),
                        ("valid.bin", sum(p["R"] * p["n"] * p["n"] for p in prev))):
        if (out / fname).exists():                       # a killed run may have written past its last index line
            with open(out / fname, "r+b") as f:
                f.truncate(size)
    min_ov = float(cfg["coarse"]["window"]["min_map_overlap"])
    log(f"[t1 cache] {len(rows)} frames of {set_name}, {len(done)} already done; encoder {rp.encoder.name}; -> {out}")
    t0, k = time.time(), 0
    with open(out / "cells.bin", "ab") as fc, open(out / "valid.bin", "ab") as fv, open(jl, "a") as fj:
        for _, r in rows.iterrows():
            if r.filename in done:
                continue
            row, cam = rp.meta.loc[r.filename], rp.cams[rp.meta.loc[r.filename]["camera_id"]]
            cell = probe.cell_for(row, cam)
            mname = ds.map_name(cfg, row)
            grid = rp.grid(mname, cell)
            img = probe.decode(rp._abs(ds.image_path(cfg, row)), row, cam, cell)
            pr = rp.priors.loc[r.filename]
            pe, pn, _ = latlon_to_utm(float(pr.prior_lat), float(pr.prior_lon), epsg=grid.epsg)
            ccfg = {**cfg["coarse"], "cell_m": cell}
            q = build_query(img, row, cam, ccfg, grid.pca, rp.encoder, grid.epsg, (float(pe), float(pn)), None)
            n = q.n
            te, tn, _ = latlon_to_utm(float(row["lat"]), float(row["lon"]), epsg=grid.epsg)
            rr, rh, cl, ch = window_cells(grid.transform, *grid.valid.shape, grid.cell_m, (0.0, 0.0), 0.0, n, 0.0,
                                          "whole_map")
            win = SearchWindow(np.zeros((0, 0, 0), np.float16), np.zeros((0, 0), bool), rr, cl, grid.transform,
                               float(grid.cell_m), grid.epsg, (0.0, 0.0), "whole_map")
            yf, xf = placement_of_centre(win, float(te), float(tn), n)
            y, x = int(round(float(yf))), int(round(float(xf)))
            gy, gx = y + rr, x + cl
            m, mv = window_at(grid.features, grid.valid, gy, gx, n)
            score, rot = placement_score(q.features, q.valid, m, mv, min_ov)
            R = len(q.features)
            fc.write(np.ascontiguousarray(q.features[q.valid].astype(np.float16)).tobytes())
            fv.write(np.ascontiguousarray(q.valid.astype(np.uint8)).tobytes())
            rec = {"name": r.filename, "area": str(r[AREA_COLUMN]), "site": str(r.site), "sub_flight": str(r.sub_flight),
                   "day_night": str(r.day_night), "cell_m": float(cell), "n": int(n), "R": int(R),
                   "offsets": [float(v) for v in q.offsets_deg], "foot": [float(v) for v in q.footprint_m],
                   "truth_e": float(te), "truth_n": float(tn), "prior_e": float(pe), "prior_n": float(pn),
                   "gy": int(gy), "gx": int(gx), "y": int(y), "x": int(x), "gt_allowed": bool(rot >= 0),
                   "gt_rot": int(rot) if rot >= 0 else int(R // 2), "gt_score": float(score),
                   "nvalid": int(q.valid.sum()), "epsg": int(grid.epsg), "agl": float(row["agl"])}
            fj.write(json.dumps(rec) + "\n")
            k += 1
            if k % 100 == 0:
                for f in (fc, fv, fj):
                    f.flush()
                log(f"[t1 cache] {k} new frames, {(time.time() - t0) / k:.2f} s/frame")
    recs = [json.loads(ln) for ln in jl.read_text().splitlines()]
    df = pd.DataFrame(recs)
    df["cell_off"] = np.concatenate([[0], np.cumsum(df.nvalid.to_numpy())[:-1]]).astype(np.int64)
    sz = (df.R * df.n * df.n).to_numpy()
    df["valid_off"] = np.concatenate([[0], np.cumsum(sz)[:-1]]).astype(np.int64)
    df["offsets"] = df.offsets.map(json.dumps)
    df["foot"] = df["foot"].map(json.dumps)
    df.to_parquet(out / "index.parquet")
    (out / "meta.json").write_text(json.dumps({
        "run": str(run_dir), "set": set_name, "encoder": rp.encoder.name, "frames": len(df),
        "ckpt": str((cfg["coarse"].get("encoder") or {}).get("query_ckpt")), "dim": D_CELLS,
        "folds": fold_table(df.area), "note": "pre-stats query cells: build_query(stats=none), float16, valid cells only"}, indent=1))
    log(f"[t1 cache] wrote {len(df)} frames, {(out / 'cells.bin').stat().st_size / 1e9:.2f} GB cells")
    return out
