"""Stripes in the coarse heat map: their period and direction, and where they come from
(geoloc/eval/failure.py line spectra; notebooks/05_failure_diagnosis.ipynb).

Usage:
    uv run python scripts/diagnose_stripes.py                     # 3 frames of the prior run
    CUDA_VISIBLE_DEVICES="" uv run python scripts/diagnose_stripes.py --frames 2   # CPU only

Line spectra (power along x or y, averaged over the other axis; the strength of a line is its
power over the local median, ~1 = noise) of:
  heat     the replayed heat map of a few frames (geoloc.eval.coarse_replay)
  grid     the stored map feature grid at every level (all D dims summed)
  source   the prepared map (gray) at cell / 2 m/px over a central box
and the encoding tiles: stride = features.stride_patches cells, tile = tile_patches cells (one
ViT patch = one cell). A line at the stride in heat and grid but not in the source means the
stripes come from the tiled encoding. Writes outputs/diagnosis/stripes/ (summary.json,
spectra.npz). ~1-2 min on the CPU (each heat replay ~15 s).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from geoloc.eval import datasets as ds
from geoloc.eval import failure as fl
from geoloc.eval.coarse_replay import Replay, load_run, pick_frames
from geoloc.offline.features import available_levels, load_feature_level, store_for
from geoloc.offline.map_store import PreparedMap

RUN = "outputs/benchmark/thermal_rgb_adapt_rot4_prior/thermal_quick"


def lines(f, P, lo=2, hi=200):
    return [{"period": p, "strength": s} for p, s in fl.strongest_lines(f, P, lo, hi, k=3)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--frames", type=int, default=3, help="heat maps replayed (picked frames)")
    ap.add_argument("--box-km", type=float, default=4.0, help="source map box (centre)")
    ap.add_argument("--out", default="outputs/diagnosis/stripes")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    run = load_run(args.run)
    cfg = run.cfg
    m = ds.map_name(cfg, {"site": ""})
    store = store_for(cfg, m)
    fcfg = cfg["features"]
    summary = {"stride_cells": int(fcfg["stride_patches"]), "tile_cells": int(fcfg["tile_patches"]),
               "grid": {}, "source": {}, "heat": {}}
    spectra = {}
    pm = PreparedMap(Path(cfg["paths"]["maps"]) / m, kind="gray", num_threads=8)
    for cell in available_levels(store):
        g = load_feature_level(store, cell)
        F = np.asarray(g.features)
        summary["grid"][f"{cell:g}"] = {}
        for axis, name in ((1, "x"), (0, "y")):
            f, P = fl.grid_spectrum(F, g.valid, axis)
            spectra[f"grid_{cell:g}_{name}"] = np.stack([f, P])
            summary["grid"][f"{cell:g}"][name] = lines(f, P)
        # source: the map image at cell / 2 m/px, central box (periods in cells = px / 2)
        l, t = g.transform.c, g.transform.f
        rows, cols = g.valid.shape
        cx, cy, h = l + cols * cell / 2, t - rows * cell / 2, args.box_km * 500
        w = pm.read((cx - h, cy - h, cx + h, cy + h), gsd_m=cell / 2, resampling="average")
        summary["source"][f"{cell:g}"] = {}
        for axis, name in ((1, "x"), (0, "y")):
            f, P = fl.line_spectrum(w.data[0].astype(float), w.valid, axis)
            spectra[f"source_{cell:g}_{name}"] = np.stack([f * 2, P])          # per cell
            summary["source"][f"{cell:g}"][name] = lines(f * 2, P)
        print(f"  level {cell:g} m done, {time.perf_counter() - t0:.0f} s", flush=True)
    if args.frames:
        rp = Replay(cfg, root=Path("."))
        picks = pick_frames(run.images).drop_duplicates("name").head(args.frames)
        for name, case in zip(picks.name, picks.case):
            fr = rp.frame(name)
            h, ok = fr.res.heat, np.isfinite(fr.res.heat)
            ys, xs = np.nonzero(ok)
            sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
            d = {"case": case, "cell_m": fr.cell_m, "n": fr.q.n}
            for axis, ax_name in ((1, "x"), (0, "y")):
                f, P = fl.line_spectrum(h[sl], ok[sl], axis)
                spectra[f"heat_{case}_{ax_name}"] = np.stack([f, P])
                d[ax_name] = lines(f, P)
            summary["heat"][name] = d
            print(f"  heat {case} done, {time.perf_counter() - t0:.0f} s", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "spectra.npz", **spectra)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    def fmt(ls):
        return ", ".join(f"{x['period']:.1f} ({x['strength']:.1f}x)" for x in ls)
    print(f"encoding: stride {summary['stride_cells']} cells, tile {summary['tile_cells']} cells")
    for src in ("grid", "source"):
        for cell, d in summary[src].items():
            print(f"{src:6s} {cell:>2} m  x: {fmt(d['x'])}   y: {fmt(d['y'])}")
    for name, d in summary["heat"].items():
        print(f"heat   {d['cell_m']:g} m {d['case']:>12}  x: {fmt(d['x'])}   y: {fmt(d['y'])}")
    print(f"wrote {out} in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
