"""MIND vs CFOG as the re-rank descriptor, and the high-altitude NMS radius, offline (docs/analysis/mind_rerank.md).

Port of Vendetta675's nano_t8k study (origin/nano-t8k-best 1c0a69d, docs/LOCAL_T8K_MIND.md) to our runs. Three steps:

  score   (CPU, no encoder) the saved pools of a run re-scored with CFOG and MIND:
      PYTHONPATH=$PWD ../interiit15.0/.venv/bin/python scripts/analysis/mind_rerank.py score --run d975c3 \
          --dataset configs/datasets/ideaforge_high_w8b.yaml --label high
  probe   (GPU) the NMS-radius probe of their pool_probe.py on the frames at >= --above-m:
      PYTHONPATH=$PWD ../interiit15.0/.venv/bin/python scripts/analysis/mind_rerank.py probe --run d975c3 \
          --dataset configs/datasets/ideaforge_high_w8b.yaml --label high
  report  (CPU) tables into the doc:
      PYTHONPATH=$PWD ../interiit15.0/.venv/bin/python scripts/analysis/mind_rerank.py report --doc docs/analysis/mind_rerank.md

score. The run's per_image.parquet keeps each frame's DINOv2 pool (dino_candidates: rank, e, n, score, and the CFOG score the rerank fused)
but not each candidate's DINOv2 rotation, which picks the canvases it is scored with (the nearest polarity-0 canvas +- rot_neighbours,
geoloc.coarse.cfog_rerank.rotation_set). The query canvases are rebuilt without the encoder exactly as build_query makes them (decode as
Locator._locate, normalise_rotations at the prior, apply_polarity, fill_empty), the gray map windows are read as map_cfog reads them, and
for every candidate the best score of EACH polarity-0 canvas is computed, with CFOG (the served functions) and MIND (geoloc.coarse.mind,
radius 1, sigma 1.0). The rotation window of a candidate is then recovered from the run's own CFOG score: the windows j whose CFOG maximum
equals the saved score (|diff| <= TOL). MIND is taken over a recovered window; where several windows match and give different MIND values,
both are kept (mind_lo / mind_hi) and the frame results are given for both (pessimistic: the truth candidates get mind_lo, the others
mind_hi; optimistic the reverse). A candidate with no matching window counts as not reproduced (its MIND range is over all windows).

probe. Per frame at AGL >= above_m (default 1000 m): one coarse correlation, then NMS + pool for each SETTINGS (radius_frac, k) on the
same scores (geoloc.coarse.search.search_from_scores), each pool scored with the served CFOG (candidate_score) and the batched MIND
(mind_scores), with the exact rotations. The current setting must give the run's dino_candidates (checked).

Truth candidate = the bench definition (bench/metrics/frames.py): centre within truth_candidate_sigma (8) x sigma_m of the truth.
top-1 / top-10: the first truth candidate at position 1 / within the first nms.top_k (10, the list verify gets) of the fused order
z_dino + alpha z_desc (z over the frame's pool, geoloc.coarse.cfog_rerank.zscore). alpha: CFOG 2.0 (the runs' value), MIND 3.0 (their
study's value, fixed in advance; not fitted here).
"""

import argparse
import copy
import json
import os
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

TOL = 1e-4
ALPHA = {"cfog": 2.0, "mind": 3.0}
TOP = 10
SETTINGS = [(0.5, 50), (0.35, 60), (0.25, 80), (0.25, 120), (0.15, 160), (0.1, 200)]   # CLEAN_GRID: widened for the clean re-choice (scripts/analysis/nms_choice.py); first entry = default, the rest as before + wider
BANDS = {"high": [0, 600, 1000, 2000, math.inf], "d1": [0, 300, 1000, math.inf]}
OUT = REPO / "outputs/analysis/mind_rerank"


# ---------------------------------------------------------------- common

def run_dir(root: Path, ref: str) -> Path:
    hits = sorted((root / "outputs/runs").glob(f"*{ref}"))
    if len(hits) != 1:
        raise SystemExit(f"run {ref}: {len(hits)} folders match")
    return hits[0]


def load_dataset(path: Path, root: Path) -> dict:
    ds = yaml.safe_load(path.read_text())
    for k in ("dataset", "metadata", "preprocess", "models"):
        ds[k] = (root / ds[k]).resolve()
    return ds


def band_of(alt: float, edges) -> str:
    for a, b in zip(edges[:-1], edges[1:]):
        if a <= alt < b:
            return f"{a:g}–{b:g} m" if math.isfinite(b) else f"{a:g}+ m"
    return "?"


def truth_marks(cands: list, te: float, tn: float, rad: float) -> np.ndarray:
    return np.array([math.hypot(c["e"] - te, c["n"] - tn) <= rad for c in cands], bool)


def windows(n_rot: int, nb: int) -> list:
    """The rotation windows (indices into the polarity-0 canvases) of a candidate whose DINOv2 rotation is canvas j, for every j."""
    return [list(range(max(0, j - nb), min(n_rot, j + nb + 1))) for j in range(n_rot)]


def wmax(v: np.ndarray, w: list) -> float:
    x = v[w]
    return float(np.nanmax(x)) if np.isfinite(x).any() else math.nan


# ---------------------------------------------------------------- score (CPU)

def query_of(pipe, img, meta, cam, cell: float, prior_en, epsg: int):
    """The query canvases build_query makes (without encoding): what cfog_rerank reads from q."""
    from geoloc.coarse.query import (
        MASKED_FILLS,
        apply_polarity,
        canvas_cells,
        fill_empty,
        footprint_size_m,
        normalise_rotations,
        rotation_offsets,
    )
    ccfg = pipe.ccfg
    p = pipe.patch_px
    offsets = rotation_offsets(ccfg["rotation"])
    _, _, diag = footprint_size_m(meta, cam, epsg, prior_en)
    n = canvas_cells(diag, cell)
    canv, vpx = normalise_rotations(img, meta, cam, cell / p, epsg, offsets, n * p, prior_en)
    canv, vpx, offsets, pol = apply_polarity(canv, vpx, offsets, ccfg["query"].get("polarity", "normal"))
    mode = ccfg["query"]["fill"]
    pix = "mean" if mode in MASKED_FILLS else mode
    filled = np.stack([fill_empty(c, v, pix) for c, v in zip(canv, vpx)])
    return SimpleNamespace(n=n, cell_m=cell, canvases=filled, valid_px=vpx, polarity=np.asarray(pol), offsets_deg=np.asarray(offsets, float))


def wait_for_bench(poll_s: float = 30.0) -> None:
    """Pause while a `bench run` is active on this machine (the GPU run gets the CPU to itself)."""
    import subprocess
    said = False
    while subprocess.run(["pgrep", "-f", "--", "-m bench run"], capture_output=True).returncode == 0:
        if not said:
            print(f"{time.strftime('%H:%M:%S')} a bench run is active: paused", flush=True)
            said = True
        time.sleep(poll_s)
    if said:
        print(f"{time.strftime('%H:%M:%S')} resumed", flush=True)


def per_rotation(Q, O, md, mo, device) -> np.ndarray:
    """Best score of each query canvas (rotation) over the shifts with at least half of its valid pixels over valid map (NaN: none)."""
    from geoloc.coarse.cfog import cfog_scores
    if not mo.any():
        return np.full(len(Q), np.nan)
    sc, ct = cfog_scores(Q, O, md, mo, device, backend="fft")
    sc = np.where(ct > 0.5 * O.sum(axis=(1, 2))[:, None, None], sc, -np.inf).reshape(len(Q), -1).max(axis=1)
    return np.where(np.isfinite(sc), sc, np.nan)


def score(args) -> int:
    from geoloc.coarse import cfog_rerank as C
    from geoloc.coarse.cfog import cfog
    from geoloc.coarse.mind import mind_batch
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.serve.locator import Locator

    root = Path(args.root)
    rd = run_dir(root, args.run)
    ds = load_dataset(Path(args.dataset), root)
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    cfg = copy.deepcopy(cfg)
    cfg["coarse"]["query"]["transform_dir"] = str(ds["models"] / "query_transform")       # as geoloc.serve.server.startup
    loc = Locator(cfg, store_dir=ds["preprocess"] / "features", map_dir=ds["preprocess"] / "map", encoder=None, matcher=None, gate=None,
                  log=lambda *a: None)
    pipe = loc.pipe
    s = C.settings(cfg["coarse"])
    d = int(s["fuse_div"])
    dev = args.device
    df = pd.read_parquet(rd / "per_image.parquet")
    meta = pd.read_csv(ds["metadata"], dtype=str).set_index("filename")
    names = [f for f in df.filename if f in meta.index]
    if args.limit:
        names = names[:args.limit]
    out = OUT / f"{args.label}_score.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    have = set(done.filename) if len(done) else set()
    rows, t_start = [], time.time()
    per = df.set_index("filename")
    for k, fn in enumerate(names):
        if fn in have:
            continue
        if args.yield_to_bench:
            wait_for_bench()
        cands = json.loads(per.at[fn, "dino_candidates"] or "[]")
        if not cands or not json.loads(per.at[fn, "cfog_order"] or "[]"):         # no re-rank pool
            continue
        cands = sorted(cands, key=lambda c: int(c["rank"]))
        row = {**meta.loc[fn].to_dict(), "filename": fn}
        m, cam, cell, r, img = frame(loc, ds["dataset"] / "images", row)
        if float(cell) != float(per.at[fn, "cell_m"]):
            raise SystemExit(f"{fn}: level {cell} differs from the run's {per.at[fn, 'cell_m']}")
        pe, pn, _ = latlon_to_utm(r["lat_sc"], r["lon_sc"], epsg=loc.epsg)
        q = query_of(pipe, img, m, cam, float(cell), (float(pe), float(pn)), loc.epsg)
        pol0 = [int(i) for i in np.flatnonzero(q.polarity == 0)]
        pool = [{"e": c["e"], "n": c["n"]} for c in cands]
        mg, mv = C.map_inputs(pipe.cfog_map, pool, q, d, s)
        cq = [C.query_cfog(q, ci, d, s, dev) for ci in pol0]
        CQ, CO = np.stack([a for a, _ in cq]), np.stack([b for _, b in cq])
        MQ, MO = mind_batch(*C.query_inputs(q, pol0, d), 1, 1.0, dev)
        MW, MWo = mind_batch(mg, mv, 1, 1.0, dev)
        for b, c in enumerate(cands):
            cw, cwo = cfog(mg[b], mv[b], s["n_orient"], s["sigma_px"], device=dev)          # = map_cfog of this window
            rc = per_rotation(CQ, CO, cw, cwo, dev)
            rm = per_rotation(MQ, MO, MW[b], MWo[b], dev)
            rows.append({"filename": fn, "rank": int(c["rank"]), "e": c["e"], "n": c["n"], "score": c["score"],
                         "cfog_saved": np.nan if c.get("cfog") is None else float(c["cfog"]),
                         "rot_cfog": rc.tolist(), "rot_mind": rm.tolist()})
        if (k + 1) % 25 == 0:
            print(f"{k + 1}/{len(names)} frames, {time.time() - t_start:.0f} s", flush=True)
            pd.concat([done, pd.DataFrame(rows)]).to_parquet(out)
    pd.concat([done, pd.DataFrame(rows)]).to_parquet(out)
    print(f"wrote {out} ({time.time() - t_start:.0f} s)")
    return 0


# ---------------------------------------------------------------- probe (GPU)

def probe(args) -> int:
    from bench.core import replay
    from geoloc.coarse import cfog_rerank as C
    from geoloc.coarse.query import build_query
    from geoloc.coarse.search import correlate_tiled, search_from_scores, search_window
    from geoloc.coarse.stats import encoder_of, grid_transform
    from geoloc.geometry.crs import latlon_to_utm

    root = Path(args.root)
    rd = run_dir(root, args.run)
    ds = load_dataset(Path(args.dataset), root)
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    loc, paths = replay.start(cfg, ds, log=lambda *a: print(*a, flush=True))
    pipe = loc.pipe
    df = pd.read_parquet(rd / "per_image.parquet").set_index("filename")
    meta = pd.read_csv(ds["metadata"], dtype=str)
    meta = meta[meta.filename.isin(df.index[df.alt >= args.above_m])]
    if args.limit:
        meta = meta.head(args.limit)
    out = OUT / f"{args.label}_probe.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, t_start = [], time.time()
    for k, row in enumerate(meta.to_dict("records")):
        m, cam, cell, r, img = frame(loc, Path(paths.dataset) / "images", row)
        grid = pipe.grids[float(cell)]
        ccfg = pipe.ccfg if float(cell) == float(pipe.ccfg["cell_m"]) else {**pipe.ccfg, "cell_m": float(cell)}
        pe, pn, _ = latlon_to_utm(r["lat_sc"], r["lon_sc"], epsg=grid.epsg)
        prior = (float(pe), float(pn))
        t0 = time.perf_counter()
        q = build_query(img, m, cam, ccfg, grid.pca, pipe.encoder, grid.epsg, prior,
                        grid_transform(grid, ccfg.get("query") or {}, encoder=encoder_of(ccfg)))
        win = search_window(grid, prior, pipe.radius, q.n, ccfg)
        if win is None:
            continue
        ta = time.perf_counter()
        scores, counts = correlate_tiled(win.features, win.valid, q.features, q.valid, None, ccfg["search"]["fp16"],
                                         ccfg["search"].get("max_window_cells"), ccfg["search"].get("backend", "conv"))
        tb = time.perf_counter()
        t_corr = tb - t0
        saved = json.loads(df.at[row["filename"], "dino_candidates"] or "[]")
        for rf, kk in SETTINGS:
            c2 = {**ccfg, "nms": {**ccfg["nms"], "radius_frac": rf}, "cfog": {**ccfg["cfog"], "k": kk}}
            t1 = time.perf_counter()
            res = search_from_scores(scores, counts, win, q, c2, pipe.radius, ta, tb)
            t2 = time.perf_counter()
            pool = res.peaks[:kk]
            s = C.settings(c2)
            d = int(s["fuse_div"])
            qc: dict = {}
            sc = np.full(len(pool), np.nan) if os.environ.get("PROBE_NO_CFOG") else np.array([C.candidate_score(pipe.cfog_map, p, q, s, d, qc) for p in pool])   # P' re-ranks with MIND: PROBE_NO_CFOG=1 skips the CFOG scores (faster)
            t3 = time.perf_counter()
            sm = C.mind_scores(pipe.cfog_map, pool, q, C.settings({**c2, "rerank": {"descriptor": "mind"}}), d)
            t4 = time.perf_counter()
            same = None
            if (rf, kk) == SETTINGS[0]:
                same = [(round(p["e"], 3), round(p["n"], 3)) for p in pool] == [(round(c["e"], 3), round(c["n"], 3)) for c in
                                                                               sorted(saved, key=lambda c: int(c["rank"]))]
            for i, p in enumerate(pool):
                rows.append({"filename": row["filename"], "alt": float(df.at[row["filename"], "alt"]), "radius_frac": rf, "k": kk,
                             "rank": i + 1, "e": p["e"], "n": p["n"], "score": p["score"], "rotation_deg": p["rotation_deg"],
                             "s_cfog": sc[i], "s_mind": sm[i], "reproduces_run": same,
                             "t_coarse_s": t_corr + (t2 - t1), "t_cfog_s": t3 - t2, "t_mind_s": t4 - t3})
        print(f"{k + 1}/{len(meta)} {row['filename']} {time.time() - t_start:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(out)
    print(f"wrote {out} ({time.time() - t_start:.0f} s)")
    return 0


def frame(loc, images: Path, row: dict):
    """(meta, cam, cell, parsed row, decoded coarse image) of one metadata row, as Locator._locate computes them."""
    import cv2

    from geoloc.serve import row as R
    raw = cv2.imread(str(Path(images) / row["filename"]), cv2.IMREAD_UNCHANGED)
    r = R.parse_row(row)
    m = R.meta_series(r, loc.epsg, loc.conventions, loc.cfg["scoring"])
    p_coarse, _, cam = loc.frames(raw, r)
    cell = loc.pipe.cell_for(m, cam)
    return m, cam, cell, r, loc.pipe.decode(p_coarse, m, cam, cell)


# ---------------------------------------------------------------- report (CPU)

def zscore(x):
    from geoloc.coarse.cfog_rerank import zscore as z
    return z(np.asarray(x, float))


def first_truth(order, truth) -> float:
    return next((float(k) for k, i in enumerate(order, 1) if truth[i]), math.nan)


def fused_pos(score, desc, alpha, truth) -> float:
    return first_truth(np.argsort(-(zscore(score) + alpha * zscore(desc)), kind="stable"), truth)


def alone_pos(desc, truth) -> float:
    key = np.where(np.isfinite(desc), -np.asarray(desc, float), np.inf)
    return first_truth(np.argsort(key, kind="stable"), truth)


def recover(g: pd.DataFrame, nb: int) -> dict:
    """Per candidate of one frame: the recovered windows and the MIND range (see the module doc)."""
    rc, rm = np.array(g.rot_cfog.tolist(), float), np.array(g.rot_mind.tolist(), float)
    W = windows(rc.shape[1], nb)
    lo, hi, rep, amb, cf = [], [], [], [], []
    for i, saved in enumerate(g.cfog_saved.to_numpy(float)):
        cw = np.array([wmax(rc[i], w) for w in W])
        mw = np.array([wmax(rm[i], w) for w in W])
        if not np.isfinite(saved):
            match = [j for j in range(len(W)) if not np.isfinite(cw[j])]
        else:
            match = [j for j in range(len(W)) if np.isfinite(cw[j]) and abs(cw[j] - saved) <= TOL]
        rep.append(bool(match))
        use = match or list(range(len(W)))
        vals = mw[use]
        fin = vals[np.isfinite(vals)]
        lo.append(float(fin.min()) if len(fin) else math.nan)
        hi.append(float(fin.max()) if len(fin) else math.nan)
        amb.append(len(fin) > 1 and fin.max() - fin.min() > 1e-9)
        cf.append(float(cw[use[0]]) if np.isfinite(cw[use[0]]) else math.nan)
    return {"mind_lo": np.array(lo), "mind_hi": np.array(hi), "reproduced": np.array(rep), "ambiguous": np.array(amb), "cfog_off": np.array(cf)}


def frame_table(label: str, root: Path, ref: str, ds_yaml: str) -> pd.DataFrame:
    """One row per frame of a scored run: positions of the first truth candidate under each ordering."""
    from geoloc.geometry.crs import latlon_to_utm
    sc = pd.read_parquet(OUT / f"{label}_score.parquet")
    rd = run_dir(root, ref)
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    nb = int(cfg["coarse"]["cfog"]["rot_neighbours"])
    ds = yaml.safe_load((root / ds_yaml).read_text())
    man = json.loads(((root / ds["preprocess"]).resolve() / "map/manifest.json").read_text())
    epsg, ks = int(man["epsg"]), float(ds.get("truth_candidate_sigma", 8))
    per = pd.read_parquet(rd / "per_image.parquet").set_index("filename")
    meta = pd.read_csv(root / ds["metadata"]).set_index("filename")
    out = []
    for fn, g in sc.groupby("filename", sort=False):
        g = g.sort_values("rank")
        te, tn, _ = latlon_to_utm(float(meta.at[fn, "lat_gtruth"]), float(meta.at[fn, "lon_gtruth"]), epsg=epsg)
        truth = truth_marks(g.to_dict("records"), float(te), float(tn), ks * float(per.at[fn, "sigma_m"]))
        rv = recover(g, nb)
        s, cs = g.score.to_numpy(float), g.cfog_saved.to_numpy(float)
        pess = np.where(truth, rv["mind_lo"], rv["mind_hi"])
        opt = np.where(truth, rv["mind_hi"], rv["mind_lo"])
        served = [int(i) - 1 for i in json.loads(per.at[fn, "cfog_order"] or "[]")]
        out.append({"filename": fn, "alt": float(per.at[fn, "alt"]), "n_pool": len(g), "pool": bool(truth.any()),
                    "dino": first_truth(range(len(g)), truth),
                    "cfog": fused_pos(s, cs, ALPHA["cfog"], truth), "served": first_truth(served, truth) if served else math.nan,
                    "mind_pess": fused_pos(s, pess, ALPHA["mind"], truth), "mind_opt": fused_pos(s, opt, ALPHA["mind"], truth),
                    "cfog_alone": alone_pos(cs, truth), "mind_alone_pess": alone_pos(pess, truth), "mind_alone_opt": alone_pos(opt, truth),
                    "n_cand": len(g), "n_reproduced": int(rv["reproduced"].sum()), "n_ambiguous": int(rv["ambiguous"].sum()),
                    "cfog_absdiff_max": float(np.nanmax(np.abs(rv["cfog_off"] - cs))) if np.isfinite(cs).any() else 0.0})
    return pd.DataFrame(out)


def pct(x) -> str:
    x = np.asarray(x, bool)
    return f"{100 * x.mean():.1f} ({int(x.sum())})" if len(x) else "–"


def descriptor_tables(ft: pd.DataFrame, edges) -> tuple[str, str]:
    ft = ft.assign(band=[band_of(a, edges) for a in ft.alt])
    groups = [("all", ft)] + [(b, ft[ft.band == b]) for b in [band_of(a, edges) for a in edges[:-1]]]
    rows, gl = [], []
    for name, g in groups:
        if not len(g):
            continue
        rows.append({"band (AGL)": name, "n": len(g), "truth in pool": pct(g.pool),
                     "top-1 DINOv2": pct(g.dino == 1), "top-1 CFOG a=2": pct(g.cfog == 1),
                     "top-1 MIND a=3 (pess / opt)": f"{pct(g.mind_pess == 1)} / {pct(g.mind_opt == 1)}",
                     "top-10 CFOG": pct(g.cfog <= TOP), "top-10 MIND (pess / opt)": f"{pct(g.mind_pess <= TOP)} / {pct(g.mind_opt <= TOP)}",
                     "alone top-1 CFOG / MIND (pess / opt)": f"{pct(g.cfog_alone == 1)} / {pct(g.mind_alone_pess == 1)} / {pct(g.mind_alone_opt == 1)}"})
        c1, c10 = g.cfog == 1, g.cfog <= TOP
        e = []
        for v in ("mind_pess", "mind_opt"):
            m1, m10 = g[v] == 1, g[v] <= TOP
            e += [f"+{int((m1 & ~c1).sum())} / −{int((c1 & ~m1).sum())}", f"+{int((m10 & ~c10).sum())} / −{int((c10 & ~m10).sum())}"]
        gl.append({"band (AGL)": name, "n": len(g), "top-1 gained / lost (pess)": e[0], "top-10 (pess)": e[1],
                   "top-1 (opt)": e[2], "top-10 (opt)": e[3]})
    return md(pd.DataFrame(rows)), md(pd.DataFrame(gl))


def probe_tables(label: str, root: Path, ref: str, ds_yaml: str) -> str:
    from geoloc.geometry.crs import latlon_to_utm
    pr = pd.read_parquet(OUT / f"{label}_probe.parquet")
    rd = run_dir(root, ref)
    ds = yaml.safe_load((root / ds_yaml).read_text())
    man = json.loads(((root / ds["preprocess"]).resolve() / "map/manifest.json").read_text())
    epsg, ks = int(man["epsg"]), float(ds.get("truth_candidate_sigma", 8))
    per = pd.read_parquet(rd / "per_image.parquet").set_index("filename")
    meta = pd.read_csv(root / ds["metadata"]).set_index("filename")
    rec = {}
    for (fn, rf, k), g in pr.groupby(["filename", "radius_frac", "k"], sort=False):
        g = g.sort_values("rank")
        te, tn, _ = latlon_to_utm(float(meta.at[fn, "lat_gtruth"]), float(meta.at[fn, "lon_gtruth"]), epsg=epsg)
        truth = truth_marks(g.to_dict("records"), float(te), float(tn), ks * float(per.at[fn, "sigma_m"]))
        s = g.score.to_numpy(float)
        rec[(fn, rf, k)] = {"pool": truth.any(), "dino": first_truth(range(len(g)), truth),
                            "cfog": fused_pos(s, g.s_cfog.to_numpy(float), ALPHA["cfog"], truth),
                            "mind": fused_pos(s, g.s_mind.to_numpy(float), ALPHA["mind"], truth),
                            "t_cfog": float(g.t_cfog_s.iloc[0]), "t_mind": float(g.t_mind_s.iloc[0]), "t_coarse": float(g.t_coarse_s.iloc[0]),
                            "same": g.reproduces_run.iloc[0], "alt": float(g.alt.iloc[0])}
    names = sorted({fn for fn, _, _ in rec})
    base = {fn: rec[(fn,) + SETTINGS[0]] for fn in names}
    rows = []
    for rf, k in SETTINGS:
        for desc in ("cfog", "mind"):
            r = [rec[(fn, rf, k)] for fn in names]
            pos = np.array([x[desc] for x in r])
            b1 = np.array([base[fn]["cfog"] == 1 for fn in names])
            b10 = np.array([base[fn]["cfog"] <= TOP for fn in names])
            rows.append({"NMS radius_frac / pool k": f"{rf} / {k}", "descriptor (alpha)": f"{desc} ({ALPHA[desc]:g})", "n": len(r),
                         "truth in pool": pct([x["pool"] for x in r]), "top-1": pct(pos == 1), "top-10": pct(pos <= TOP),
                         "top-1 vs CFOG 0.5/50 (+/−)": f"+{int(((pos == 1) & ~b1).sum())} / −{int((b1 & ~(pos == 1)).sum())}",
                         "top-10 vs CFOG 0.5/50 (+/−)": f"+{int(((pos <= TOP) & ~b10).sum())} / −{int((b10 & ~(pos <= TOP)).sum())}",
                         "median / max re-rank s": f"{np.median([x['t_' + desc] for x in r]):.3f} / {np.max([x['t_' + desc] for x in r]):.3f}"})
    same = [base[fn]["same"] for fn in names]
    note = (f"Reproduction: the current setting's pool equals the run's dino_candidates (e, n, order) in {int(np.sum(same))} of {len(same)} "
            f"frames. Coarse (encode + correlate + NMS) median {np.median([base[fn]['t_coarse'] for fn in names]):.2f} s.")
    return md(pd.DataFrame(rows)) + "\n\n" + note


def md(t: pd.DataFrame) -> str:
    cols = [str(c) for c in t.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(rows)


def put_section(doc: Path, key: str, body: str) -> None:
    a, b = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
    text = doc.read_text() if doc.exists() else ""
    block = f"{a}\n{body}\n{b}"
    text = text[:text.index(a)] + block + text[text.index(b) + len(b):] if (a in text and b in text) else text.rstrip() + "\n\n" + block + "\n"
    doc.write_text(text)


RUNS = {"high": ("d975c3", "configs/datasets/ideaforge_high_w8b.yaml"), "d1": ("ecb016", "configs/datasets/ideaforge_d1.yaml")}


def report(args) -> int:
    root = Path(args.root)
    doc = Path(args.doc)
    for label, (ref, ds) in RUNS.items():
        if not (OUT / f"{label}_score.parquet").exists():
            print(f"{label}: no scores yet")
            continue
        ft = frame_table(label, root, ref, ds)
        ft.to_parquet(OUT / f"{label}_frames.parquet")
        t1, t2 = descriptor_tables(ft, BANDS[label])
        rep = (f"Frames with a pool: {len(ft)}; candidates {int(ft.n_cand.sum())}, CFOG reproduced (a window within {TOL:g} of the "
               f"saved score) {int(ft.n_reproduced.sum())}, MIND ambiguous (matching windows with different MIND values) "
               f"{int(ft.n_ambiguous.sum())}; frames with every candidate reproduced {int((ft.n_reproduced == ft.n_cand).sum())}. "
               f"CFOG fused order = the run's own order (cfog_order) in {int(((ft.cfog == ft.served) | (ft.cfog.isna() & ft.served.isna())).sum())} "
               f"of {len(ft)} frames. Frames where pess and opt differ: top-1 {int(((ft.mind_pess == 1) != (ft.mind_opt == 1)).sum())}, "
               f"top-10 {int(((ft.mind_pess <= TOP) != (ft.mind_opt <= TOP)).sum())}.")
        put_section(doc, f"{label}-descriptor", f"{rep}\n\n{t1}\n\nGained / lost frames, MIND against CFOG (same frames):\n\n{t2}")
        print(label, rep)
    if (OUT / "high_probe.parquet").exists():
        put_section(doc, "high-nms", probe_tables("high", root, *RUNS["high"]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("score", "probe"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--dataset", required=True)
        p.add_argument("--label", required=True)
        p.add_argument("--root", default=str(REPO))
        p.add_argument("--limit", type=int, default=0)
        if name == "score":
            p.add_argument("--device", default="cpu")
            p.add_argument("--yield-to-bench", action="store_true", help="pause while a `bench run` is active")
        else:
            p.add_argument("--above-m", type=float, default=1000.0)
    p = sub.add_parser("report")
    p.add_argument("--root", default=str(REPO))
    p.add_argument("--doc", default=str(REPO / "docs/analysis/mind_rerank.md"))
    a = ap.parse_args(argv)
    return {"score": score, "probe": probe, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
