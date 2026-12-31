"""Architecture eval harness on the fixed real held-out frames (geoloc/synth/heldout.py): the d1 test split (123 frames) and the 30 held-out
high-altitude 500 m blocks (140 frames). Shared by all architecture experiments; plug-ins in scripts/eval_arch/plugins.py.

    PY="env PYTHONPATH=$PWD ../interiit15.0/.venv/bin/python"
    $PY scripts/eval_arch/harness.py rerank --plugin mind --set high          # (a) re-rank descriptor on the saved DINOv2 + W pools (CPU ok)
    $PY scripts/eval_arch/harness.py coarse --plugin cfog_cells --set d1      # (b) coarse extractor through the pipeline's coarse_search
    $PY scripts/eval_arch/harness.py coarse --plugin dinov2_w --set high --device cuda --limit 3 --check   # the pipeline itself (GPU)
    $PY scripts/eval_arch/harness.py report [--matcher-run REF ...]           # tables per set and altitude band -> outputs/eval_arch/report.md

Synthetic eval sets (SYN: syn_high, syn_d1): engine samples of val / test blocks exported as kits (scripts/synth_engine.py export-kit,
configs/datasets/syn_eval_*.yaml); their pool is the harness' own `coarse --plugin dinov2_w` (the reference run's pipeline config), then
`rerank` and `report` as for the real sets (no matcher table: no full run on them).

Pools and frames of the real sets come from the reference runs (RUNS: d975c3 high = t8k_w8b, ecb016 d1 = final): their per_image dino_candidates (the 50
DINOv2 + W candidates the re-rank sees, ranked by the DINOv2 score), cfog_order (the shipped CFOG re-rank as run) and verify columns.

Metrics, per set and altitude band (high 0-600 / 600-1000 / 1000-2000 / 2000+ m, d1 0-300 / 300-1000 / 1000+ m; `alt` of the metadata):
  coarse top-1 / top-10   a candidate within the footprint radius of the truth (half the footprint diagonal, geoloc.coarse.query.
                          footprint_size_m at the prior) is ranked 1st / within the first 10; in-pool: anywhere in the 50
  matcher (a run)         verify saw truth (a verified candidate within the bench truth radius), inliers on the truth candidate vs the
                          best wrong one, the chosen candidate's homography reprojection error (sig_v_reproj_px, px), the answered frames'
                          position error vs truth (m, and px = m x f_px / alt), answered / within 1 sigma / wrong
Re-rank protocol (all descriptors alike): the polarity-0 query canvases at every rotation (5) x +-shift_cells, the masked FFT score of
cfog_rerank.best_score at cell_m / fuse_div, fused z(DINOv2) + alpha z(descriptor) over the pool; CFOG as run (cfog_order) uses the DINOv2
rotation +-1 only and is listed for reference.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mind_rerank as MR  # noqa: E402
import plugins as PL  # noqa: E402

RUNS = {"high": ("d975c3", "configs/datasets/ideaforge_high_w8b.yaml"), "d1": ("ecb016", "configs/datasets/ideaforge_d1.yaml")}
OUT = Path(os.environ.get("EVAL_ARCH_OUT", "/media/soumya/Windows-SSD/geoloc/eval_arch"))     # caches + report (root disk is full)
FRACS = (0.25, 0.5, 1.0)
# Synthetic eval sets (geoloc/synth samples of val / test blocks exported as kits: scripts/synth_engine.py export-kit): label -> (reference run
# whose pipeline config is used, dataset yaml, real set whose map / bands it shares). Pools come from `coarse --plugin dinov2_w` on them.
SYN = {"syn_high": ("d975c3", "configs/datasets/syn_eval_high.yaml", "high"), "syn_d1": ("ecb016", "configs/datasets/syn_eval_d1.yaml", "d1")}
SETS = sorted(RUNS) + sorted(SYN)


def base_of(label: str) -> str:
    return SYN[label][2] if label in SYN else label                                                                  # hit radius = frac x footprint radius
TOP = 10


# ---------------------------------------------------------------- frames

def setup(label: str, with_encoder: bool = False):
    """(Locator, run per_image indexed by filename, metadata rows, dataset dict, run config) of a reference run."""
    from geoloc.serve.locator import Locator
    ref, ds_yaml = RUNS[label] if label in RUNS else SYN[label][:2]
    rd = MR.run_dir(REPO, ref)
    ds = MR.load_dataset(REPO / ds_yaml, REPO)
    cfg = copy.deepcopy(yaml.safe_load((rd / "config.yaml").read_text()))
    cfg["coarse"]["query"]["transform_dir"] = str(ds["models"] / "query_transform")
    enc = None
    if with_encoder:
        os.environ.setdefault("TORCH_HOME", str(ds["models"] / "torch"))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from geoloc.offline.features import Dinov2Encoder
        enc = Dinov2Encoder(cfg["features"]["model"], fp16=cfg["features"]["fp16"])
    loc = Locator(cfg, store_dir=ds["preprocess"] / "features", map_dir=ds["preprocess"] / "map", encoder=enc, matcher=None, gate=None,
                  log=lambda *a: None)
    if loc.pipe.cfog_map is None:
        from geoloc.offline.map_store import PreparedMap
        loc.pipe.cfog_map = PreparedMap(ds["preprocess"] / "map", kind="gray")
    per = pd.read_parquet(rd / "per_image.parquet").set_index("filename") if label in RUNS else None      # synthetic: no run
    meta = pd.read_csv(ds["metadata"], dtype=str).set_index("filename")
    return loc, per, meta, ds, cfg


def heldout_names(label: str) -> list:
    """The real held-out frames of a set, or every frame of a synthetic eval kit."""
    if label in SYN:
        ds = MR.load_dataset(REPO / SYN[label][1], REPO)
        return sorted(pd.read_csv(ds["metadata"], usecols=["filename"]).filename)
    from geoloc.synth import heldout
    f = heldout.heldout(REPO)
    return sorted(f[f.set == label].filename)


def frame_inputs(loc, meta, ds, fn):
    """(meta series, camera, cell, prior (E, N), truth (E, N), footprint radius m, decoded image)."""
    from geoloc.coarse.query import footprint_size_m
    from geoloc.geometry.crs import latlon_to_utm
    row = {**meta.loc[fn].to_dict(), "filename": fn}
    m, cam, cell, r, img = MR.frame(loc, ds["dataset"] / "images", row)
    pe, pn, _ = latlon_to_utm(r["lat_sc"], r["lon_sc"], epsg=loc.epsg)
    te, tn, _ = latlon_to_utm(float(row["lat_gtruth"]), float(row["lon_gtruth"]), epsg=loc.epsg)
    prior = (float(pe), float(pn))
    rad = footprint_size_m(m, cam, loc.epsg, prior)[2] / 2.0
    return m, cam, float(cell), prior, (float(te), float(tn)), float(rad), img


def level_ccfg(loc, cell: float) -> dict:
    c = loc.pipe.ccfg
    return c if cell == float(c["cell_m"]) else {**c, "cell_m": cell}


def cached(path: Path) -> tuple:
    d = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return d, (set(d.filename) if len(d) else set())


# ---------------------------------------------------------------- (a) re-rank descriptor

def cmd_rerank(a) -> int:
    from geoloc.coarse import cfog_rerank as C
    plug = PL.load("rerank", a.plugin)
    loc, per, meta, ds, cfg = setup(a.set)
    s = C.settings(cfg["coarse"])
    d = int(s["fuse_div"])
    out = OUT / f"rerank_{plug.name}_{a.set}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    done, have = cached(out)
    pools = None
    if per is None:
        pp = OUT / f"coarse_dinov2_w_{a.set}.parquet"
        if not pp.exists():
            raise SystemExit(f"{pp} missing: run `coarse --plugin dinov2_w --set {a.set} --device cuda` first")
        pools = pd.read_parquet(pp)
    names = heldout_names(a.set)[: a.limit or None]
    rows, t0 = [], time.time()
    for k, fn in enumerate(names):
        if fn in have:
            continue
        if a.yield_to_bench:
            MR.wait_for_bench()
        cands = pool_of(per, pools, fn)
        if not cands:
            continue
        m, cam, cell, prior, truth, rad, img = frame_inputs(loc, meta, ds, fn)
        if per is not None and cell != float(per.at[fn, "cell_m"]):
            raise SystemExit(f"{fn}: level {cell} differs from the run's {per.at[fn, 'cell_m']}")
        q = MR.query_of(loc.pipe, img, m, cam, cell, prior, loc.epsg)
        pol0 = [int(i) for i in np.flatnonzero(q.polarity == 0)]
        qg, qv = C.query_inputs(q, pol0, d)
        Qd, Qo = plug.describe(qg.astype(np.float32), qv, a.device)
        mg, mv = C.map_inputs(loc.pipe.cfog_map, [{"e": c["e"], "n": c["n"]} for c in cands], q, d, s)
        Wd, Wo = plug.describe(mg.astype(np.float32), mv, a.device)
        for b, c in enumerate(cands):
            sc = C.best_score(Qd, Qo, Wd[b], Wo[b], a.device) if Wo[b].any() else math.nan
            rows.append({"filename": fn, "rank": int(c["rank"]), "e": c["e"], "n": c["n"], "score": c["score"], "desc": sc})
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(names)} {time.time() - t0:.0f} s", flush=True)
            pd.concat([done, pd.DataFrame(rows)]).to_parquet(out)
    pd.concat([done, pd.DataFrame(rows)]).to_parquet(out)
    print(f"wrote {out} ({time.time() - t0:.0f} s)")
    return 0


def pool_of(per, pools, fn) -> list:
    """The DINOv2 + W pool of a frame, rank order: the run's saved dino_candidates, or the harness' own coarse_dinov2_w output (synthetic)."""
    if per is not None:
        return sorted(json.loads(per.at[fn, "dino_candidates"] or "[]"), key=lambda c: int(c["rank"]))
    g = pools[pools.filename == fn].sort_values("rank")
    return [{"rank": int(r["rank"]), "e": float(r.e), "n": float(r.n), "score": float(r.score)} for _, r in g.iterrows()]


def cmd_import(a) -> int:
    """Seed the CFOG / MIND re-rank caches from scripts/analysis/mind_rerank.py score output (the same per-rotation scores; max over the 5
    rotations = this harness's protocol) for the held-out frames."""
    src = MR.OUT / f"{a.set}_score.parquet"
    d = pd.read_parquet(src)
    d = d[d.filename.isin(heldout_names(a.set))]
    for name, col in (("cfog", "rot_cfog"), ("mind", "rot_mind")):
        x = d[["filename", "rank", "e", "n", "score"]].copy()
        x["desc"] = [float(np.nanmax(v)) if np.isfinite(np.asarray(v, float)).any() else math.nan for v in d[col]]
        p = OUT / f"rerank_{name}_{a.set}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        x.to_parquet(p)
        print(f"{p}: {x.filename.nunique()} frames, {len(x)} candidates (from {src.name})")
    return 0


# ---------------------------------------------------------------- (b) coarse extractor

def cmd_coarse(a) -> int:
    from geoloc.coarse.search import coarse_search
    plug = PL.load("extractor", a.plugin)
    loc, per, meta, ds, cfg = setup(a.set, with_encoder=isinstance(plug, PL.DinoW))
    out = OUT / f"coarse_{plug.name}_{a.set}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    done, have = cached(out)
    names = heldout_names(a.set)[: a.limit or None]
    rows, t0, checks = [], time.time(), []
    for k, fn in enumerate(names):
        if fn in have and not a.check:
            continue
        if a.yield_to_bench:
            MR.wait_for_bench()
        m, cam, cell, prior, truth, rad, img = frame_inputs(loc, meta, ds, fn)
        ccfg = level_ccfg(loc, cell)
        ctx = PL.FrameContext(loc, img, m, cam, cell, prior, loc.pipe.radius, ccfg)
        t1 = time.perf_counter()
        q = plug.query(ctx)
        win = plug.window(ctx, q.n)
        if win is None:
            continue
        res = coarse_search(win, q, ccfg, loc.pipe.radius, a.device)
        dt = time.perf_counter() - t1
        for p in res.peaks:
            rows.append({"filename": fn, "rank": p["rank"], "e": p["e"], "n": p["n"], "score": p["score"], "rotation_deg": p["rotation_deg"],
                         "polarity": p["polarity"], "seconds": dt})
        if a.check and per is not None:                                   # the pipeline's saved pool of this frame
            saved = sorted(json.loads(per.at[fn, "dino_candidates"] or "[]"), key=lambda c: int(c["rank"]))
            same = sum(1 for p, c in zip(res.peaks, saved) if abs(p["e"] - c["e"]) < 1e-3 and abs(p["n"] - c["n"]) < 1e-3)
            ds_ = max((abs(p["score"] - c["score"]) for p, c in zip(res.peaks, saved)), default=math.nan)
            checks.append((fn, same, len(saved), ds_))
            print(f"check {fn}: {same}/{len(saved)} candidates at the saved positions; max |score diff| {ds_:.2e}", flush=True)
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(names)} {time.time() - t0:.0f} s", flush=True)
    if not a.check:
        pd.concat([done, pd.DataFrame(rows)]).to_parquet(out)
        print(f"wrote {out} ({time.time() - t0:.0f} s)")
    return 0


# ---------------------------------------------------------------- report

def band_groups(d: pd.DataFrame, label: str) -> list:
    """[("all", d), (band, rows) ...] with the bands in altitude order."""
    edges = MR.BANDS[base_of(label)]
    order = [MR.band_of(lo, edges) for lo in edges[:-1]]
    return [("all", d)] + [(b, d[d.band == b]) for b in order if (d.band == b).any()]


def zs(x):
    from geoloc.coarse.cfog_rerank import zscore
    return zscore(np.asarray(x, float))


def first_hit(order_marks: np.ndarray) -> float:
    h = np.flatnonzero(order_marks)
    return float(h[0] + 1) if len(h) else math.inf


def frame_info(label: str) -> pd.DataFrame:
    """Per held-out frame: alt, band, footprint radius, truth E / N (cached: needs the Locator for the camera model)."""
    p = OUT / f"frames_{label}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    loc, per, meta, ds, cfg = setup(label)
    rows = []
    for fn in heldout_names(label):
        m, cam, cell, prior, truth, rad, _ = frame_inputs(loc, meta, ds, fn)
        alt = float(meta.at[fn, "alt"])
        rows.append({"filename": fn, "alt": alt, "band": MR.band_of(alt, MR.BANDS[base_of(label)]), "radius_m": rad, "te": truth[0], "tn": truth[1],
                     "cell_m": cell})
    d = pd.DataFrame(rows)
    p.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(p)
    return d


def ranks_from(cands: pd.DataFrame, fr: pd.DataFrame, key, frac: float = 1.0) -> pd.Series:
    """Rank of the first candidate within frac x the footprint radius, per frame, ordering each frame's candidates by key(df) descending."""
    out = {}
    info = fr.set_index("filename")
    for fn, g in cands.groupby("filename"):
        if fn not in info.index:
            continue
        r = info.loc[fn]
        g = g.assign(_k=key(g)).sort_values(["_k", "rank"], ascending=[False, True])
        marks = np.hypot(g.e.to_numpy() - r.te, g.n.to_numpy() - r.tn) <= frac * r.radius_m
        out[fn] = first_hit(marks)
    return pd.Series(out, dtype=float)


def coarse_table(label: str) -> pd.DataFrame:
    fr = frame_info(label)
    if label in SYN:                                                       # pool = the harness' own pipeline coarse search
        ref = SYN[label][0]
        pool = pd.read_parquet(OUT / f"coarse_dinov2_w_{label}.parquet")[["filename", "rank", "e", "n", "score"]]
        methods = {f"DINOv2+W (pipeline of {ref}, harness pool)": (pool, lambda g: g.score.to_numpy())}
    else:
        ref, _ = RUNS[label]
        per = pd.read_parquet(MR.run_dir(REPO, ref) / "per_image.parquet").set_index("filename")
        rows = []
        for fn in fr.filename:
            for c in json.loads(per.at[fn, "dino_candidates"] or "[]"):
                rows.append({"filename": fn, **{k: c[k] for k in ("rank", "e", "n", "score")}})
        pool = pd.DataFrame(rows)
        methods = {f"DINOv2+W ({ref} pool)": (pool, lambda g: g.score.to_numpy())}
        asrun = {}
        for fn in fr.filename:
            order = json.loads(per.at[fn, "cfog_order"] or "[]")
            if order:
                asrun[fn] = order
        ap = pool[pool.filename.isin(list(asrun))].copy()
        ap["pos"] = [asrun[f].index(int(r)) if int(r) in asrun[f] else 99 for f, r in zip(ap.filename, ap["rank"])]
        methods[f"CFOG as run ({ref})"] = (ap, lambda g: -g.pos.to_numpy())
    for p in sorted(OUT.glob(f"rerank_*_{label}.parquet")):
        name = p.stem[len("rerank_"):-len(f"_{label}")]
        d = pd.read_parquet(p)
        alpha = PL.RERANK[name]().alpha if name in PL.RERANK else 1.0
        d["fused"] = 0.0
        for _, ix in d.groupby("filename").groups.items():                 # as cfog_rerank.fuse: NaN descriptor -> z 0
            d.loc[ix, "fused"] = zs(d.loc[ix, "score"]) + alpha * zs(d.loc[ix, "desc"])
        methods[f"re-rank {name} (alpha {alpha:g}, 5 rot)"] = (d, lambda g: g.fused.to_numpy())
    for p in sorted(OUT.glob(f"coarse_*_{label}.parquet")):
        name = p.stem[len("coarse_"):-len(f"_{label}")]
        if label in SYN and name == "dinov2_w":
            continue                                                       # it is the pool row above
        d = pd.read_parquet(p)
        methods[f"extractor {name}"] = (d, lambda g: -g["rank"].to_numpy())
    out = []
    groups = band_groups(fr, label)
    for meth, (cands, key) in methods.items():
        rks = {f: ranks_from(cands, fr, key, f) for f in FRACS}
        for b, g in groups:
            row = {"set": label, "method": meth, "band": b}
            for f in FRACS:
                r = rks[f].reindex(g.filename)
                n = int(r.notna().sum())
                row["n"] = n
                row.update({f"top1@{f:g}": float((r <= 1).sum() / max(n, 1)), f"top10@{f:g}": float((r <= TOP).sum() / max(n, 1)),
                            f"pool@{f:g}": float(np.isfinite(r).sum() / max(n, 1))})
            out.append(row)
    return pd.DataFrame(out)


def matcher_table(label: str, ref: str) -> pd.DataFrame:
    fr = frame_info(label)
    d = pd.read_parquet(MR.run_dir(REPO, ref) / "per_image.parquet")
    d = d[d.filename.isin(fr.filename)].drop(columns=["band"], errors="ignore").merge(fr[["filename", "band"]], on="filename")
    out = []
    for b, g in band_groups(d, label):
        a = g[g.answered.astype(bool)]
        pos = g[g.has_position.astype(bool)]
        epx = pos.err_m * pos.f_px / pos.alt
        out.append({"set": label, "run": ref, "band": b, "n": len(g), "verify_saw_truth": float(g.verify_saw_truth.astype(float).mean()),
                    "truth_inliers_med": float(g.verify_truth_inliers.median()), "wrong_inliers_med": float(g.verify_best_wrong_inliers.median()),
                    "chosen_reproj_px_med": float(g.sig_v_reproj_px.median()), "n_position": len(pos),
                    "err_m_med": float(pos.err_m.median()), "err_m_p90": float(pos.err_m.quantile(0.9)) if len(pos) else math.nan,
                    "err_px_med": float(epx.median()), "answered": len(a), "within_1sigma": int((a.err_sigma <= 1).sum()),
                    "wrong": int((a.points < 0).sum()), "points": float(g.points.sum())})
    return pd.DataFrame(out)


PCT = {"verify_saw_truth"} | {f"{m}@{f:g}" for m in ("top1", "top10", "pool") for f in FRACS}


def md(t: pd.DataFrame) -> str:
    cols = list(t.columns)

    def fmt(c, v):
        if c in PCT:
            return f"{100 * v:.1f} %"
        return f"{v:.1f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(fmt(c, v) for c, v in zip(cols, r)) + " |" for r in t.itertuples(index=False)])


def cmd_report(a) -> int:
    parts = ["# Architecture eval harness: real held-out frames and synthetic eval blocks\n", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by scripts/eval_arch/harness.py report.\n"]
    labels = ["high", "d1"] + [s for s in sorted(SYN) if (OUT / f"coarse_dinov2_w_{s}.parquet").exists()]
    for label in labels:
        fr = frame_info(label)
        what = "held-out frames" if label in RUNS else f"synthetic samples of val / test blocks ({SYN[label][1]})"
        parts.append(f"\n## {label}: {len(fr)} {what}\n\nCoarse: share of frames with a candidate within f x the footprint radius "
                     f"(f = {', '.join(f'{x:g}' for x in FRACS)}; footprint radius median {fr.radius_m.median():.0f} m, range "
                     f"{fr.radius_m.min():.0f}-{fr.radius_m.max():.0f} m) at rank 1 (top1@f), within the first {TOP} (top10@f), or anywhere in "
                     f"the pool (pool@f).\n")
        ct = coarse_table(label)
        parts.append(md(ct.drop(columns="set")))
        if label in SYN:
            continue                                                       # no full-pipeline run on the synthetic kits (yet)
        refs = [RUNS[label][0]] + [r for r in (a.matcher_run or []) if r != RUNS[label][0]]
        for ref in refs:
            try:
                mt = matcher_table(label, ref)
            except SystemExit:
                continue
            if mt.n.iloc[0]:
                parts.append(f"\n\nMatcher and answers of run {ref} on these frames:\n")
                parts.append(md(mt.drop(columns=["set", "run"])))
    text = "\n".join(parts) + "\n"
    (OUT / "report.md").write_text(text)
    print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rerank", "coarse"):
        p = sub.add_parser(name)
        p.add_argument("--plugin", required=True)
        p.add_argument("--set", choices=SETS, required=True)
        p.add_argument("--device", default="cpu")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--yield-to-bench", action="store_true")
        if name == "coarse":
            p.add_argument("--check", action="store_true", help="compare with the run's saved pool; writes nothing")
    p = sub.add_parser("import")
    p.add_argument("--set", choices=SETS, required=True)
    p = sub.add_parser("report")
    p.add_argument("--matcher-run", nargs="*")
    a = ap.parse_args(argv)
    return {"rerank": cmd_rerank, "coarse": cmd_coarse, "import": cmd_import, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
