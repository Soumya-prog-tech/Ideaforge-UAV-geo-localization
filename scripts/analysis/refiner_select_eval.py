#!/usr/bin/env python
"""Offline: the verify.refiner stage (geoloc/refine/stage.py: refiner after the precision chain + the inliers selector) on a bench run's
logged chain poses, without re-running coarse or the chain. GPU: the refiner (~0.2 s) and two XoFTR checks per frame.

    PYTHONPATH=. python scripts/analysis/refiner_select_eval.py --run <bench run folder> \
        --ckpt /media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/best.pt \
        [--dataset ideaforge_high_ncf_g2] [--data-root /home/soumya/INTER_IIT/interiit15.0] [--max-agl 600] [--cap-sigma 3] [--limit N]
    PYTHONPATH=. python scripts/analysis/refiner_select_eval.py --run <run> --report-only

The serve path starts as bench.core.replay starts it (the run's config.yaml, the dataset's models / preprocess, the same TensorRT engines).
Per frame with a chain pose (sig_v_prec_final_e/n and sig_v_prec_ref_rv_*), in EVERY band (the max_agl_m gate is applied in the report):
  fine frame and camera as Locator._locate makes them; the chosen candidate rebuilt from the log (sig_v_rank, the coarse rotation
  sig_v_pnp_cand_rotation_deg, sig_v_polarity) and checked again in its kept view (sig_v_render_match 1 -> render match, else canvas) at
  the verify GSD; geoloc.refine.stage.apply with selector inliers from the chain's answer.
Positions scored (report.md, scored.parquet, table.csv; per band 100-600 / 600-1200 / 1200-2000 / 2000+ / all):
  chain           the run's answer
  always          the refiner's position whenever its status is refined (= selector none)
  select          the selector's choice in every band
  gated           the experiment: select below --max-agl, the chain above
  oracle          per frame the better of chain and refined (uses the truth: an upper bound)
Per position: within 1 sigma %, perfect gate (sum of max(points if answered, 0)), own gate (the run's answered frames: the gate does not
read v_rf_*, so its decisions are unchanged) and wrong answers, frames improved / worsened vs chain (error / sigma) with their perfect-gate
point change. Time: the stage's extra seconds per frame (refiner, selector checks, total), median / p95 / max, per band.
The run's own refined positions (refine_real_<ckpt>/refined.parquet, start final) are compared with this stage's (median distance): the
stage uses the pipeline's fine frame and K_new without distortion for the patch footprint, the offline script the raw camera.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from geoloc.eval.renamed_columns import (
    upgrade,  # old runs' column names (docs/RENAMES.md)
)
from geoloc.refine import train as T  # noqa: E402

DEFAULT_DATA_ROOT = Path("/home/soumya/INTER_IIT/interiit15.0")
POSITIONS = ("chain", "always", "select", "gated", "oracle")


def load_dataset(name: str, data_root: Path) -> dict:
    """bench.core.experiment.load_dataset with the paths under data_root (the folder that holds data/, its engines included)."""
    path = Path(name) if name.endswith(".yaml") else REPO / "configs" / "datasets" / f"{name}.yaml"
    ds = yaml.safe_load(path.read_text())
    for k in ("dataset", "metadata", "preprocess", "models", "split_table"):
        if k in ds:
            ds[k] = (data_root / ds[k]).resolve()
    ds["file"] = path
    return ds


def candidate(r: pd.Series) -> SimpleNamespace:
    """The chosen candidate of the run, as much of a CandidateCheck as stage.apply reads (precision.run_chain's base_peak)."""
    return SimpleNamespace(rank=int(r.sig_v_rank), score=float(r.get("sig_v_score", 0.0) or 0.0),
                           rotation_deg=float(r.sig_v_pnp_cand_rotation_deg), polarity="inverted" if r.sig_v_polarity == 1 else "normal")


def chain_signals(r: pd.Series) -> dict:
    """The chain's pose log of a per_image row without the sig_ prefix (what run_chain returned to verify_candidates)."""
    return {k[4:]: v for k, v in r.items() if k.startswith(("sig_v_prec_", "sig_v_pnp_"))}


def run(a) -> pd.DataFrame:
    import cv2

    from bench.core import replay
    from geoloc.refine import stage
    from geoloc.serve import determinism
    from geoloc.serve import row as R
    from geoloc.verify.render_match import check_candidate_render_match
    from geoloc.verify.verify import check_candidate, verify_gsd, verify_margin
    determinism.prepare_environment()
    cfg = yaml.safe_load((a.run / "config.yaml").read_text())
    ds = load_dataset(a.dataset, a.data_root)
    meta = pd.read_csv(ds["metadata"], dtype={"filename": str})
    rows = {r["filename"]: {k: ("" if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()} for r in meta.to_dict("records")}
    pi = upgrade(pd.read_parquet(a.run / "per_image.parquet"))
    pi = pi[pi.has_position.astype(bool) & pi.sig_v_prec_final_e.notna() & pi.sig_v_prec_ref_rv_x.notna()]
    if a.limit:
        pi = pi.head(a.limit)
    loc, paths = replay.start(cfg, ds, log=lambda m: print(m, file=sys.stderr))
    pipe, vcfg = loc.pipe, loc.cfg["verify"]
    vcfg_rf = {**vcfg, "refiner": {"ckpt": str(a.ckpt), "max_agl_m": float("inf"), "cap_sigma": a.cap_sigma, "selector": "inliers",
                                   "start_rot": a.start_rot, "tilt_prior_deg": a.tilt_prior_deg}}
    out = []
    for i, (_, r) in enumerate(pi.iterrows()):
        t0 = time.perf_counter()
        row = rows[r.filename]
        raw = cv2.imread(str(Path(paths.dataset) / "images" / r.filename), cv2.IMREAD_UNCHANGED)
        rr = R.parse_row(row)
        m = R.meta_series(rr, loc.epsg, loc.conventions, loc.cfg["scoring"])
        _, p_fine, cam = loc.frames(raw, rr)
        cell = pipe.cell_for(m, cam)
        fine = pipe.decode(p_fine, m, cam)
        gsd, margin = verify_gsd(float(m.agl), cam, vcfg), verify_margin(cell, vcfg)
        photo = r.sig_v_render_match == 1
        if photo:
            def pass_fn(pk, g):
                return check_candidate_render_match(fine, m, cam, pipe.map, pk, pipe.matcher, vcfg, margin, False, gsd_scale=g / gsd)
        else:
            def pass_fn(pk, g):
                return check_candidate(fine, m, cam, pipe.map, pk, pipe.matcher, vcfg, g, margin, False)
        t_prep = time.perf_counter() - t0
        e0, n0 = float(r.sig_v_prec_final_e), float(r.sig_v_prec_final_n)
        e1, n1, sig = stage.apply(fine, m, cam, pipe.map, e0, n0, chain_signals(r), candidate(r), pass_fn, gsd, vcfg_rf, None)
        rec = {"filename": r.filename, "view": "render_match" if photo else "canvas", "e_chain": e0, "n_chain": n0, "e_sel": e1, "n_sel": n1,
               "t_prep_s": t_prep, **sig}
        out.append(rec)
        if (i + 1) % 25 == 0 or i + 1 == len(pi):
            print(f"[{i + 1}/{len(pi)}] {r.filename}: {sig.get('v_rf_status')} move {sig.get('v_rf_move_m', np.nan):.1f} m, inliers "
                  f"{sig.get('v_rf_inl_chain', np.nan):.0f} / {sig.get('v_rf_inl_ref', np.nan):.0f}, used {sig.get('v_rf_used')}", flush=True)
    df = pd.DataFrame(out)
    df.attrs["epsg"] = int(loc.epsg)
    return df


def scored(pi: pd.DataFrame, df: pd.DataFrame, epsg: int, max_agl: float) -> pd.DataFrame:
    """Per frame: error, error / sigma, points if answered and own-gate points of every position (module doc)."""
    from bench.metrics import score as B
    from geoloc.geometry.crs import latlon_to_utm
    m = pi[pi.has_position.astype(bool)].set_index("filename")
    d = df.set_index("filename").reindex(m.index)
    s = pd.DataFrame(index=m.index)
    s["alt"], s["sigma_m"], s["answered"], s["view"] = m.alt, m.sigma_m, m.answered.astype(bool), d.view
    s["status"] = d.v_rf_status.fillna("not_run")
    for c in ("v_rf_move_m", "v_rf_inl_chain", "v_rf_inl_ref", "v_rf_used", "v_rf_t_s", "v_rf_t_refiner_s", "v_rf_t_select_s", "v_rf_e", "v_rf_n"):
        s[c] = d[c] if c in d else np.nan
    te, tn, _ = latlon_to_utm(m.lat_true.to_numpy(float), m.lon_true.to_numpy(float), epsg=epsg)
    ae, an, _ = latlon_to_utm(m.lat.to_numpy(float), m.lon.to_numpy(float), epsg=epsg)
    refined = (s.status == "refined").to_numpy()
    low = (s.alt < max_agl).to_numpy()
    used = (s.v_rf_used == 1).to_numpy()
    rfe, rfn = s.v_rf_e.to_numpy(float), s.v_rf_n.to_numpy(float)
    pos = {"chain": (ae, an), "always": (np.where(refined, rfe, ae), np.where(refined, rfn, an)),
           "select": (np.where(used, rfe, ae), np.where(used, rfn, an)),
           "gated": (np.where(used & low, rfe, ae), np.where(used & low, rfn, an))}
    err = {k: np.hypot(e - te, n - tn) for k, (e, n) in pos.items()}
    pick = refined & (err["always"] < err["chain"])
    pos["oracle"] = (np.where(pick, rfe, ae), np.where(pick, rfn, an))
    err["oracle"] = np.hypot(pos["oracle"][0] - te, pos["oracle"][1] - tn)
    sig = m.sigma_m.to_numpy(float)
    for k in POSITIONS:
        pa = B.score(err[k], sig, np.ones(len(m), bool))
        po = B.score(err[k], sig, s.answered.to_numpy())
        s[f"err_m_{k}"], s[f"err_sigma_{k}"] = err[k], pa.err_sigma.to_numpy(float)
        s[f"pts_if_{k}"], s[f"pts_own_{k}"] = pa.points.to_numpy(float), po.points.to_numpy(float)
        s[f"de_{k}"], s[f"dn_{k}"] = pos[k][0] - te, pos[k][1] - tn
    s["chain_err_matches_run"] = np.isclose(s.err_m_chain, m.err_m.to_numpy(float), atol=1.0)
    return s


def _bands(s: pd.DataFrame):
    yield from ((T.band_name(lo, hi), s[(s.alt >= lo) & (s.alt < hi)]) for lo, hi in T.ALT_BANDS)
    yield "all", s


def table(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for band, g in _bands(s):
        pg0 = np.maximum(g.pts_if_chain, 0)
        for k in POSITIONS:
            pg = np.maximum(g[f"pts_if_{k}"], 0)
            up, dn = g[f"err_sigma_{k}"] < g.err_sigma_chain - 1e-9, g[f"err_sigma_{k}"] > g.err_sigma_chain + 1e-9
            rows.append({"band": band, "position": k, "n": len(g), "answered": int(g.answered.sum()),
                         "in1s_pct": float(100 * (g[f"err_sigma_{k}"] <= 1).mean()) if len(g) else np.nan,
                         "perfect_gate": float(pg.sum()), "own_gate": float(g[f"pts_own_{k}"].sum()),
                         "wrong_own": int((g.answered & (g[f"pts_own_{k}"] < 0)).sum()),
                         "improved": int(up.sum()), "improved_pts": float((pg - pg0)[up].sum()),
                         "worsened": int(dn.sum()), "worsened_pts": float((pg - pg0)[dn].sum()),
                         "net_vs_chain": float(pg.sum() - pg0.sum()),
                         "de_mean": float(g[f"de_{k}"].mean()), "dn_mean": float(g[f"dn_{k}"].mean())})
    return pd.DataFrame(rows)


def time_table(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for band, g in _bands(s):
        r = {"band": band, "n_ran": int(g.v_rf_t_s.notna().sum()), "n_refined": int((g.status == "refined").sum()),
             "n_used": int((g.v_rf_used == 1).sum())}
        for c in ("v_rf_t_s", "v_rf_t_refiner_s", "v_rf_t_select_s"):
            x = g[c].dropna().to_numpy(float)
            r.update({f"{c}_p50": float(np.median(x)) if len(x) else np.nan, f"{c}_p95": float(np.percentile(x, 95)) if len(x) else np.nan,
                      f"{c}_max": float(x.max()) if len(x) else np.nan})
        r.update({k: int((g.status == k).sum()) for k in ("cost_worse", "move_cap", "failed", "no_reference", "no_pose")})
        rows.append(r)
    return pd.DataFrame(rows)


def report_md(t: pd.DataFrame, tt: pd.DataFrame, title: str, extra: str = "") -> str:
    L = [f"# {title}", "", "Perfect gate = sum of max(points if answered, 0); own gate = the run's answered frames (the gate does not read v_rf_*). "
         "Improved / worsened = error / sigma lower / higher than the chain's, with their perfect-gate point change. "
         "oracle = per frame the better of chain and refined (uses the truth).", "",
         "| band | position | n (answered) | within 1σ % | perfect gate | own gate (wrong) | improved (pts) / worsened (pts) | net vs chain | E, N mean m |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, x in t.iterrows():
        L.append(f"| {x.band} | {x.position} | {x.n} ({x.answered}) | {x.in1s_pct:.1f} | {x.perfect_gate:.0f} | {x.own_gate:.0f} ({x.wrong_own}) | "
                 f"{x.improved} ({x.improved_pts:+.0f}) / {x.worsened} ({x.worsened_pts:+.0f}) | {x.net_vs_chain:+.0f} | {x.de_mean:.1f}, {x.dn_mean:.1f} |")
    L += ["", "Extra time per frame (s; the stage on every band here: the gated experiment pays it below the gate only)", "",
          "| band | ran | refined | used | total p50 / p95 / max | refiner p50 / p95 / max | selector p50 / p95 / max | cost_worse / move_cap / failed / no_ref / no_pose |",
          "|---|---|---|---|---|---|---|---|"]
    for _, x in tt.iterrows():
        f = lambda c: f"{x[c + '_p50']:.2f} / {x[c + '_p95']:.2f} / {x[c + '_max']:.2f}"     # noqa: E731
        L.append(f"| {x.band} | {x.n_ran} | {x.n_refined} | {x.n_used} | {f('v_rf_t_s')} | {f('v_rf_t_refiner_s')} | {f('v_rf_t_select_s')} | "
                 f"{x.cost_worse} / {x.move_cap} / {x.failed} / {x.no_reference} / {x.no_pose} |")
    return "\n".join(L) + "\n" + extra


def compare_offline(df: pd.DataFrame, run: Path, ckpt: Path) -> str:
    """Median distance between this stage's refined positions and the offline script's (start final) on frames both refined."""
    p = run / f"refine_real_{ckpt.parent.name}_{ckpt.stem}" / "refined.parquet"
    if not p.is_file():
        return f"\n(no {p.name} under {p.parent.name}: no comparison with the offline script)\n"
    o = pd.read_parquet(p)
    o = o[(o.start == "final") & (o.status == "refined")].set_index("filename")
    d = df[df.v_rf_status == "refined"].set_index("filename").join(o[["e_ref", "n_ref"]], how="inner")
    if not len(d):
        return "\n(no frame refined by both)\n"
    dist = np.hypot(d.v_rf_e - d.e_ref, d.v_rf_n - d.n_ref)
    st = pd.read_parquet(p).query("start == 'final'").set_index("filename").status
    same = float((df.v_rf_status.to_numpy() == df.filename.map(st).to_numpy()).mean())
    return (f"\nStage vs offline script ({p.parent.name}, start final): {len(d)} frames refined by both, refined-position distance "
            f"median {np.median(dist):.2f} m, p95 {np.percentile(dist, 95):.2f} m, max {dist.max():.2f} m; same status on {100 * same:.1f} % of frames.\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--ckpt", type=Path, default=Path("/media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/best.pt"))
    ap.add_argument("--dataset", default="ideaforge_high_ncf_g2")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--max-agl", type=float, default=600.0, help="the gate of the gated position (verify.refiner.max_agl_m)")
    ap.add_argument("--cap-sigma", type=float, default=3.0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--start-rot", choices=("chain", "meta"), default="chain", help="verify.refiner.start_rot")
    ap.add_argument("--tilt-prior-deg", type=float, default=None, help="verify.refiner.tilt_prior_deg (default: pitch / roll free)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    var = (f"_rot{a.start_rot}" if a.start_rot != "chain" else "") + (f"_tilt{a.tilt_prior_deg:g}" if a.tilt_prior_deg else "")
    out = a.out or a.run / f"refiner_select_{a.ckpt.parent.name}_{a.ckpt.stem}{var}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.report_only:
        df = pd.read_parquet(out / "stage.parquet")
        meta = json.loads((out / "meta.json").read_text())
    else:
        df = run(a)
        meta = {"epsg": df.attrs["epsg"], "ckpt": str(a.ckpt), "minutes": round((time.time() - t0) / 60, 1), "n": len(df)}
        df.to_parquet(out / "stage.parquet")
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
    pi = upgrade(pd.read_parquet(a.run / "per_image.parquet"))
    s = scored(pi, df, meta["epsg"], a.max_agl)
    s.to_parquet(out / "scored.parquet")
    t, tt = table(s), time_table(s)
    t.to_csv(out / "table.csv", index=False)
    tt.to_csv(out / "time.csv", index=False)
    title = (f"verify.refiner stage ({a.ckpt.parent.name}/{a.ckpt.name}, selector inliers, cap {a.cap_sigma} σ, gate < {a.max_agl:.0f} m) on "
             f"{a.run.name}: {meta['n']} frames, {meta['minutes']} min")
    extra = compare_offline(df, a.run, a.ckpt) + f"\nchain error equals the run's err_m on {int(s.chain_err_matches_run.sum())} of {len(s)} frames.\n"
    md = report_md(t, tt, title, extra)
    (out / "report.md").write_text(md)
    print(md)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
