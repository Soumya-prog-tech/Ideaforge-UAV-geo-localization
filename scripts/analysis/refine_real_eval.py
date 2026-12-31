#!/usr/bin/env python
"""Offline: run the pose refiner on the real frames of a bench run, from two starts (the run's first PnP solve, and its final pose after
the precision chain), and score every position against the run's own answers.

    PYTHONPATH=. python scripts/analysis/refine_real_eval.py --run <bench run folder> \
        --ckpt /media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/best.pt \
        [--starts first final] [--dataset configs/datasets/ideaforge_high_ncf_g2.yaml] [--data-root /home/soumya/INTER_IIT/interiit15.0] \
        [--cap-sigma 3] [--limit N] [--out <run>/refine_real_<ckpt>]
    PYTHONPATH=. python scripts/analysis/refine_real_eval.py --run <run> --report-only [--out ...]     # tables from refined_*.parquet

The run must have the pose logging (main since PR #40: sig_v_pnp_rv_*, sig_v_prec_raw_e/n, sig_v_prec_ref_rv_*, sig_v_prec_ref_h,
sig_v_prec_final_e/n). Per frame with a position (has_position) and per start:
1. Start pose (columns pos_src / rot_src / h_src say which was used)
   first   the first solve, before refine / recentre / consensus: position sig_v_prec_raw_e/n (else sig_v_pnp_e/n); rotation and height
           of that PnP solve (sig_v_pnp_rv_*, sig_v_pnp_h_m) when it was accepted (sig_v_pnp_ok 1); otherwise the solve's prior attitude
           (sig_v_pnp_r0_rv_*) and the metadata agl (the first answer is then the anchor answer, not a PnP pose).
   final   the run's answer: position sig_v_prec_final_e/n (else sig_v_prec_ref_e/n, else the run's lat / lon); rotation and height of the
           first solve after PnP refine (sig_v_prec_ref_rv_*, sig_v_prec_ref_h; else sig_v_pnp_*, else the metadata agl).
2. Frame: exactly the training normalisation (geoloc.refine.dataset): geoloc.io.frame_prep.prepare_frame(raw, K, dist, K_new,
   serve.stretch_percentiles, "clahe", serve.clahe) / 255 with the run's camera model (geoloc.serve.row.scale_focal by the run's
   serve.camera_f_scale, then lens_model: the K the run's PnP solved with).
3. Reference: the serve map (preprocess/map, verify.map_kind gray) read as the converter cut training patches (geoloc.refine.convert):
   a 640 x 640 north-up patch, resampling average, centred on the footprint centre of the START pose (raw border rays, z = 0), at the
   converter's GSD rule for that footprint (convert.patch_spec with the run's K_new f: footprint + 5 sigma + h tan 2 deg, margin 10 %,
   at least max(0.56 m, 0.8 x nadir GSD)); the pipeline's tile contrast (verify.contrast_enhance with the run's verify cfg); warped into
   the start pose's view with the ground model of the pipeline: flat, z = 0 at the take-off datum (geoloc.verify.pnp; the run's geometry
   has no dem height); 500 geo-anchors lifted to z = 0 (prior_view.lift_anchors, seed 0).
4. Refiner: the checkpoint's network and solver, the hypothesis grid around the start (solver grid: +-2 sigma x +-8 deg, 225 seeds, best 32
   kept after level 2), lm.refine; the answer = the lowest final cost. sigma = the frame's official sigma (per_image sigma_m).
5. Keep or fall back to the start position (status): refined | cost_worse (final cost > the start pose's cost at level 0) |
   move_cap (horizontal move > cap_sigma x sigma, default 3) | failed (non-finite cost: no hypothesis with enough visible anchors) |
   no_reference (a corner ray misses the ground, or the map window is empty) | no_pose (no logged pose for that start).
Report (report.md, positions.csv, pairs.csv; printed), over frames with a position, per altitude band (100-600, 600-1200, 1200-2000, 2000+,
all; metadata alt). Positions: first (first solve), chain (the run's answer), ref_first / ref_final (the refiner's output from each start;
the start position on a fallback), best_first / best_final (per-frame oracle: the better of the start and the refined position, using
the truth: an upper bound, not a method). Per position: within 1 sigma %, perfect-gate points (sum of max(points if answered, 0)), the
run's own gate points (its answered frames) and its wrong answers, mean and SD of the E / N offset from the truth. Per pair (from -> to:
first -> chain = the precision chain, first -> ref_first, chain -> ref_final = the refiner on top of the chain, chain -> ref_first = the
refiner instead of the chain): frames improved / worsened (error / sigma down / up) and their perfect-gate point change, the mean move
to - from (E, N; = the change in the mean offset, independent of the truth) over all frames and over refined frames, fallbacks by status,
time per frame. The truth is used only to score.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from geoloc.refine import stage as RS  # noqa: E402
from geoloc.refine import train as T  # noqa: E402
from geoloc.refine.convert import ConvertConfig  # noqa: E402
from geoloc.refine.stage import decide, heading_deg, load_model, refine_frame  # noqa: E402,F401 - shared with the pipeline stage

DEFAULT_DATA_ROOT = Path("/home/soumya/INTER_IIT/interiit15.0")
STARTS = ("first", "final")
STATUSES = ("refined", "cost_worse", "move_cap", "failed", "no_reference", "no_pose")
POSITIONS = ("first", "chain", "ref_first", "ref_final", "best_first", "best_final")
PAIRS = (("first", "chain"), ("first", "ref_first"), ("chain", "ref_final"), ("chain", "ref_first"))


# ---------------------------------------------------------------- the start poses

def start_pose(r: pd.Series, agl: float, start: str = "final") -> dict | None:
    """Start pose of a per_image row (module doc, step 1): geoloc.refine.stage.start_pose on the sig_ columns."""
    return RS.start_pose(r, agl, start, prefix="sig_")


# ---------------------------------------------------------------- frame and reference

class Inputs:
    """The run's frames, metadata rows, camera model settings and serve map."""

    def __init__(self, run: Path, dataset_yaml: Path, data_root: Path):
        from geoloc.offline.map_store import PreparedMap
        self.cfg = yaml.safe_load((run / "config.yaml").read_text())
        ds = yaml.safe_load(dataset_yaml.read_text())
        self.images = data_root / ds["dataset"] / "images"
        meta = pd.read_csv(data_root / ds["metadata"], dtype={"filename": str})
        self.rows = {r["filename"]: r for r in meta.to_dict("records")}
        self.map = PreparedMap(data_root / ds["preprocess"] / "map", kind=self.cfg["verify"].get("map_kind", "gray"))
        sv = self.cfg["serve"]
        self.f_scale = float(sv.get("camera_f_scale", 1.0))
        self.pct = tuple(sv.get("stretch_percentiles", (1, 99)))
        self.clahe = sv.get("clahe")
        self.vcfg = {"contrast": self.cfg["verify"].get("contrast", "none"), "clahe": self.cfg["verify"].get("clahe")}
        geo = self.cfg.get("geometry") or {}
        if geo.get("height") == "dem_agl":
            raise SystemExit("the run used geometry.height dem_agl; this script implements the flat take-off-datum ground only")

    def frame(self, filename: str) -> tuple:
        """(prepared frame float32 (h, w) in [0, 1], K, dist, K_new) as in training (module doc, step 2)."""
        from geoloc.io.frame_prep import prepare_frame
        from geoloc.serve import row as R
        r = R.parse_row({k: ("" if (isinstance(v, float) and np.isnan(v)) else v) for k, v in self.rows[filename].items()})
        rs = R.scale_focal(r, self.f_scale)
        raw = cv2.imread(str(self.images / filename), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(self.images / filename)
        raw = raw.astype(np.float32)
        h, w = raw.shape[:2]
        K, dist, K_new = R.lens_model(rs, w, h)
        fr = prepare_frame(raw, K, dist, K_new, self.pct, "clahe", self.clahe).astype(np.float32) / 255.0
        return fr, K, dist, K_new

    def patch(self, R_cw, e, n, h, sigma, K, dist, K_new, w, hgt, cc: ConvertConfig = ConvertConfig()) -> dict | None:
        """The 640 x 640 reference patch around the start pose's footprint (module doc, step 3; geoloc.refine.stage.reference_patch)."""
        return RS.reference_patch(self.map, self.vcfg, R_cw, e, n, h, sigma, K, dist, K_new, w, hgt, cc)


# ---------------------------------------------------------------- the refiner on one frame

def one_start(inp: Inputs, model, scfg, amp, device, r: pd.Series, fr, K, dist, K_new, start: str, cap_sigma: float, n_anchors: int,
              erode: int) -> dict:
    """The record of one frame and one start (module doc steps 1, 3-5)."""
    sync = (lambda: torch.cuda.synchronize()) if device.startswith("cuda") else (lambda: None)  # noqa: E731
    t0 = time.perf_counter()
    sigma = float(r.sigma_m)
    rec = {"filename": r.filename, "start": start}
    sp = start_pose(r, float(r.alt), start)
    res = {"status": "no_pose"}
    t_ref = np.nan
    if sp is not None:
        rec.update({"e_in": sp["e"], "n_in": sp["n"], "h_in": sp["h"], "heading_in_deg": heading_deg(sp["R_cw"]),
                    "pos_src": sp["pos_src"], "rot_src": sp["rot_src"], "h_src": sp["h_src"]})
        pt = inp.patch(sp["R_cw"], sp["e"], sp["n"], sp["h"], sigma, K, dist, K_new, fr.shape[1], fr.shape[0])
        if pt is None:
            res = {"status": "no_reference"}
        else:
            rec.update({"patch_gsd_m": pt["gsd"], "patch_coarsened": pt["coarsened"]})
            sync()
            t1 = time.perf_counter()
            res = refine_frame(model, scfg, amp, device, fr, K_new, pt, sp, sigma, n_anchors, erode)
            sync()
            t_ref = time.perf_counter() - t1
            if res["status"] == "ok":
                e1, n1 = pt["centre"][0] + res["C1"][0], pt["centre"][1] + res["C1"][1]
                rec.update({"e_ref": e1, "n_ref": n1, "h_ref": float(res["C1"][2]), "move_m": float(np.hypot(e1 - sp["e"], n1 - sp["n"])),
                            "dheading_deg": float((heading_deg(res["R1_cw"]) - rec["heading_in_deg"] + 180) % 360 - 180),
                            "cost_start": res["cost_start"], "cost_ref": res["cost_ref"], "vis_start": res["vis_start"],
                            "vis_ref": res["vis_ref"], "n_anchors_ok": res["n_anchors_ok"]})
                rec["move_sigma"] = rec["move_m"] / sigma
            elif "cost_start" in res:
                rec.update({"cost_start": res["cost_start"], "vis_start": res["vis_start"]})
    st = decide(res, sigma, cap_sigma)
    rec["status"] = st
    if st == "refined":
        rec["e_out"], rec["n_out"] = rec["e_ref"], rec["n_ref"]
    else:
        rec["e_out"], rec["n_out"] = rec.get("e_in", np.nan), rec.get("n_in", np.nan)
    rec["t_refiner_s"], rec["t_start_s"] = t_ref, time.perf_counter() - t0
    return rec


def run(a) -> tuple[pd.DataFrame, dict]:
    from geoloc.geometry.crs import latlon_to_utm, utm_to_latlon
    pi = pd.read_parquet(a.run / "per_image.parquet")
    inp = Inputs(a.run, a.dataset, a.data_root)
    model, cfg, scfg, n_anchors, erode, epoch = load_model(a.ckpt, a.device)
    amp = bool(cfg["train"].get("amp", True)) and a.device.startswith("cuda")
    epsg = inp.map.epsg
    pi = pi[pi.has_position.astype(bool)].copy()
    e, n, _ = latlon_to_utm(pi.lat.to_numpy(float), pi.lon.to_numpy(float), epsg=epsg)
    pi["E_ans"], pi["N_ans"] = e, n
    if a.limit:
        pi = pi.head(a.limit)
    out = []
    for i, (_, r) in enumerate(pi.iterrows()):
        t0 = time.perf_counter()
        fr, K, dist, K_new = inp.frame(r.filename)
        t_frame = time.perf_counter() - t0
        recs = [one_start(inp, model, scfg, amp, a.device, r, fr, K, dist, K_new, s, a.cap_sigma, n_anchors, erode) for s in a.starts]
        for rec in recs:
            rec["t_total_s"] = t_frame + rec["t_start_s"]                         # frame preparation + that start's patch and refiner
        out += recs
        if (i + 1) % 25 == 0 or i + 1 == len(pi):
            msg = ", ".join(f"{x['start']} {x['status']} {x.get('move_m', np.nan):.1f} m" for x in recs)
            print(f"[{i + 1}/{len(pi)}] {r.filename}: {msg}", flush=True)
    df = pd.DataFrame(out)
    for pre in ("in", "ref", "out"):
        if f"e_{pre}" in df:
            m = (df[f"e_{pre}"].notna() & df[f"n_{pre}"].notna()).to_numpy()
            lat, lon = np.full(len(df), np.nan), np.full(len(df), np.nan)
            if m.any():
                la, lo = utm_to_latlon(df.loc[m, f"e_{pre}"].to_numpy(float), df.loc[m, f"n_{pre}"].to_numpy(float), epsg)
                lat[m], lon[m] = la, lo
            df[f"lat_{pre}"], df[f"lon_{pre}"] = lat, lon
    return df, {"epoch": epoch, "epsg": epsg}


# ---------------------------------------------------------------- report

def positions(pi: pd.DataFrame, df: pd.DataFrame, epsg: int) -> pd.DataFrame:
    """Per frame with a position: lat / lon and E / N of every position of the module doc, the refiner status per start, the scores."""
    from bench.metrics import score as B
    from geoloc.eval.score import geodesic_m
    from geoloc.geometry.crs import latlon_to_utm
    m = pi[pi.has_position.astype(bool)].set_index("filename")
    s = pd.DataFrame(index=m.index)
    s["alt"], s["sigma_m"], s["answered"] = m.alt, m.sigma_m, m.answered.astype(bool)
    ll = {"chain": (m.lat.to_numpy(float), m.lon.to_numpy(float))}
    for st in [x for x in STARTS if (df.start == x).any()]:
        d = df[df.start == st].set_index("filename").reindex(m.index)
        s[f"status_{st}"] = d.status.fillna("not_run")
        s[f"t_total_{st}"], s[f"t_refiner_{st}"] = d.t_total_s, d.t_refiner_s
        start_ll = ll["chain"] if st == "final" else (d.lat_in.to_numpy(float), d.lon_in.to_numpy(float))
        if st == "first":                                                   # a frame without a first-solve pose keeps the run's answer
            s["first_missing"] = ~np.isfinite(start_ll[0])
            start_ll = (np.where(s.first_missing, ll["chain"][0], start_ll[0]), np.where(s.first_missing, ll["chain"][1], start_ll[1]))
            ll["first"] = start_ll
        ll[f"ref_{st}"] = (np.where(d.lat_out.notna(), d.lat_out, start_ll[0]), np.where(d.lon_out.notna(), d.lon_out, start_ll[1]))
    te, tn, _ = latlon_to_utm(m.lat_true.to_numpy(float), m.lon_true.to_numpy(float), epsg=epsg)
    sig = m.sigma_m.to_numpy(float)
    for k, (la, lo) in ll.items():
        e, n, _ = latlon_to_utm(la, lo, epsg=epsg)
        s[f"e_{k}"], s[f"n_{k}"] = e, n
        s[f"err_m_{k}"] = geodesic_m(m.lat_true.to_numpy(float), m.lon_true.to_numpy(float), la, lo)
    for st, start in (("first", "first"), ("final", "chain")):                # oracle: the better of the start and the refined position
        if f"err_m_ref_{st}" not in s:
            continue
        pick = s[f"err_m_ref_{st}"] < s[f"err_m_{start}"]
        for c in ("e", "n", "err_m"):
            s[f"{c}_best_{st}"] = np.where(pick, s[f"{c}_ref_{st}"], s[f"{c}_{start}"])
    for k in present(s):
        pa = B.score(s[f"err_m_{k}"].to_numpy(float), sig, np.ones(len(m), bool))
        po = B.score(s[f"err_m_{k}"].to_numpy(float), sig, s.answered.to_numpy())
        s[f"err_sigma_{k}"], s[f"pts_if_{k}"], s[f"pts_own_{k}"] = pa.err_sigma.to_numpy(float), pa.points.to_numpy(float), po.points.to_numpy(float)
        s[f"de_{k}"], s[f"dn_{k}"] = s[f"e_{k}"] - te, s[f"n_{k}"] - tn
    s["chain_matches_run"] = np.isclose(s.err_m_chain, m.err_m.to_numpy(float), atol=0.05)
    return s


def present(s: pd.DataFrame) -> list:
    """The positions of POSITIONS that the scored table has (a run with one start has fewer)."""
    return [k for k in POSITIONS if f"err_m_{k}" in s]


def _bands(s: pd.DataFrame):
    yield from ((T.band_name(lo, hi), s[(s.alt >= lo) & (s.alt < hi)]) for lo, hi in T.ALT_BANDS)
    yield "all", s


def position_table(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for band, g in _bands(s):
        for k in present(s):
            rows.append({"band": band, "position": k, "n": len(g), "answered": int(g.answered.sum()),
                         "in1s_pct": float(100 * (g[f"err_sigma_{k}"] <= 1).mean()) if len(g) else np.nan,
                         "perfect_gate": float(np.maximum(g[f"pts_if_{k}"], 0).sum()), "own_gate": float(g[f"pts_own_{k}"].sum()),
                         "wrong_own": int((g.answered & (g[f"pts_own_{k}"] < 0)).sum()),
                         "de_mean": float(g[f"de_{k}"].mean()), "de_sd": float(g[f"de_{k}"].std()),
                         "dn_mean": float(g[f"dn_{k}"].mean()), "dn_sd": float(g[f"dn_{k}"].std())})
    return pd.DataFrame(rows)


def pair_table(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for band, g in _bands(s):
        for a_, b_ in [p for p in PAIRS if set(p) <= set(present(s))]:
            dsig = g[f"err_sigma_{b_}"] - g[f"err_sigma_{a_}"]
            dp = g[f"pts_if_{b_}"] - g[f"pts_if_{a_}"]
            me, mn = g[f"e_{b_}"] - g[f"e_{a_}"], g[f"n_{b_}"] - g[f"n_{a_}"]
            r = {"band": band, "pair": f"{a_} -> {b_}", "n": len(g), "improved": int((dsig < 0).sum()), "improved_pts": float(dp[dsig < 0].sum()),
                 "worsened": int((dsig > 0).sum()), "worsened_pts": float(dp[dsig > 0].sum()), "net_pts": float(dp.sum()),
                 "move_e_mean": float(me.mean()), "move_n_mean": float(mn.mean()), "move_m_med": float(np.hypot(me, mn).median())}
            st = b_.removeprefix("ref_") if b_.startswith("ref_") else None
            if st:
                ref = g[f"status_{st}"] == "refined"
                r.update({"refined_move_e_mean": float(me[ref].mean()), "refined_move_n_mean": float(mn[ref].mean()),
                          "refined_move_e_sd": float(me[ref].std()), "refined_move_n_sd": float(mn[ref].std()),
                          **{f"n_{x}": int((g[f"status_{st}"] == x).sum()) for x in STATUSES},
                          "t_med_s": float(g[f"t_total_{st}"].median()), "t_p95_s": float(g[f"t_total_{st}"].quantile(0.95)),
                          "t_max_s": float(g[f"t_total_{st}"].max()), "t_refiner_med_s": float(g[f"t_refiner_{st}"].median())})
            rows.append(r)
    return pd.DataFrame(rows)


def report_md(pt: pd.DataFrame, pr: pd.DataFrame, title: str) -> str:
    f = lambda v, nd=1: "" if pd.isna(v) else f"{v:.{nd}f}"                                     # noqa: E731
    L = [f"# {title}", "",
         "Frames with a position. first = the first PnP solve; chain = the run's answer (after refine / recentre / consensus); ref_X = the "
         "refiner's output from start X (the start position on a fallback); best_X = per-frame oracle, the better of start X and ref_X "
         "(uses the truth: an upper bound). Perfect gate = sum of max(points if answered, 0); own gate = points of the run's answered frames.",
         "", "## Positions", "",
         "| band | position | n (answered) | within 1σ % | perfect gate | own gate (wrong) | E offset mean ± SD m | N offset mean ± SD m |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in pt.iterrows():
        L.append(f"| {r.band} | {r.position} | {r.n} ({r.answered}) | {f(r.in1s_pct)} | {f(r.perfect_gate, 0)} | {f(r.own_gate, 0)} "
                 f"({r.wrong_own}) | {f(r.de_mean)} ± {f(r.de_sd)} | {f(r.dn_mean)} ± {f(r.dn_sd)} |")
    L += ["", "## Pairs (from -> to)", "",
          "Improved / worsened: error / sigma down / up, with the perfect-gate point change of those frames. Mean move = mean of (to - from) "
          "E / N over all frames of the band (= the change in the mean offset); over refined frames only: mean ± SD.", "",
          "| band | pair | improved (pts) / worsened (pts) / net | mean move E, N m (all) | median move m | refined: mean move E, N ± SD m "
          "| refined / cost_worse / move_cap / failed / no_ref / no_pose | t med / p95 / max s (refiner med) |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in pr.iterrows():
        rf = (f"{f(r.refined_move_e_mean)} ± {f(r.refined_move_e_sd)}, {f(r.refined_move_n_mean)} ± {f(r.refined_move_n_sd)}"
              if "refined_move_e_mean" in r and pd.notna(r.get("n_refined")) else "")
        stc = (f"{int(r.n_refined)} / {int(r.n_cost_worse)} / {int(r.n_move_cap)} / {int(r.n_failed)} / {int(r.n_no_reference)} / "
               f"{int(r.n_no_pose)}" if pd.notna(r.get("n_refined")) else "")
        tm = (f"{f(r.t_med_s, 2)} / {f(r.t_p95_s, 2)} / {f(r.t_max_s, 2)} ({f(r.t_refiner_med_s, 2)})" if pd.notna(r.get("t_med_s")) else "")
        L.append(f"| {r.band} | {r.pair} | {r.improved} ({f(r.improved_pts, 0)}) / {r.worsened} ({f(r.worsened_pts, 0)}) / {f(r.net_pts, 0)} "
                 f"| {f(r.move_e_mean, 2)}, {f(r.move_n_mean, 2)} | {f(r.move_m_med)} | {rf} | {stc} | {tm} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--ckpt", type=Path, default=Path("/media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/best.pt"))
    ap.add_argument("--starts", nargs="+", default=list(STARTS), choices=STARTS)
    ap.add_argument("--dataset", type=Path, default=REPO / "configs/datasets/ideaforge_high_ncf_g2.yaml")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="the folder the dataset file's paths are relative to")
    ap.add_argument("--cap-sigma", type=float, default=3.0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or a.run / f"refine_real_{a.ckpt.parent.name}_{a.ckpt.stem}"
    out.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        df = pd.read_parquet(out / "refined.parquet")
        meta = json.loads((out / "meta.json").read_text())
    else:
        t0 = time.time()
        df, info = run(a)
        meta = {"run": str(a.run), "ckpt": str(a.ckpt), **info, "cap_sigma": a.cap_sigma, "starts": a.starts,
                "n_frames": int(df.filename.nunique()), "wall_s": time.time() - t0, "limit": a.limit}
        df.to_parquet(out / "refined.parquet", index=False)
        (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    pi = pd.read_parquet(a.run / "per_image.parquet")
    if meta.get("limit"):
        pi = pi[pi.filename.isin(set(df.filename))]
    s = positions(pi, df, int(meta["epsg"]))
    s.to_parquet(out / "scored.parquet")
    pt, pr = position_table(s), pair_table(s)
    pt.to_csv(out / "positions.csv", index=False)
    pr.to_csv(out / "pairs.csv", index=False)
    title = (f"Refiner {Path(meta['ckpt']).parent.name}/{Path(meta['ckpt']).name} (epoch {meta['epoch']}) on {Path(meta['run']).name}: "
             f"{meta['n_frames']} frames, starts {', '.join(meta['starts'])}, cap {meta['cap_sigma']} σ, {meta['wall_s'] / 60:.1f} min")
    md = report_md(pt, pr, title)
    if "first_missing" in s and s.first_missing.any():
        md += f"\n{int(s.first_missing.sum())} frames have no first-solve pose; their 'first' position is the run's answer.\n"
    if not s.chain_matches_run.all():
        md += f"\nWARNING: {int((~s.chain_matches_run).sum())} frames whose recomputed answer error differs from per_image err_m by > 5 cm.\n"
    (out / "report.md").write_text(md)
    print(md)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
