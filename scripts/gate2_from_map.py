#!/usr/bin/env python
"""A map in, gate2.joblib out: synthetic frames rendered over the map -> the P' pipeline on them -> gate2 fitted by the t8k recipe.

    PYTHONPATH=. python scripts/gate2_from_map.py --map d1 --tag d1r --like configs/datasets/ideaforge_d1_ncf_g2.yaml \
        --base-experiment experiments/pprime_d1.yaml --n 1200 [--alt-min 100 --alt-max 600] [--stage all|generate|kit|run|fit]
Stages (each skips when its output exists; --stage runs one):
  generate  scripts/synth_engine.py generate --map MAP --split train --n N (our engine: geoloc/synth, configs/synth/engine.yaml; R7 pseudo-LWIR
            generator + sensor stage; log-uniform AGL in [--alt-min, --alt-max]); shards in <root>/<tag>/shards. GPU (generator).
  kit       scripts/synth_engine.py export-kit --truth camera (labels = the camera position, the organiser / pipeline convention) ->
            <root>/<tag>/kit + configs/datasets/syn_<tag>.yaml (preprocess / models of --like).
  run       the --base-experiment's resolved config on every kit frame through the bench serve loop (runner.serve_frames, shipped deadlines)
            -> <root>/<tag>/per_image.parquet. No bench row, no upload. GPU, ~5 s / frame.
  fit       the recipe of the shipped gate2 (origin/nano-t8k-best-hardened:nano_t8k/gate_synthetic/gate_band_fit.py, variant hgb/bands):
            HistGradientBoosting (depth 3, lr 0.05, 150 iterations, l2 1.0, seed 0) on the shipped gate2's 44 features (E = the base gate's
            expected score), label = the answer earns points (points_if_answered > 0); out-of-fold by GroupKFold(5) over 1 km UTM blocks of
            the truth; thresholds 0.30..0.95 step 0.05: global = argmax of out-of-fold points, per band (0 / 600 / 1000 / 2000 m) = argmax of the
            bootstrap mean (200 resamples) of the band's out-of-fold points (ties: the higher t); the overrides of the rule (v_n_checked >= 1;
            no answer at >= 2000 m with p_pos < 0.2) applied as in the run. Final model fitted on all rows.
            -> <root>/<tag>/gate2.joblib {model, features, t, t_bands} + gate2.json (provenance, counts, out-of-fold table). CPU, seconds.
Differences from the shipped gate2 (docs/analysis/gate2_provenance.md): the shipped one used t8k's pipeline signals (TUNE logs of 4 synthetic
runs on a teammate's machine) and an unrecorded renderer; this one uses our engine and the P' pipeline, so it is a re-implementation of the
recipe, not a byte-for-byte reproduction. Points: bench's official sigma rule (t8k's fit used sqrt(64 + (3 h / 202)^2)).
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

BANDS = [(0, 600), (600, 1000), (1000, 2000), (2000, 1e9)]
THS = np.round(np.arange(0.30, 0.96, 0.05), 2)
HGB = {"max_depth": 3, "learning_rate": 0.05, "max_iter": 150, "l2_regularization": 1.0, "random_state": 0}
SHIPPED = "/home/soumya/INTER_IIT/interiit15.0/data/models_ncf_gates_t8k/gate2.joblib"


# ------------------------------------------------------------------ fit (pure functions, tested in tests/test_gate2_from_map.py)

def rows_of(pi: pd.DataFrame, epsg: int) -> pd.DataFrame:
    """Training rows from a per_image table: frames with a gate decision (finite E); signals without the sig_ prefix, E, p_pos, _alt,
    _pts (points if answered), _blk (1 km UTM block of the truth)."""
    from geoloc.geometry.crs import latlon_to_utm
    d = pi[np.isfinite(pi.E) & pi.has_position.astype(bool)].copy() if "has_position" in pi else pi[np.isfinite(pi.E)].copy()
    sig = d[[c for c in d.columns if c.startswith("sig_")]].rename(columns=lambda c: c[4:])
    e, n, _ = latlon_to_utm(d.lat_true.to_numpy(float), d.lon_true.to_numpy(float), epsg)
    out = sig.assign(E=d.E.to_numpy(), p_pos=d.confidence.to_numpy(), sigma_m=d.sigma_m.to_numpy(), _alt=d.alt.to_numpy(float),
                     _pts=d.points_if_answered.to_numpy(float), _f=d.filename.to_numpy(),
                     _blk=[f"{int(a // 1000)}_{int(b // 1000)}" for a, b in zip(np.asarray(e), np.asarray(n))])
    return out.reset_index(drop=True)


def answers(df: pd.DataFrame, p: np.ndarray, t_of_alt) -> np.ndarray:
    """The gate2 rule with the run's overrides: p >= t(alt), v_n_checked >= 1, not (>= 2000 m and p_pos < 0.2)."""
    t = np.array([t_of_alt(a) for a in df["_alt"]])
    chk = (df["v_n_checked"].fillna(0) >= 1).to_numpy() if "v_n_checked" in df else np.ones(len(df), bool)
    hc = ((df["_alt"] >= 2000) & (df["p_pos"] < 0.2)).to_numpy()
    return (p >= t) & chk & ~hc


def points(df: pd.DataFrame, p: np.ndarray, t_of_alt) -> tuple:
    a = answers(df, p, t_of_alt)
    pts = df["_pts"].to_numpy()
    return float(pts[a].sum()), int(a.sum()), int((pts[a] < 0).sum())


def pick_global(df: pd.DataFrame, p: np.ndarray) -> float:
    return float(max(THS, key=lambda t: (points(df, p, lambda a: t)[0], t)))


def pick_bands(df: pd.DataFrame, p: np.ndarray, seed: int = 0, n_boot: int = 200) -> list:
    rng = np.random.default_rng(seed)
    alt, pts = df["_alt"].to_numpy(), df["_pts"].to_numpy()
    chk = (df["v_n_checked"].fillna(0) >= 1).to_numpy() if "v_n_checked" in df else np.ones(len(df), bool)
    hc = ((df["_alt"] >= 2000) & (df["p_pos"] < 0.2)).to_numpy()
    out = []
    for lo, hi in BANDS:
        idx = np.flatnonzero((alt >= lo) & (alt < hi))
        if len(idx) == 0:
            out.append([float(lo), 0.8])                                   # as gate_band_fit.py: a band without rows gets 0.8
            continue
        curve = np.zeros(len(THS))
        for _ in range(n_boot):
            b = rng.choice(idx, len(idx))
            for k, t in enumerate(THS):
                curve[k] += pts[b][(p[b] >= t) & chk[b] & ~hc[b]].sum()
        out.append([float(lo), float(THS[int(np.argmax(curve / n_boot + 1e-9 * THS))])])
    return out


def band_t(t_bands: list):
    return lambda a: [t for lo, t in t_bands if a >= lo][-1]


def fit(tr: pd.DataFrame, features: list, folds: int = 5) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    X = tr.reindex(columns=features).astype(float)
    y = (tr["_pts"] > 0).astype(int).to_numpy()
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(folds).split(X, y, tr["_blk"].to_numpy()):
        oof[b] = HistGradientBoostingClassifier(**HGB).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
    t = pick_global(tr, oof)
    tb = pick_bands(tr, oof)
    model = HistGradientBoostingClassifier(**HGB).fit(X, y)
    table = []
    for lo, hi in BANDS + [(0, 1e9)]:
        m = ((tr._alt >= lo) & (tr._alt < hi)).to_numpy()
        pg, ng, wg = points(tr[m], oof[m], lambda a: t)
        pb, nb, wb = points(tr[m], oof[m], band_t(tb))
        table.append({"band": f"{lo:.0f}-{min(hi, 9999):.0f}", "rows": int(m.sum()), "pos_rate": float(y[m].mean()) if m.any() else np.nan,
                      "oof_global": [pg, ng, wg], "oof_bands": [pb, nb, wb]})
    return {"model": model, "features": list(features), "t": t, "t_bands": tb, "oof": oof, "table": table}


# ------------------------------------------------------------------ stages

def sh(cmd: list, log: Path) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    with open(log, "a") as f:
        r = subprocess.run([str(c) for c in cmd], cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(REPO)})
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(map(str, cmd))}; see {log}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="a map of configs/synth/engine.yaml (e.g. high, d1)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--like", required=True, help="the real dataset yaml whose preprocess / models the kit uses")
    ap.add_argument("--base-experiment", required=True, type=Path, help="the pipeline settings (e.g. experiments/pprime_d1.yaml)")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--alt-min", type=float)
    ap.add_argument("--alt-max", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--features-from", default=SHIPPED, help="gate2.joblib whose feature list is used (the shipped one)")
    ap.add_argument("--root", type=Path, default=Path("/media/soumya/Windows-SSD/geoloc/gate2_from_map"))
    ap.add_argument("--stage", choices=("all", "generate", "kit", "run", "fit"), default="all")
    ap.add_argument("--split", choices=("train", "all"), default="train",
                    help="engine split to render from: train (default) or all = the whole map (no forced-test blocks / masking)")
    ap.add_argument("--real-stats", choices=("real", "parametric"), help="attitudes + sensor levels (synth_engine generate --real-stats)")
    ap.add_argument("--bands", type=float, nargs="+", metavar="EDGE",
                    help="AGL band edges, e.g. 100 600 1200 2000 2500: --n split equally over the bands (log-uniform inside each); "
                         "overrides --alt-min / --alt-max")
    ap.add_argument("--perturb-heading-deg", type=float, nargs=2, metavar=("LO", "HI"), help="export-kit: reported yaw +-U(LO, HI) deg")
    ap.add_argument("--perturb-alt-frac", type=float, nargs=2, metavar=("LO", "HI"), help="export-kit: reported alt x (1 +- U(LO, HI))")
    a = ap.parse_args(argv)
    py = sys.executable
    base = a.root / a.tag
    base.mkdir(parents=True, exist_ok=True)
    log = base / "stages.log"
    shards, kit, pi_path, name = base / "shards", base / "kit", base / "per_image.parquet", f"syn_{a.tag}"
    todo = ("generate", "kit", "run", "fit") if a.stage == "all" else (a.stage,)
    timing_path = base / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}

    def timed(stage, t0):
        timing[stage] = round(time.monotonic() - t0, 1)
        timing_path.write_text(json.dumps(timing, indent=1))
        print(f"{stage}: {timing[stage]:.1f} s wall", flush=True)

    if "generate" in todo and not list(shards.glob("*.tar")):
        t0 = time.monotonic()
        common = ["--map", a.map, "--split", a.split, "--out", shards, "--seed", a.seed, "--workers", a.workers]
        common += ["--real-stats", a.real_stats] if a.real_stats else []
        if a.bands:
            edges, k = a.bands, len(a.bands) - 1
            per = [a.n // k + (1 if i < a.n % k else 0) for i in range(k)]
            for i in range(k):                                         # disjoint sample indices = disjoint rng streams and shard names
                sh([py, "scripts/synth_engine.py", "generate", "--n", per[i], "--start", sum(per[:i]),
                    "--alt-min", edges[i], "--alt-max", edges[i + 1], *common], log)
        else:
            sh([py, "scripts/synth_engine.py", "generate", "--n", a.n, *common]
               + (["--alt-min", a.alt_min, "--alt-max", a.alt_max] if a.alt_min is not None else []), log)
        timed("generate", t0)
    if "kit" in todo and not (kit / "metadata.csv").exists():
        t0 = time.monotonic()
        cmd = [py, "scripts/synth_engine.py", "export-kit", "--shards", shards, "--out", kit, "--name", name, "--like", a.like, "--truth", "camera"]
        cmd += ["--perturb-heading-deg", *a.perturb_heading_deg] if a.perturb_heading_deg else []
        cmd += ["--perturb-alt-frac", *a.perturb_alt_frac] if a.perturb_alt_frac else []
        cmd += ["--perturb-seed", a.seed] if (a.perturb_heading_deg or a.perturb_alt_frac) else []
        sh(cmd, log)
        timed("kit", t0)
    if "run" in todo and not pi_path.exists():
        t0 = time.monotonic()
        from bench.core import experiment as X
        from bench.core import runner
        from bench.metrics import frames as F
        exp = X.load_experiment(a.base_experiment)
        exp = {**exp, "dataset": name}
        ds = X.load_dataset(name)
        cfg, _ = X.resolve_config(exp)
        header, rows = X.select_frames(ds, "all")
        lf = open(base / "run.log", "a")
        records, results = runner.serve_frames(cfg, ds, header, rows, lambda m: (lf.write(m + "\n"), lf.flush()))
        F.frame_table(rows, records, results, float(ds["truth_candidate_sigma"])).to_parquet(pi_path, index=False)
        timed("run", t0)
    if "fit" in todo:
        t0 = time.monotonic()
        import joblib
        import sklearn

        from bench.core import experiment as X
        from geoloc.serve import gate2 as G2
        pi = pd.read_parquet(pi_path)
        epsg = int(json.loads((Path(X.load_dataset(name)["preprocess"]) / "map/manifest.json").read_text())["epsg"])
        tr = rows_of(pi, epsg)
        feats = G2.load(a.features_from)["features"]
        g = fit(tr, feats)
        out = base / "gate2.joblib"
        joblib.dump({"model": g["model"], "features": g["features"], "t": g["t"], "t_bands": g["t_bands"]}, out)
        info = {"name": f"gate2_{a.tag}", "what": "gate2 re-fitted by the t8k recipe (hgb/bands) on synthetic frames of one map",
                "map": a.map, "tag": a.tag, "n_frames": int(len(pi)), "train_rows": int(len(tr)), "blocks": int(tr._blk.nunique()),
                "alt_range": [float(tr._alt.min()), float(tr._alt.max())], "base_experiment": str(a.base_experiment), "like": a.like,
                "features_from": a.features_from, "model": f"HistGradientBoostingClassifier {HGB}", "t": g["t"], "t_bands": g["t_bands"],
                "out_of_fold": g["table"], "scikit_learn": sklearn.__version__, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                "date": time.strftime("%Y-%m-%d %H:%M"), "truth": "camera position (export-kit --truth camera)"}
        (base / "gate2.json").write_text(json.dumps(info, indent=1))
        print(json.dumps({k: info[k] for k in ("train_rows", "blocks", "t", "t_bands", "out_of_fold", "sha256")}, indent=1))
        timed("fit", t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
