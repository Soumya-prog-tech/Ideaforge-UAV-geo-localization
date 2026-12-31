"""Fit the averaged answer gate (docs/GATE_ENS12.md): the mean of N ConfidenceModel fits (gbm + isotonic, the shipped gate's recipe)
over different row orders of the same training rows, saved as a ServeGate-loadable joblib (+ .json, + .rows.csv), then optionally
replayed on bench runs.

    python scripts/fit_gate_ens.py --runs <d1 run> <syn4 shard runs...> <syn3 shard runs...> --out data/gates/gate_final_ens12 \
        [--n 12] [--groups coarse_v0 verify_v0] [--eval <bench run> ...]

Why an average: one fit's score depends on the ORDER of its training rows (the isotonic calibration's folds follow it): 12 orders of the
same rows gave 82.8-84.2 % on the dev runs (std 0.41). The mean of the 12 removes that noise and is the gate that ships.
Training rows: every frame with a verified position in the given runs; label = the official sigma band of that position's error. The runs
must be FIT data (d1, synthetic); never an evaluation set. Member 0 uses the rows in the given order, members 1.. a seeded shuffle (rng 0).
Replay (--eval): answer iff E[points] > 0, exactly the serve rule with decide.gate2 and its overrides off.
"""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from geoloc.confidence.ensemble import EnsembleConfidence
from geoloc.confidence.features import band_points, error_bands, feature_frame
from geoloc.confidence.model import ConfidenceModel
from geoloc.serve.gate import ServeGate

DROP = ["v_time_chosen_s", "allowed_km2", "valid_cells"]


def signals(d: pd.DataFrame) -> pd.DataFrame:
    S = d[[c for c in d.columns if c.startswith("sig_")]].rename(columns=lambda c: c[4:])
    S["sigma_m"] = d.sigma_m.to_numpy()
    return S


def features(S: pd.DataFrame, groups) -> pd.DataFrame:
    X = feature_frame(S, groups)
    return X.drop(columns=[c for c in DROP if c in X.columns])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="bench run folders (per_image.parquet + config.yaml), FIT data only")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--groups", nargs="+", default=["coarse_v0", "verify_v0"])
    ap.add_argument("--eval", nargs="*", default=[], help="bench runs to replay the saved gate on (report only)")
    a = ap.parse_args(argv)

    runs = [Path(r) for r in a.runs]
    scoring = yaml.safe_load(open(runs[0] / "config.yaml"))["scoring"]
    Xs, ys, names = [], [], []
    for r in runs:
        d = pd.read_parquet(r / "per_image.parquet")
        ok = d.has_position.to_numpy(bool)
        Xs.append(features(signals(d), a.groups)[ok])
        ys.append(error_bands(d.err_sigma.to_numpy(float)[ok], scoring))
        names += [f"{r.name}/{f}" for f in d.filename[ok]]
    X, y = pd.concat(Xs, ignore_index=True), np.concatenate(ys)
    ccfg = {**yaml.safe_load(open("configs/default.yaml"))["confidence"], "features": a.groups}
    rng = np.random.default_rng(0)
    members = []
    for k in range(a.n):
        perm = np.arange(len(y)) if k == 0 else rng.permutation(len(y))
        members.append(ConfidenceModel(ccfg, scoring, seed=0).fit(X.iloc[perm].reset_index(drop=True), y[perm]))
        print(f"member {k + 1}/{a.n} fitted", flush=True)
    model = EnsembleConfidence(members)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jl = out.with_suffix(".joblib")
    joblib.dump({"model": model}, jl)
    meta = {"groups": a.groups, "dropped": DROP, "features": model.features, "frames": int(len(y)), "seed": 0, "members": a.n,
            "model": f"mean of {a.n} HistGradientBoostingClassifier fits (row orders: given + {a.n - 1} seeded shuffles, rng 0), each isotonic-calibrated",
            "gbm": ccfg["gbm"], "calibration": ccfg.get("calibration"), "bands": int(model.n_bands),
            "scikit_learn": sklearn.__version__, "numpy": np.__version__, "trained_on": [r.name for r in runs],
            "needs": "geoloc/confidence/ensemble.py importable when loading",
            "joblib_sha256": hashlib.sha256(jl.read_bytes()).hexdigest(),
            "train_matrix_sha256": hashlib.sha256(np.ascontiguousarray(X[model.features].to_numpy(float)).tobytes()).hexdigest()}
    jl.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    pd.Series(names, name="row").to_csv(out.with_suffix(".rows.csv"), index=False)
    print(f"saved {jl} (sha256 {meta['joblib_sha256'][:12]}), {len(y)} rows from {len(runs)} runs")

    g = ServeGate.load(jl)                                       # replay from disk, as serve loads it
    bands = (("<500", 0, 500), ("500-1200", 500, 1200), ("1200-2000", 1200, 2000), (">=2000", 2000, 1e9))
    for r in map(Path, a.eval):
        d = pd.read_parquet(r / "per_image.parquet")
        has, pts, alt = d.has_position.to_numpy(bool), d.points_if_answered.fillna(0).to_numpy(float), d.alt.to_numpy()
        _, _, _, ans = g.decide(signals(d), scoring, {"min_expected_score": 0.0, "group_by": None})
        ans &= has
        pc = lambda m, a_: 100 * np.where(a_, pts, 0)[m].sum() / (10 * max(m.sum(), 1))
        allm = np.ones(len(d), bool)
        print(f"{r.name}: {pc(allm, ans):.1f} % (oracle {pc(allm, has & (pts > 0)):.1f} %), answered {ans.mean():.3f}, wrong {int((ans & (pts < 0)).sum())} | "
              + " ".join(f"{b} {pc((alt >= lo) & (alt < hi), ans):.1f}" for b, lo, hi in bands))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
