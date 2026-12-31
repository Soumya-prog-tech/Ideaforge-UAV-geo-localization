#!/usr/bin/env python
"""Fit the Venn-Abers answer gate (geoloc/confidence/va_gate.py, docs/GATE_VA.md) from bench runs' per_image tables.

    python scripts/gate_va/fit_gate_va.py --train RUN_DIR [RUN_DIR ...] --out DIR [--variants v5 v7] [--lodo] [--no-timing]

RUN_DIR = a bench run folder (outputs/runs/<run_id> or a downloaded bundle: per_image.parquet + config.yaml). Only frames with a position
are training rows; the label is the sigma band of the logged error (bench's err_sigma). No Pokhran frame may be passed here
(CLAUDE.md test-set rule): the shipped files were fitted on synthetic Pokhran-style runs + d1.
--lodo first prints a leave-one-run-out table (points short of a perfect gate on each held-out run, main's logged decisions alongside).
--no-timing drops every wall-clock feature (va_gate.timing_columns: v_time_chosen_s, ...): a gate whose decisions cannot depend on the
hardware's speed. The fitted model scores through its own column list, so serve needs no change.
Writes <out>/gate_<variant>.joblib + .json (sha256, training runs, versions, dropped columns).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from geoloc.confidence.va_gate import VARIANTS, VAGate, build_X, decide, timing_columns  # noqa: E402
from geoloc.eval.score import band_index, band_point_values  # noqa: E402


def load_run(d: Path):
    df = pd.read_parquet(d / "per_image.parquet")
    sc = yaml.safe_load(open(d / "config.yaml"))["scoring"]
    band = band_index(pd.to_numeric(df["err_sigma"], errors="coerce").to_numpy(float), sc)
    return df, sc, band, df["has_position"].to_numpy(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--variants", nargs="+", default=["v5", "v7"], choices=list(VARIANTS))
    ap.add_argument("--lodo", action="store_true")
    ap.add_argument("--no-timing", action="store_true", help="drop every wall-clock feature (va_gate.timing_columns)")
    a = ap.parse_args()
    runs = {d.name: load_run(d) for d in a.train}
    for name, (df, _, _, hp) in runs.items():
        print(f"{name}: {len(df)} frames, {hp.sum()} with a position")
    a.out.mkdir(parents=True, exist_ok=True)
    import sklearn
    for v in a.variants:
        which = VARIANTS[v]
        X = {k: build_X(r[0], which) for k, r in runs.items()}
        dropped = timing_columns(next(iter(X.values()))) if a.no_timing else []
        if dropped:
            X = {k: x.drop(columns=dropped) for k, x in X.items()}
            print(f"  {v}: dropped timing features {dropped}")
        if a.lodo and len(runs) > 1:
            for held, (df, sc, band, hp) in runs.items():
                tr = [k for k in runs if k != held]
                g = VAGate(which).fit(pd.concat([X[k][runs[k][3]] for k in tr], ignore_index=True),
                                      np.concatenate([runs[k][2][runs[k][3]] for k in tr]))
                pts = band_point_values(sc)[band]
                ans = decide(g.score(X[held]), df)
                logged = df["answered"].to_numpy(bool) & hp
                perfect = np.where(hp, np.maximum(pts, 0), 0).sum()
                print(f"  LODO {v} held-out {held}: gap to perfect {perfect - np.where(ans, pts, 0).sum():.0f} "
                      f"(main logged {perfect - np.where(logged, pts, 0).sum():.0f}), wrong {(ans & (band == 4)).sum()}")
        g = VAGate(which).fit(pd.concat([X[k][runs[k][3]] for k in runs], ignore_index=True),
                              np.concatenate([runs[k][2][runs[k][3]] for k in runs]))
        p = a.out / f"gate_{v}.joblib"
        import joblib
        joblib.dump({"model": g, "variant": v, "features": which, "scikit_learn": sklearn.__version__, "dropped": dropped,
                     "train_runs": sorted(runs), "n_rows": int(sum(r[3].sum() for r in runs.values()))}, p)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        meta = {"file": p.name, "sha256": sha, "variant": v, "features": which, "n_features": len(g.cols), "columns": g.cols,
                "scikit_learn": sklearn.__version__, "numpy": np.__version__, "train_runs": sorted(runs),
                "n_rows": int(sum(r[3].sum() for r in runs.values())), "dropped": dropped,
                "rule": "answer iff (1 - q) m - 20 q > 0 and v_n_checked >= 1"}
        p.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        print(f"wrote {p} sha256 {sha}")


if __name__ == "__main__":
    main()
