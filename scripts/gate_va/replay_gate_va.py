#!/usr/bin/env python
"""Replay a fitted Venn-Abers gate on a finished bench run (measurement only: nothing is fitted or chosen here).

    python scripts/gate_va/replay_gate_va.py --run RUN_DIR --gate gate_v7.joblib [--split CSV]

The gate is the last stage, so its answers on a run's logged signals are exactly what a run with this gate would answer. Prints accuracy
(points / 10 N, bench's accuracy_score), answered, wrong (> 8 sigma) for the run's logged decisions (its own gate) and for this gate, per
`set` of --split (CSV with columns filename, set) when given, else for all frames. A Pokhran result is labelled fitted on evaluation
frames whenever the build carries Pokhran-chosen values (CLAUDE.md).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_gate_va import load_run  # noqa: E402
from geoloc.confidence import va_gate  # noqa: E402
from geoloc.eval.score import band_point_values  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--gate", required=True, type=Path)
    ap.add_argument("--split", type=Path)
    a = ap.parse_args()
    df, sc, band, hp = load_run(a.run)
    d = va_gate.load(a.gate)
    pts = band_point_values(sc)[band]
    ans = {"logged": df["answered"].to_numpy(bool) & hp,
           f"gate_{d['variant']}": va_gate.decide(d["model"].score(va_gate.build_X(df, d["features"])), df)}
    parts = {"all": np.ones(len(df), bool)}
    if a.split:
        s = pd.read_csv(a.split).set_index("filename").reindex(df["filename"])["set"].to_numpy()
        parts = {**{p: s == p for p in pd.unique(s[pd.notna(s)])}, **parts}
    rows = []
    for part, sel in parts.items():
        for name, an in ans.items():
            p = np.where(an, pts, 0.0)
            rows.append({"set": part, "n": int(sel.sum()), "gate": name, "accuracy_pct": round(100 * p[sel].sum() / (10 * sel.sum()), 2),
                         "perfect_pct": round(100 * np.where(hp, np.maximum(pts, 0), 0)[sel].sum() / (10 * sel.sum()), 2),
                         "answered": int(an[sel].sum()), "wrong": int((an & (band == 4))[sel].sum())})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
