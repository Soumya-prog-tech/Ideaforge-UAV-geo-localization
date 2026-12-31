"""Early-exit threshold from a finished run's checks table (CPU, seconds): what each threshold would save and how many answers it could change.

    .venv/bin/python scripts/early_exit_replay.py outputs/benchmark/TU_gate_run/thermal_dev_every3 [--thresholds 30 50 80 120] [--rerank inliers]

A run with early exit OFF verified top_k candidates per frame and recorded each one (checks.parquet: rank order, verified, inliers, time_s, chosen).
With `verify.early_exit_inliers = N` the loop stops at the first candidate that is verified with >= N inliers, so the answer is chosen
among the candidates up to that one (the same select_best rule) and the later candidates' time is not spent. This replays that for every
frame and N:
  stopped          share of frames where some candidate reaches N
  time_saved       share of the frames' candidate time that the stop skips (verify only: not the coarse stage, not the one-off costs)
  answer_changed   frames where the answer would be a DIFFERENT candidate than in the full run (the full run's choice came after the stop and
                   the truncated choice is another candidate). Worst case: two candidates can also be the same place, then the answer is
                   unchanged to metres; whether a changed answer is worse needs the real run (pipeline-level numbers).
  worse_sigma      of those, the frames whose full-run answer was <= 1 sigma (err_sigma from per_image.parquet): they could only get worse
Order of candidates = coarse rank (CFOG reorders them first in the serve path, so the stop comes earlier there: run the real thing for the final number).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def replay(checks: pd.DataFrame, n_exit: int, rerank: str = "inliers") -> pd.DataFrame:
    rows = []
    for name, g in checks.sort_values(["name", "rank"]).groupby("name", sort=False):
        ok = (g.verified.to_numpy()) & (g.n_inliers.fillna(0).to_numpy() >= n_exit)
        stop = int(np.argmax(ok)) + 1 if ok.any() else len(g)
        kept = g.iloc[:stop]
        full_pick = g.index[g.chosen.to_numpy()]
        v = kept[kept.verified]
        pick = None
        if len(v):
            pick = (v.assign(_k=-v.n_inliers).sort_values(["_k", "rank"]).index[0]) if rerank == "inliers" else None
        rows.append({"name": name, "stopped": bool(ok.any()), "n_run": stop, "n_full": len(g), "t_full": g.time_s.sum(), "t_kept": kept.time_s.sum(),
                     "changed": bool(len(full_pick) and pick is not None and pick != full_pick[0]) or bool(len(full_pick) and pick is None)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--thresholds", type=int, nargs="+", default=[30, 50, 80, 120])
    ap.add_argument("--rerank", default="inliers", choices=["inliers"])
    a = ap.parse_args(argv)
    run = Path(a.run)
    checks = pd.read_parquet(run / "checks.parquet")
    per = pd.read_parquet(run / "per_image.parquet").set_index("name")
    print(f"{run}: {checks.name.nunique()} frames, {len(checks)} checks, candidate time total {checks.time_s.sum():.0f} s")
    print(f"{'N':>5} {'stopped':>8} {'cands/frame':>12} {'time_saved':>11} {'answer_changed':>15} {'of which full<=1sigma':>22}")
    for n in a.thresholds:
        r = replay(checks, n, a.rerank)
        sig = per.reindex(r.name).err_sigma.to_numpy()
        ch = r.changed.to_numpy()
        print(f"{n:>5} {r.stopped.mean():>8.3f} {r.n_run.mean():>12.2f} {1 - r.t_kept.sum() / r.t_full.sum():>11.3f} {ch.sum():>8d} ({ch.mean():.3f}) {int((ch & (sig <= 1)).sum()):>14d}")
    print(f"{'off':>5} {0:>8.3f} {checks.groupby('name').size().mean():>12.2f} {0:>11.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
