#!/usr/bin/env python
"""Run an experiment on seeded frames through the bench serve loop and compare them frame by frame with existing runs (prebuilt TensorRT
engines: the same frames give the same answers, docs/PPRIME.md section 4). Not a bench row. GPU (the frames), then CPU.

    PYTHONPATH=. python scripts/ops/paired_frames.py --experiment experiments/pprime_final_sfs_high.yaml \
        --pick-from <run dir> --n-low 40 --n-high 40 --split-m 1200 [--seed 0] \
        --compare final=<run dir> c837ad=<run dir> [--out outputs/smoke/<name>]
Frames: --n-high seeded frames at AGL >= --split-m and --n-low below it, from --pick-from's per_image (frames with a recorded AGL).
Writes <out>/frames.txt, per_image.parquet, compare.md: per configuration and band (< split, >= split, all) points, wrong, answered,
within 1 sigma; paired vs every compared run: frames better / worse (points) and median error change.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def pick(pi: pd.DataFrame, n_low: int, n_high: int, split: float, seed: int) -> list:
    rng = np.random.default_rng(seed)
    hi = pi[pi.alt >= split].filename.to_numpy()
    lo = pi[pi.alt < split].filename.to_numpy()
    return list(rng.choice(lo, min(n_low, len(lo)), replace=False)) + list(rng.choice(hi, min(n_high, len(hi)), replace=False))


def table(runs: dict, split: float) -> list:
    lines = ["| config | band | n | points | wrong | answered | within 1σ % |", "|---|---|---|---|---|---|---|"]
    for name, d in runs.items():
        for band, m in ((f"< {split:.0f} m", d.alt < split), (f">= {split:.0f} m", d.alt >= split), ("all", d.alt > -1)):
            s = d[m]
            lines.append(f"| {name} | {band} | {len(s)} | {s.points.sum():.0f} | {int((s.answered & (s.points < 0)).sum())} | "
                         f"{int(s.answered.sum())} | {(s.err_sigma <= 1).mean() * 100:.1f} |")
    return lines


def paired(a: pd.DataFrame, b: pd.DataFrame, na: str, nb: str) -> str:
    m = a.merge(b, on="filename", suffixes=("_a", "_b"))
    d = m.points_a - m.points_b
    both = np.isfinite(m.err_m_a) & np.isfinite(m.err_m_b)
    return (f"{na} vs {nb} (n {len(m)}): better {int((d > 0).sum())} ({d[d > 0].sum():+.0f}), worse {int((d < 0).sum())} "
            f"({d[d < 0].sum():+.0f}), net {d.sum():+.0f}; median error {m.err_m_a[both].median():.2f} vs {m.err_m_b[both].median():.2f} m "
            f"(n {int(both.sum())})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--pick-from", required=True, type=Path)
    ap.add_argument("--n-low", type=int, default=40)
    ap.add_argument("--n-high", type=int, default=40)
    ap.add_argument("--split-m", type=float, default=1200.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", nargs="*", default=[], help="NAME=RUN_DIR")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    from bench.core import experiment as X
    from bench.core import runner
    from bench.metrics import frames as F

    exp = X.load_experiment(a.experiment)
    ds = X.load_dataset(exp["dataset"])
    cfg, _ = X.resolve_config(exp)
    out = a.out or REPO / "outputs/smoke" / f"{exp['name']}_paired{a.n_low + a.n_high}"
    out.mkdir(parents=True, exist_ok=True)
    frames = pick(pd.read_parquet(a.pick_from / "per_image.parquet"), a.n_low, a.n_high, a.split_m, a.seed)
    (out / "frames.txt").write_text("\n".join(frames) + "\n")
    header, rows = X.select_frames(ds, "all")
    rows = [r for r in rows if r["filename"] in set(frames)]
    log_f = open(out / "run.log", "a")

    def log(m):
        log_f.write(m + "\n")
        log_f.flush()

    records, results = runner.serve_frames(cfg, ds, header, rows, log)
    d = F.frame_table(rows, records, results, float(ds["truth_candidate_sigma"]))
    d.to_parquet(out / "per_image.parquet", index=False)
    runs = {exp["name"]: d}
    for c in a.compare:
        name, run = c.split("=", 1)
        runs[name] = pd.read_parquet(Path(run) / "per_image.parquet").query("filename in @frames")
    lines = [f"# {exp['name']} on {len(d)} frames (seed {a.seed}: {a.n_low} below {a.split_m:.0f} m, {a.n_high} at or above)", ""]
    lines += table(runs, a.split_m) + [""]
    for name, r in list(runs.items())[1:]:
        lines.append("- " + paired(d, r, exp["name"], name))
    if "sig_v_sfs_used" in d:
        u = d.sig_v_sfs_used.fillna(0)
        lines.append(f"- scale_from_solve used on {int(u.sum())} of {len(d)} frames; solved / metadata height: median "
                     f"{d.sig_v_sfs_ratio.median():.4f}, below / at-or-above split {d.sig_v_sfs_ratio[d.alt < a.split_m].median():.4f} / "
                     f"{d.sig_v_sfs_ratio[d.alt >= a.split_m].median():.4f}")
    (out / "compare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
