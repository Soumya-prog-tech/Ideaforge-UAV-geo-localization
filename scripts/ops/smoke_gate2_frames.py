#!/usr/bin/env python
"""Online vs offline gate2 decisions on chosen frames: run an experiment's resolved config on N frames through the bench serve loop
(runner.serve_frames: shipped deadlines), then recompute every decision offline from the logged signals with geoloc.serve.gate2.apply and
the experiment's decide config, and compare. GPU (the frames), then CPU (seconds).

    PYTHONPATH=. python scripts/ops/smoke_gate2_frames.py --experiment experiments/pprime_d1_r2.yaml --from-run <run dir> \
        [--n 40] [--seed 0] [--include FRAME ...] [--out <dir>]
Frames: every rescue of --from-run (answered with E <= 0), the --include frames, then seeded others up to --n.
Writes <out>/per_image.parquet, <out>/compare.md (decision equality, every rescue with its online reason string). Not a bench row.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def pick(run: Path, n: int, seed: int, include: list) -> list:
    pi = pd.read_parquet(run / "per_image.parquet")
    resc = list(pi[pi.answered & (pi.E <= 0)].filename)
    chosen = list(dict.fromkeys(resc + list(include)))
    rest = pi[~pi.filename.isin(chosen)].filename.to_numpy()
    k = max(0, n - len(chosen))
    chosen += list(np.random.default_rng(seed).choice(rest, size=min(k, len(rest)), replace=False))
    return chosen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--from-run", required=True, type=Path)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include", nargs="*", default=[])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    from bench.core import experiment as X
    from bench.core import runner
    from bench.metrics import frames as F
    from geoloc.serve import gate2 as G2

    exp = X.load_experiment(a.experiment)
    ds = X.load_dataset(exp["dataset"])
    cfg, _ = X.resolve_config(exp)
    out = a.out or REPO / "outputs/smoke" / f"{exp['name']}_{a.from_run.name[-6:]}"
    out.mkdir(parents=True, exist_ok=True)
    frames = pick(a.from_run, a.n, a.seed, a.include)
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

    g2 = G2.load(Path(ds["models"]) / "gate2.joblib") if G2.enabled(cfg.get("decide")) else None
    off, why = [], []
    for _, r in d.iterrows():
        sig = {k[4:]: v for k, v in r.items() if k.startswith("sig_")}
        sig.setdefault("sigma_m", r.sigma_m)
        if not np.isfinite(r.E):
            off.append(np.nan)
            why.append("")
            continue
        ans, info = G2.apply(bool(r.E > 0), sig, float(r.E), float(r.confidence), float(r.alt), cfg.get("decide"), g2, log=lambda m: None)
        off.append(ans)
        why.append(G2.reason(ans, float(r.E), info))
    d["offline"], d["offline_reason"] = off, why
    has = d.offline.notna()
    same = (d.offline[has].astype(bool) == d.answered[has]).mean() * 100
    resc = d[d.reason.astype(str).str.contains("rescue")]
    lines = [f"# {exp['name']} on {len(d)} frames of {a.from_run.name}", "",
             f"online = offline decision on {same:.1f} % of {int(has.sum())} frames with signals ({int((~has).sum())} without: "
             f"{list(d[~has].filename.str[:8])}); online reason = offline reason on {(d.reason[has] == d.offline_reason[has]).mean() * 100:.1f} %",
             f"points {d.points.sum():.0f}, wrong {int((d.answered & (d.points < 0)).sum())}, answered {int(d.answered.sum())}", "",
             "| frame | AGL | status | points if answered | err / sigma | online reason |", "|---|---|---|---|---|---|"]
    for r in resc.itertuples():
        lines.append(f"| {r.filename[:8]} | {r.alt:.0f} | {r.status} | {r.points_if_answered:g} | {r.err_sigma:.2f} | {r.reason} |")
    diff = d[has & (d.offline.astype(bool) != d.answered)]
    if len(diff):
        lines += ["", "DIFFERENT decisions:", diff[["filename", "status", "reason", "offline_reason"]].to_string()]
    (out / "compare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if len(diff) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
