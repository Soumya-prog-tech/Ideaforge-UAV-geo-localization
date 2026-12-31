"""(feat/refiner, 2026-11-28: used for the 8d9f80 hard-timeout frames.) Answer chosen frames of a bench run again through the exact bench serve loop (runner.serve_frames: the shipped soft / hard deadlines),
with the run's own resolved config.yaml, and splice them into the run's per_image.

    PYTHONPATH=. python scripts/ops/rerun_frames.py RUN_DIR DATASET_NAME OUT_DIR FRAME [FRAME ...]
Writes OUT_DIR/rerun.parquet (the new rows), OUT_DIR/spliced.parquet and OUT_DIR/summary.txt (points per band, wrong, before / after).
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

BANDS = [(0, 600), (600, 1200), (1200, 2000), (2000, 1e9)]


def summary(d: pd.DataFrame) -> str:
    out = []
    for lo, hi in BANDS + [(0, 1e9)]:
        s = d[(d.alt >= lo) & (d.alt < hi)]
        wrong = int((s.answered & (s.points < 0)).sum())
        out.append(f"{lo:.0f}-{min(hi, 9999):.0f} m: n {len(s)}, points {s.points.sum():.0f}, wrong {wrong}")
    return "\n".join(out)


def main():
    run, dsname, out, frames = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
    from bench.core import experiment as X
    from bench.core import runner
    from bench.metrics import frames as F
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ds = X.load_dataset(dsname)
    header, rows = X.select_frames(ds, "all")
    rows = [r for r in rows if r["filename"] in set(frames)]
    assert len(rows) == len(frames), f"found {len(rows)} of {len(frames)} frames"
    log_path = out / "rerun.log"

    def log(m):
        with open(log_path, "a") as f:
            f.write(m + "\n")
        print(m, flush=True)

    records, results = runner.serve_frames(cfg, ds, header, rows, log)
    new = F.frame_table(rows, records, results, float(ds["truth_candidate_sigma"]))
    new.to_parquet(out / "rerun.parquet", index=False)
    old = pd.read_parquet(run / "per_image.parquet")
    sp = pd.concat([old[~old.filename.isin(frames)], new], ignore_index=True)
    sp.to_parquet(out / "spliced.parquet", index=False)
    cols = ["filename", "alt", "status", "seconds", "err_m", "err_sigma", "points"]
    txt = ("rerun frames:\n" + new[cols].to_string() + "\n\nbefore (the run):\n" + old[old.filename.isin(frames)][cols].to_string()
           + "\n\nrun:\n" + summary(old) + "\n\nspliced:\n" + summary(sp) + "\n")
    (out / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
