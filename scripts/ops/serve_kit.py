#!/usr/bin/env python
"""Serve every frame of a dataset with an experiment's settings (bench.core.runner.serve_frames) and write the per_image table, in
resumable chunks. Measurement only: no bench row, nothing uploaded.

    PYTHONPATH=. python scripts/ops/serve_kit.py EXPERIMENT DATASET OUT_DIR [--chunk 100] [--frames F ...]

OUT_DIR/part_<first index>.parquet per chunk (frame_table of that chunk), OUT_DIR/run.log, and OUT_DIR/per_image.parquet (all parts, frame
order) when every chunk is done. A chunk whose part file exists is skipped, so after a crash / reboot the same command continues; each
chunk starts the serve path again (engines are prebuilt, ~20-30 s per start).
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench.core import experiment as X
from bench.core import runner
from bench.metrics import frames as F


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("dataset")
    ap.add_argument("out", type=Path)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--frames", nargs="*")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    exp = {**X.load_experiment(a.experiment), "dataset": a.dataset}
    ds = X.load_dataset(a.dataset)
    cfg, _ = X.resolve_config(exp)
    header, rows = X.select_frames(ds, "all")
    if a.frames:
        rows = [r for r in rows if r["filename"] in set(a.frames)]
    t0 = time.monotonic()
    log = (a.out / "run.log").open("a")

    def say(m):
        log.write(f"[{time.strftime('%H:%M:%S')} {time.monotonic() - t0:8.1f}] {m}\n")
        log.flush()

    say(f"{len(rows)} frames, {a.experiment} on {a.dataset}, chunks of {a.chunk}")
    parts = []
    for s in range(0, len(rows), a.chunk):
        p = a.out / f"part_{s:06d}.parquet"
        parts.append(p)
        if p.exists():
            continue
        chunk = rows[s:s + a.chunk]
        say(f"chunk {s}-{s + len(chunk) - 1}")
        records, results = runner.serve_frames(cfg, ds, header, chunk, say)
        F.frame_table(chunk, records, results, float(ds["truth_candidate_sigma"])).to_parquet(p, index=False)
        say(f"chunk {s} written: {p.name}")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_parquet(a.out / "per_image.parquet", index=False)
    say(f"done: {len(df)} frames -> per_image.parquet")
    print(f"{len(df)} frames in {time.monotonic() - t0:.1f} s -> {a.out / 'per_image.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
