"""Out-of-fold evaluation of the T1 query transforms on the cached frames (geoloc/eval/t1_eval.py).

    uv run python scripts/t1_eval.py --encoder dinov2
    uv run python scripts/t1_eval.py --encoder spectradino --variants none m1 ridge --limit 300

Each frame is scored with the transform fitted without its own area (fold files in outputs/query_transforms),
so every number is held-out. Writes outputs/t1_eval/<encoder>/rows.parquet (one row per frame and variant) and
summary tables (overall, per area, paired R@1 deltas vs m1).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from geoloc.coarse import qtransform as qt
from geoloc.eval.t1 import Cache, fold_table
from geoloc.eval.t1_eval import Env, evaluate, paired_r1, summarise
from geoloc.eval.t1_variants import build_fns


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=["dinov2", "spectradino"])
    ap.add_argument("--variants", nargs="+", default=["none", "m1", "coral_frame_s1.0", "coral_frame", "coral_pool",
                                                      "ridge", "nce_cell", "nce_place"],
                    help="also: coral_frame_wholemap, coral_frame_prior, nce_place_ext, coral_nce_place")
    ap.add_argument("--cache", default="outputs/t1_cache")
    ap.add_argument("--transforms", default=str(qt.ROOT))
    ap.add_argument("--out", default="outputs/t1_eval")
    ap.add_argument("--name", default="rows", help="rows file name (outputs/t1_eval/<encoder>/<name>.parquet); never overwrite rows.parquet by accident")
    ap.add_argument("--limit", type=int, help="evenly spaced subset of frames (smoke test)")
    a = ap.parse_args()
    cache = Cache(Path(a.cache) / a.encoder)
    env = Env(a.encoder)
    fns = build_fns(env, a.variants, Path(a.transforms), fold_table(cache.index.area))
    frames = None if not a.limit else np.unique(np.linspace(0, len(cache) - 1, a.limit).round().astype(int))
    rows = evaluate(env, cache, fns, frames)
    out = Path(a.out) / a.encoder
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / f"{a.name}.parquet")
    pd.set_option("display.width", 200)
    print(summarise(rows).round(4).to_string())
    for v in a.variants:
        if v not in ("m1", "none"):
            print(v, paired_r1(rows, v), "| sub_flight blocks:", paired_r1(rows, v, block="sub_flight"))


if __name__ == "__main__":
    main()
