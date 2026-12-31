"""T1 step 1: cache the pre-statistics query cells of a benchmark set for one encoder.

    uv run python scripts/t1_cache.py --encoder dinov2 [--limit 20]
    uv run python scripts/t1_cache.py --encoder spectradino

The config (coarse settings, encoder, map) is the finished run's; outputs/t1_cache/<encoder>/ (geoloc/eval/t1.py).
"""

import argparse

from geoloc.eval.t1 import build_cache

RUNS = {"dinov2": "outputs/benchmark/EXP-043/thermal_quick",             # DINOv2 + M1 (stats is forced to none)
        "spectradino": "outputs/benchmark/EXP-046+stats=m1/thermal_quick"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", choices=sorted(RUNS), required=True)
    ap.add_argument("--set", default="thermal_dev_every3")
    ap.add_argument("--run", default=None, help="finished run whose config is used (default: the encoder's M1 run)")
    ap.add_argument("--out", default=None, help="default outputs/t1_cache/<encoder>")
    ap.add_argument("--limit", type=int, default=None, help="evenly spaced subset (smoke test)")
    a = ap.parse_args(argv)
    build_cache(a.run or RUNS[a.encoder], a.out or f"outputs/t1_cache/{a.encoder}", a.set, a.limit)


if __name__ == "__main__":
    main()
