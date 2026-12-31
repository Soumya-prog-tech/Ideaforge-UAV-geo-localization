"""Choose the held-out groups of the ideaforge benchmark (configs/datasets/ideaforge.yaml splits.test_groups).

Usage:
    uv run python scripts/make_ideaforge_split.py [--n-test 4]

The 500 frames are grouped into 14 spatial blocks of 500 m (region_group): frames of one block are near-duplicates
of each other, so a block is never split between tuning and held-out. Of all C(14, n) choices of n blocks the
script takes the one whose frames (a) are closest to 25 % of the 500 and (b) have the altitude-band mix closest
to the whole set (L1 distance of the shares); a tie goes to the alphabetically first group list. The rule uses the
metadata only (position, altitude): never a model result. The chosen list is pasted into the dataset config
once; the held-out frames get split = test (locked: scripts/benchmark.py needs --confirm-test), the rest dev.
"""

import argparse
import itertools

import numpy as np
import pandas as pd


def choose(meta: pd.DataFrame, n_test: int = 4, share: float = 0.25):
    groups = sorted(meta.region_group.unique())
    bands = pd.crosstab(meta.region_group, meta.alt_band)
    total = bands.sum(axis=0) / bands.values.sum()
    best = None
    for combo in itertools.combinations(groups, n_test):
        sub = bands.loc[list(combo)]
        n = sub.values.sum()
        score = abs(n / len(meta) - share) * 4 + np.abs(sub.sum(axis=0) / n - total).sum()
        if best is None or score < best[0] - 1e-12:
            best = (score, combo, int(n), (sub.sum(axis=0) / n).round(3).to_dict())
    return best, total.round(3).to_dict()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n-test", type=int, default=4)
    ap.add_argument("--meta", default="data/processed/ideaforge_meta.parquet")
    args = ap.parse_args(argv)
    meta = pd.read_parquet(args.meta)
    (score, combo, n, mix), whole = choose(meta, args.n_test)
    print(f"held-out groups: {list(combo)}")
    print(f"  {n} frames ({100 * n / len(meta):.0f} %), score {score:.3f}")
    print(f"  altitude mix held-out {mix}\n  altitude mix whole    {whole}")
    print("\ngroup sizes:", meta.region_group.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
