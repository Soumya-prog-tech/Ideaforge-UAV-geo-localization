"""Scan the satellite patches of data/high_altitude once, for notebooks/11_high_altitude_data.ipynb.

    uv run python scripts/inspect_high_altitude.py            # one pass over each patch (about 20 s each): histogram + decimated copy
    uv run python scripts/inspect_high_altitude.py --force    # scan again even when a cache exists

Read-only on the data. Writes outputs/diagnostics/high_altitude/scan_<patch>.npz (hist: exact 65536-bin histogram,
thumb: every FACTOR-th pixel, nearest) and inventory.csv (geoloc.io.high_altitude.inventory).
"""

import argparse
import time
from pathlib import Path

import numpy as np

from geoloc.io import high_altitude as ha
from geoloc.io import reference2 as r2

ROOT = Path("data/high_altitude")
OUT = Path("outputs/diagnostics/high_altitude")
FACTOR = 32                       # 0.28 m x 32 = about 9 m per thumbnail cell


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    inv = ha.inventory(ROOT)
    inv.to_csv(OUT / "inventory.csv")
    for k, row in inv.iterrows():
        dest = OUT / f"scan_{k}.npz"
        if dest.exists() and not a.force:
            print(f"patch {k}: scan exists, skipped", flush=True)
            continue
        t0 = time.time()
        hist, thumb, nod = r2.scan_map(row.path, FACTOR, strip_rows=1024)
        np.savez_compressed(dest, hist=hist, thumb=thumb)
        print(f"patch {k}: {row.width} x {row.height} px scanned in {time.time() - t0:.0f} s, zero pixels {nod / (row.width * row.height):.1%}",
              flush=True)


if __name__ == "__main__":
    main()
