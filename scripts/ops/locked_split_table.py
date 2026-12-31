"""Write data/processed/pokhran_locked_split.parquet (filename, split = dev | test) from the locked Pokhran split, for the dataset file
configs/datasets/ideaforge_high_locked.yaml.

    python scripts/ops/locked_split_table.py [--split data/TEST_highalt/split.csv] [--metadata data/high_altitude_kit/metadata.csv]

The split file is the user's locked 378 / 122 split (decision 2026-11-27). It is read, never re-drawn: the script refuses unless every
metadata.csv frame is in it exactly once with 378 dev and 122 test frames. It needs a filename column and a split column; split values are
mapped dev / development / pokhran_dev -> dev and test / test_25 / holdout -> test, anything else is refused. Only filenames and the split
label are read (no positions, no labels, no results).
"""

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DEV, TEST = {"dev", "development", "pokhran_dev"}, {"test", "test_25", "holdout"}
COUNTS = {"dev": 378, "test": 122}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="data/TEST_highalt/split.csv")
    ap.add_argument("--metadata", default="data/high_altitude_kit/metadata.csv")
    ap.add_argument("--out", default="data/processed/pokhran_locked_split.parquet")
    a = ap.parse_args(argv)
    sp = pd.read_csv(REPO / a.split, dtype=str)
    cols = {c.lower(): c for c in sp.columns}
    fcol = next((cols[c] for c in ("filename", "file", "frame", "image") if c in cols), None)
    scol = next((cols[c] for c in ("split", "set", "subset") if c in cols), None)
    if fcol is None or scol is None:
        sys.exit(f"{a.split}: need a filename column and a split column, got {list(sp.columns)}")
    sp = pd.DataFrame({"filename": sp[fcol].map(lambda s: Path(str(s)).name), "raw": sp[scol].str.strip().str.lower()})
    bad = sorted(set(sp.raw) - DEV - TEST)
    if bad:
        sys.exit(f"{a.split}: unknown split values {bad}")
    sp["split"] = sp.raw.map(lambda v: "dev" if v in DEV else "test")
    if sp.filename.duplicated().any():
        sys.exit(f"{a.split}: duplicated filenames, e.g. {sp.filename[sp.filename.duplicated()].iloc[0]}")
    with open(REPO / a.metadata, newline="") as f:
        meta = {r["filename"] for r in csv.DictReader(f)}
    if set(sp.filename) != meta:
        sys.exit(f"split and metadata differ: {len(meta - set(sp.filename))} metadata frames not in the split, "
                 f"{len(set(sp.filename) - meta)} split frames not in the metadata")
    counts = sp.split.value_counts().to_dict()
    if counts != COUNTS:
        sys.exit(f"expected {COUNTS}, got {counts}")
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    sp[["filename", "split"]].to_parquet(out, index=False)
    print(f"wrote {out.relative_to(REPO)}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
