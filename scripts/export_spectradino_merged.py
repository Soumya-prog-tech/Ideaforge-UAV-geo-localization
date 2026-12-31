"""Merge a SpectraDINO-T training checkpoint into the plain student file used by the pipeline.

    uv run python scripts/export_spectradino_merged.py ckpt_step00030000.pt \
        --out weights/spectradino_t/student_merged.pt

Use it on a checkpoint pulled from the Hugging Face repo (or a Kaggle output) when the run did not
finish and train.py did not write student_merged.pt itself.
"""

import argparse

from geoloc.train.spectradino.export import merge_checkpoint


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--out", default="weights/spectradino_t/student_merged.pt")
    args = ap.parse_args(argv)
    p = merge_checkpoint(args.ckpt, args.out)
    print(f"{p}  ({p.stat().st_size / 2**20:.1f} MiB)")
    return p


if __name__ == "__main__":
    main()
