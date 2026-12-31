"""Check that the RGB and IR images of IR-500K pairs are registered (run once before training).

    uv run python scripts/spectradino_alignment.py --root /path/to/ir500k --out outputs/spectradino/alignment

Saves, for 20 random pairs per source, a checkerboard and an RGB-edge overlay, and prints the median
residual shift per source (phase correlation of the gradient images). Look at the pictures of any
source that is flagged; a misregistered source should be dropped (data.source_weights: {name: 0}).
"""

import argparse

from geoloc.train.spectradino.alignment import check_alignment


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with rgb/, ir/ and manifest.csv")
    ap.add_argument("--out", default="outputs/spectradino/alignment")
    ap.add_argument("--n", type=int, default=20, help="pairs per source")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flag-px", type=float, default=3.0, help="flag a source whose median shift exceeds this")
    args = ap.parse_args(argv)
    summ = check_alignment(args.root, args.out, args.n, args.seed, args.flag_px)
    print(summ.to_string(float_format=lambda x: f"{x:.2f}"))
    bad = list(summ.index[summ["flagged"]])
    print(f"\nflagged (median shift > {args.flag_px:g} px): {bad or 'none'}. Overlays in {args.out}/<source>/")
    return summ


if __name__ == "__main__":
    main()
