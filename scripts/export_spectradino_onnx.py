"""Export the merged SpectraDINO-T student to ONNX (fixed input size) and check it against PyTorch.

    uv run python scripts/export_spectradino_onnx.py outputs/spectradino/run0/student_merged.pt \
        --height 434 --width 434 --out outputs/spectradino/student_434.onnx

Needs onnx and onnxruntime (dev dependency group). Prints the max abs difference between
onnxruntime and PyTorch; it should be about 1e-4 or smaller (fp32).
"""

import argparse
from pathlib import Path

from geoloc.train.spectradino.export import check_onnx, export_onnx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("merged", help="student_merged.pt written by train.py")
    ap.add_argument("--height", type=int, default=434, help="query canvas height in px (multiple of 14)")
    ap.add_argument("--width", type=int, default=434)
    ap.add_argument("--out", default=None)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else Path(args.merged).with_name(f"student_{args.height}x{args.width}.onnx")
    p = export_onnx(args.merged, out, args.height, args.width, args.opset)
    diff = check_onnx(args.merged, p, args.height, args.width)
    print(f"{p}  ({p.stat().st_size / 2**20:.1f} MiB)  max abs diff onnxruntime vs PyTorch: {diff:.2e}")
    return diff


if __name__ == "__main__":
    main()
