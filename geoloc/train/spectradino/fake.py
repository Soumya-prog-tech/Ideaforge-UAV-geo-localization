"""Fake IR-500K pairs for the SpectraDINO-T tests and smoke runs (not real data).

    uv run python -m geoloc.train.spectradino.fake --out outputs/spectradino/fake_ir500k --per-source 40 --size 640 512

RGB = smooth random colour texture; IR = the grey of it with a gamma (a learnable relation).
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from geoloc.train.spectradino.data import SOURCES


def make_ir500k(root, per_source: int = 8, size=(160, 128), seed: int = 0) -> Path:
    """<root>/rgb, <root>/ir (grey of the RGB with a gamma: a learnable relation) and manifest.csv.
    size = (w, h). One extra row has an `error` and one RGB file has no IR partner."""
    root = Path(root)
    (root / "rgb").mkdir(parents=True, exist_ok=True)
    (root / "ir").mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    w, h = size
    rows = []
    for src in SOURCES:
        for k in range(per_source):
            stem = f"{src}_{k:04d}"
            small = rng.integers(0, 256, (h // 8, w // 8, 3), dtype=np.uint8)
            rgb = cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 2)
            grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            ir = (255 * (grey / 255.0) ** 0.7).astype(np.uint8)
            cv2.imwrite(str(root / "rgb" / f"{stem}.jpg"), rgb[:, :, ::-1])
            cv2.imwrite(str(root / "ir" / f"{stem}.jpg"), ir)
            rows.append({"stem": stem, "source": src, "orig_w": w, "orig_h": h, "w": w, "h": h, "error": ""})
    rows.append({"stem": "visdrone_bad", "source": "visdrone", "orig_w": w, "orig_h": h, "w": w, "h": h,
                 "error": "decode failed"})
    cv2.imwrite(str(root / "rgb" / "orphan_0001.jpg"), np.zeros((h, w, 3), np.uint8))
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    return root


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-source", type=int, default=40)
    ap.add_argument("--size", type=int, nargs=2, default=(640, 512), metavar=("W", "H"))
    args = ap.parse_args()
    print(make_ir500k(args.out, args.per_source, tuple(args.size)))
