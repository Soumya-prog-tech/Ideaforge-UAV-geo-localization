"""Time the query encoders on the laptop: the map's DINOv2 against the SpectraDINO-T student.

    uv run python scripts/time_query_encoder.py --ckpt outputs/spectradino/run0/student_merged.pt \
        --canvas 434 --rotations 15 --repeat 10

Encodes `rotations` random canvases of canvas x canvas px per call (what step 3 does for one image:
15 heading offsets at max_deg 30 / step 4; 5 in the recent runs), fp16 on CUDA, after warm-up.
Weights do not change the speed, so an untrained student file gives the right timing.
"""

import argparse
import time

import numpy as np
import torch
import yaml

from geoloc.offline.features import Dinov2Encoder
from geoloc.train.spectradino.encoder import SpectraDinoEncoder


def time_encoder(enc, canvases: np.ndarray, repeat: int) -> float:
    for _ in range(2):
        enc(canvases)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(repeat):
        enc(canvases)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / repeat


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="merged student file")
    ap.add_argument("--canvas", type=int, default=434)
    ap.add_argument("--rotations", type=int, default=15)
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args(argv)
    fcfg = yaml.safe_load(open(args.config))["features"]
    canv = np.random.default_rng(0).integers(0, 256, (args.rotations, args.canvas, args.canvas, 1), dtype=np.uint8)
    canv = np.repeat(canv, 3, axis=3)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    for name, enc in (("dinov2 (map encoder)", Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])),
                      ("spectradino_t", SpectraDinoEncoder(args.ckpt, fp16=fcfg["fp16"]))):
        res[name] = time_encoder(enc, canv, args.repeat)
        print(f"{name:22s} {1000 * res[name]:8.1f} ms per image  ({args.rotations} canvases of {args.canvas} px, "
              f"{dev}, fp16={fcfg['fp16']})")
        del enc
        if dev == "cuda":
            torch.cuda.empty_cache()
    a, b = res["dinov2 (map encoder)"], res["spectradino_t"]
    print(f"student / dinov2 = {b / a:.2f}x")
    return res


if __name__ == "__main__":
    main()
