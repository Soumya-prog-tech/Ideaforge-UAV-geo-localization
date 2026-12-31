"""Export the DINOv2 blocks to ONNX, build the TensorRT engine and check it against PyTorch.

    uv run python scripts/export_dinov2.py                # export, build, check
    uv run python scripts/export_dinov2.py --check-only   # reuse the engine, only check + time
    uv run python scripts/export_dinov2.py --n-max 61     # wider canvas range in the profile

Run it on the machine that will run the engine (an engine is tied to its GPU and TensorRT version).
The check feeds real-image canvases (a thermal frame, random crops) of several sizes n x n cells and batch
sizes to the PyTorch fp16 encoder (what the pipeline uses today), the PyTorch fp32 encoder and the engine,
and prints the per-token cosine similarity and the time per call.
"""

import argparse
import glob
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from geoloc.accel.trt_dinov2 import (DEFAULT_PROFILE, Dinov2TrtEncoder, build_engine, engine_path_for,
                                     export_onnx)
from geoloc.offline.features import Dinov2Encoder


def canvases(img: np.ndarray, b: int, n: int, patch: int, rng) -> np.ndarray:
    s = n * patch
    big = cv2.resize(img, (max(s * 2, img.shape[1]), max(s * 2, img.shape[0])))
    out = []
    for _ in range(b):
        y, x = rng.integers(0, big.shape[0] - s + 1), rng.integers(0, big.shape[1] - s + 1)
        out.append(big[y:y + s, x:x + s])
    return np.stack(out)


def timeit(fn, reps=15):
    fn(); fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1000


def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    return (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n-min", type=int, default=DEFAULT_PROFILE["n"][0])
    ap.add_argument("--n-opt", type=int, default=DEFAULT_PROFILE["n"][1])
    ap.add_argument("--n-max", type=int, default=DEFAULT_PROFILE["n"][2])
    ap.add_argument("--max-batch", type=int, default=DEFAULT_PROFILE["batch"][2])
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--image", help="image for the check (default: a Thermal-UAV frame)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    mcfg = cfg["features"]["model"]
    prof = {"batch": (1, min(5, args.max_batch), args.max_batch), "n": (args.n_min, args.n_opt, args.n_max)}
    engine = engine_path_for(mcfg, prof)
    if not args.check_only:
        onnx = Path("outputs/engines") / f"dinov2_{mcfg['name']}.onnx"
        t = time.time()
        export_onnx(mcfg, onnx)
        print(f"ONNX  {onnx} ({onnx.stat().st_size / 2**20:.0f} MiB) in {time.time() - t:.0f} s")
        t = time.time()
        base = Dinov2Encoder(mcfg, device="cpu", fp16=False)
        build_engine(onnx, engine, base.dim, 1 + base.model.num_register_tokens, prof)
        print(f"engine {engine} ({engine.stat().st_size / 2**20:.0f} MiB) in {time.time() - t:.0f} s")
    trt_enc = Dinov2TrtEncoder(mcfg, engine)
    ref16 = Dinov2Encoder(mcfg, fp16=True)
    ref32 = Dinov2Encoder(mcfg, fp16=False)
    path = args.image or sorted(glob.glob("data/thermal_uav/Thermal-UAV/**/*.JPG", recursive=True))[0]
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    rng = np.random.default_rng(0)
    p = trt_enc.patch_px
    print(f"\ncheck on {Path(path).name}; cosine per token vs PyTorch (min / mean), ms per call\n"
          f"{'n':>3} {'batch':>5} | {'trt vs fp16':>17} | {'trt vs fp32':>17} | {'fp16 vs fp32':>17} |"
          f" {'torch fp16':>10} {'trt':>7}")
    for n in sorted({args.n_min, 25, args.n_opt, 37, args.n_max}):
        for b in sorted({1, 5, args.max_batch}):
            tiles = canvases(img, b, n, p, rng)
            a16, a32, at = ref16(tiles), ref32(tiles), trt_enc(tiles)
            c1, c2, c3 = cos(at, a16), cos(at, a32), cos(a16, a32)
            t16 = timeit(lambda: ref16(tiles)); tt = timeit(lambda: trt_enc(tiles))
            print(f"{n:>3} {b:>5} | {c1.min():.5f} {c1.mean():.5f} | {c2.min():.5f} {c2.mean():.5f} | "
                  f"{c3.min():.5f} {c3.mean():.5f} | {t16:>10.1f} {tt:>7.1f}")
    print(f"\npeak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (PyTorch allocator only)")


if __name__ == "__main__":
    main()
