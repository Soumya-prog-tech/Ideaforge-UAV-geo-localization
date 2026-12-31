"""Why is the TensorRT backbone slower than PyTorch? Backbone time per call at several tile sides (GPU job, about 2 min).

    PYTHONPATH=. .venv/bin/python scripts/xoftr_backbone_bench.py --models submission/models_testonly [--sides 256 448 704 960]

PyTorch (cuDNN TF32 on = the pipeline's setting, and off) against TensorRT fp32 engines of the backbone built (a) with the shipped wide profile (hw 64/416/1024),
(b) with opt = the tested side (the tactics are chosen for opt), (c) TF32 flag cleared. Median of 20 calls after 5 warm-ups, CUDA synchronised, square inputs.
"""

import argparse
import copy
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def timeit(fn, torch, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ts), 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True)
    ap.add_argument("--sides", type=int, nargs="+", default=[256, 448, 704, 960])
    a = ap.parse_args(argv)
    import os

    import torch

    from geoloc.accel import trt_xoftr as T
    from geoloc.serve import determinism
    from geoloc.verify.matchers import make_matcher
    determinism.prepare_environment()
    determinism.configure_torch(lambda s: None)
    import yaml
    cfg = yaml.safe_load(open("configs/serve/r3.yaml"))
    cfg["verify"]["xoftr"]["weights"] = os.path.join(a.models, "xoftr.ckpt")
    net = make_matcher({**cfg["verify"], "engine": "torch"}).model
    mod = T.make_modules(T._patch_attention(copy.deepcopy(net).cpu().eval()))[0].cuda().eval()
    onnx = Path(a.models) / T.onnx_name("backbone")
    work = Path(tempfile.mkdtemp(prefix="bb_"))
    wide = T.resolve_profile(None)
    plans = {"trt wide": (wide, True), "trt wide no-tf32": (wide, False)}
    for s in a.sides:
        plans[f"trt opt={s}"] = ({**wide, "hw": (64, s, 1024)}, True)
    parts = {}
    for name, (prof, tf32) in plans.items():
        t0 = time.perf_counter()
        T.build_engine(onnx, work / f"{len(parts)}.plan", T._profiles(None, "backbone", prof), fp16=False, tf32=tf32)
        parts[name] = T.TrtPart(work / f"{len(parts)}.plan")
        print(f"built {name} in {time.perf_counter() - t0:.1f} s", flush=True)
    print(f"\n{'ms per call':<22}" + "".join(f"{s:>9}" for s in a.sides))
    rows = {}
    with torch.no_grad():
        for tf in (True, False):
            torch.backends.cudnn.allow_tf32 = tf
            rows[f"torch cudnn tf32={'on' if tf else 'off'}"] = [timeit(lambda x=torch.randn(1, 1, s, s, device="cuda"): mod(x), torch) for s in a.sides]
        torch.backends.cudnn.allow_tf32 = True
        rows["torch channels_last"] = [timeit(lambda x=torch.randn(1, 1, s, s, device="cuda").contiguous(memory_format=torch.channels_last): mod.to(memory_format=torch.channels_last)(x), torch)
                                       for s in a.sides]
        for name, p in parts.items():
            rows[name] = [timeit(lambda x=torch.randn(1, 1, s, s, device="cuda"): p(image=x), torch) if p.fits(image=torch.empty(1, 1, s, s)) else None for s in a.sides]
    for k, v in rows.items():
        print(f"{k:<22}" + "".join(f"{x if x is not None else '-':>9}" for x in v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
