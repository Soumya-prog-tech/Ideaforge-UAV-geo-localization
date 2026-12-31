"""Backbone engine under the pipeline's call pattern: the query tile and the map tile alternate (different shapes), with and without the dedicated CUDA stream (GPU job, ~1 min).

    PYTHONPATH=. .venv/bin/python scripts/xoftr_backbone_alt_bench.py --models submission/models_testonly [--q 448 --m 736]
"""

import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True)
    ap.add_argument("--q", type=int, default=448)
    ap.add_argument("--m", type=int, default=736)
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args(argv)
    import torch

    from geoloc.accel import trt_xoftr as T
    from geoloc.serve import determinism
    determinism.prepare_environment()
    determinism.configure_torch(lambda s: None)                      # the serve process: a dedicated global stream
    plan = Path(tempfile.mkdtemp(prefix="bba_")) / "b.plan"
    T.build_engine(Path(a.models) / T.onnx_name("backbone"), plan, T._profiles(None, "backbone", T.resolve_profile(None)), fp16=False)
    xs = {s: torch.randn(1, 1, s, s, device="cuda") for s in (a.q, a.m)}

    def run(part, pattern):
        for s in pattern * 3:
            part(image=xs[s])
        torch.cuda.synchronize()
        ts = []
        for _ in range(a.n):
            t0 = time.perf_counter()
            for s in pattern:
                part(image=xs[s])
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        return round(statistics.median(ts), 1)

    print(f"{'ms per query+map pair':<44}{'side stream':>12}{'caller stream':>15}")
    for label, pat in ((f"same shape x2 ({a.m})", [a.m, a.m]), (f"alternating q={a.q}, m={a.m}", [a.q, a.m])):
        res = []
        for side in (True, False):
            part = T.TrtPart(plan, side_stream=side)
            res.append(run(part, pat))
            del part
        print(f"{label:<44}{res[0]:>12}{res[1]:>15}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
