"""Does building the TensorRT engine twice give the same features? (SPEC section 6; submission plan section 5, determinism)

    PYTHONPATH=. .venv/bin/python scripts/trt_determinism.py [--onnx outputs/engines/dinov2_dinov2_vits14_reg.onnx] [--builds 3] [--n-max 95]

The serve start-up builds its engine in /tmp, in every new container, and the organisers may re-run a subset with one container per image.
If two builds choose different kernel tactics, the encoder's fp16 output differs a little between containers, and a near-tie in the coarse
ranking (or the gate) can flip. This script measures it, in separate processes:
  A  N builds WITHOUT a timing cache                       -> plan file identical? outputs identical? how large is the difference?
  B  build 1 saves a timing cache, builds 2..N load it     -> the same questions: is the cache enough to make builds agree?
  C  every engine run twice on the same input              -> execution itself deterministic?
Fixed inputs: seeded random tokens at three shapes (n = 17, 27, n_max cells per side; batch 1 and 5). Prints a table and writes
<work>/trt_determinism.json. GPU job: about N x 2 engine builds (a few minutes each at --n-max 95); use --n-max 27 for a quick look.
Nothing is read from or written to outputs/ except the ONNX read; builds go to --work (default /tmp/trt_determinism).
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

N_EXTRA, DIM = 5, 384        # 1 CLS + 4 registers, ViT-S/14


def build(onnx, plan, n_max, cache_in=None, cache_out=None):
    cmd = [sys.executable, "-m", "geoloc.accel.trt_dinov2", "build", str(onnx), str(plan), "--dim", str(DIM), "--n-extra", str(N_EXTRA),
           "--n-max", str(n_max)]
    if cache_in:
        cmd += ["--timing-cache-in", str(cache_in)]
    if cache_out:
        cmd += ["--timing-cache-out", str(cache_out)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_engine(plan, tokens):
    import tensorrt as trt
    import torch
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(Path(plan).read_bytes())
    ctx = eng.create_execution_context()
    outs = []
    for t in tokens:
        x = torch.from_numpy(t).cuda().contiguous()
        out = torch.empty((x.shape[0], x.shape[1] - N_EXTRA, DIM), dtype=torch.float32, device="cuda")
        ctx.set_input_shape("tokens", tuple(x.shape))
        ctx.set_tensor_address("tokens", x.data_ptr())
        ctx.set_tensor_address("patch_tokens", out.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.current_stream().synchronize()
        outs.append(out.cpu().numpy())
    return outs


def compare(a, b):
    d = [float(np.abs(x - y).max()) for x, y in zip(a, b)]
    cos = [float(((x * y).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1))).min()) for x, y in zip(a, b)]
    return max(d), min(cos), all(np.array_equal(x, y) for x, y in zip(a, b))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", default="outputs/engines/dinov2_dinov2_vits14_reg.onnx")
    ap.add_argument("--builds", type=int, default=3)
    ap.add_argument("--n-max", type=int, default=95)
    ap.add_argument("--work", default="/tmp/trt_determinism")
    a = ap.parse_args(argv)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    shapes = [(1, 17), (5, 27), (1, min(a.n_max, 49)), (5, a.n_max)]
    tokens = [(rng.standard_normal((b, N_EXTRA + n * n, DIM)) * 1.5).astype(np.float32) for b, n in shapes]

    plans = {"A": [], "B": []}
    for i in range(a.builds):
        p = work / f"A{i}.plan"
        build(a.onnx, p, a.n_max)
        plans["A"].append(p)
        print(f"built A{i}", file=sys.stderr, flush=True)
    cache = work / "timing.cache"
    for i in range(a.builds):
        p = work / f"B{i}.plan"
        build(a.onnx, p, a.n_max, cache_in=cache if i else None, cache_out=cache if i == 0 else None)
        plans["B"].append(p)
        print(f"built B{i}", file=sys.stderr, flush=True)

    res, out = {}, {}
    for g, ps in plans.items():
        outs = [run_engine(p, tokens) for p in ps]
        again = [run_engine(p, tokens) for p in ps]
        res[g] = {"plan_sha256": [hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in ps],
                  "run_twice_identical": [all(np.array_equal(x, y) for x, y in zip(o1, o2)) for o1, o2 in zip(outs, again)],
                  "vs_first": [compare(outs[0], o) for o in outs[1:]]}
        out[g] = outs
    print(f"\n{'group':26s} {'plans identical':16s} {'outputs bit-identical':22s} {'max |diff|':>11s} {'min cosine':>11s}  run-twice identical")
    for g, name in (("A", "A no timing cache"), ("B", "B shared timing cache")):
        r = res[g]
        same_plan = len(set(r["plan_sha256"])) == 1
        ident = all(c[2] for c in r["vs_first"])
        md = max((c[0] for c in r["vs_first"]), default=0.0)
        mc = min((c[1] for c in r["vs_first"]), default=1.0)
        print(f"{name:26s} {str(same_plan):16s} {str(ident):22s} {md:11.3e} {mc:11.7f}  {all(r['run_twice_identical'])}")
    (work / "trt_determinism.json").write_text(json.dumps(res, indent=1))
    print(f"\nwrote {work / 'trt_determinism.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
