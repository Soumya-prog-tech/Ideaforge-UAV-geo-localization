"""Engine build time and time per call for candidate optimisation profiles of the XoFTR backbone / coarse / fine engines (GPU job, a few minutes).

    PYTHONPATH=. .venv/bin/python scripts/xoftr_profile_bench.py --onnx submission/models_testonly \
        --profiles '{"old": {"hw": [160, 448, 1024]}, "wide": {"hw": [96, 448, 1024]}}' [--parts backbone coarse fine] [--out outputs/xoftr_tiles/profile_bench.json]

For every named profile (a dict like verify.xoftr_trt.profile: hw / seq / m = [min, opt, max]; entries it does not name come from DEFAULT_PROFILE) and every
part the profile changes, an fp32 engine is built from the ONNX of the serve bundle (build seconds, plan size) and timed with random inputs at probe shapes
(median of 20 calls after 5 warm-ups, CUDA synchronised): small / typical / large tile sides, sequence lengths and numbers of windows. The first named profile
is the reference. `--check-streams` also compares the outputs of a part on its own CUDA stream with the same call on the caller's stream: they must be identical.
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROBES = {"backbone": [("small", 128), ("typical", 448), ("large", 960)],
          "coarse": [("small", 300), ("typical", 1400), ("large", 9000), ("largest", 15000)],
          "fine": [("few", 64), ("typical", 1024), ("full", 2048)]}


def _inputs(part, v, T, torch, d, bd):
    g = torch.Generator(device="cpu").manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g).cuda()                                 # noqa: E731
    if part == "backbone":
        return {"image": r(1, 1, v, v)}
    if part == "coarse":
        return {"x0": r(1, v, d), "x1": r(1, v, d)}
    dims = {"c0": (1, bd[1]), "c1": (1, bd[1]), "m0": (9, bd[1]), "m1": (9, bd[1]), "f0": (25, bd[0]), "f1": (25, bd[0])}
    return {k: r(v, *s) for k, s in dims.items()}


def _time(part_obj, inputs, torch, n=20, warm=5):
    for _ in range(warm):
        part_obj(**inputs)
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        part_obj(**inputs)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True, help="folder with xoftr_{backbone,coarse,fine}.onnx (the serve bundle's models/)")
    ap.add_argument("--profiles", required=True, help="JSON {name: {hw|seq|m: [min, opt, max]}}")
    ap.add_argument("--parts", nargs="+", default=["backbone", "coarse", "fine"])
    ap.add_argument("--check-streams", action="store_true")
    ap.add_argument("--out", default="outputs/xoftr_tiles/profile_bench.json")
    a = ap.parse_args(argv)
    import torch

    from geoloc.accel import trt_xoftr as T
    from geoloc.verify.xoftr_net import CONFIG
    d, bd = CONFIG["coarse"]["d_model"], CONFIG["resnet"]["block_dims"]
    profiles = json.loads(a.profiles)
    work = Path(tempfile.mkdtemp(prefix="xoftr_bench_"))
    res = {}
    for name, over in profiles.items():
        prof = {**T.DEFAULT_PROFILE, **{k: tuple(v) for k, v in over.items()}}
        res[name] = {"profile": {k: list(v) for k, v in prof.items()}, "parts": {}}
        for part in a.parts:
            onnx = Path(a.onnx) / T.onnx_name(part)
            plan = work / f"{name}_{part}.plan"
            t0 = time.perf_counter()
            T.build_engine(onnx, plan, T._profiles(None, part, prof), fp16=False)
            build_s = time.perf_counter() - t0
            obj = T.TrtPart(plan)
            row = {"build_s": round(build_s, 1), "plan_mb": round(plan.stat().st_size / 1e6, 1), "ms": {}}
            for label, v in PROBES[part]:
                if not obj.fits(**_inputs(part, v, T, torch, d, bd)):
                    row["ms"][f"{label}({v})"] = None                    # outside this profile: that call would fall back to PyTorch
                    continue
                row["ms"][f"{label}({v})"] = round(_time(obj, _inputs(part, v, T, torch, d, bd), torch), 2)
            if a.check_streams:
                x = _inputs(part, dict(PROBES[part])["typical"], T, torch, d, bd)
                side, plain = obj(**x), T.TrtPart(plan, side_stream=False)(**x)
                torch.cuda.synchronize()
                row["streams_identical"] = all(bool(torch.equal(side[k], plain[k])) for k in side)
            res[name]["parts"][part] = row
            print(f"{name:<10} {part:<9} build {build_s:5.1f} s  plan {row['plan_mb']:6.1f} MB  ms/call {row['ms']}"
                  f"{'  streams identical: ' + str(row['streams_identical']) if 'streams_identical' in row else ''}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
