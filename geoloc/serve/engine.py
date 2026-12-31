"""The query encoder at serve start-up: TensorRT when it builds and agrees with PyTorch, PyTorch fp16 otherwise (submission plan section 5).

    encoder = prepare_encoder(cfg, "/data/models", log)

models/ holds the ONNX of the transformer blocks (`dinov2_blocks.onnx`, exported by scripts/build_models.py), optionally a TensorRT
timing cache (`trt_timing.cache`) and optionally a prebuilt engine (`engines/<key>.plan`, built on the target device). The key names the
ONNX, the TensorRT version and the GPU, so a plan built elsewhere is never picked up. Order:
  1. a prebuilt engine with this key in models/engines/            (nothing to build: the same engine in every container)
  2. else build into /tmp/trt in a CHILD process with a time limit (config serve.trt_build_timeout_s, default 240 s), reading the timing
     cache so that every container makes the same tactic choices on the same device
  3. the engine is then compared with the PyTorch fp16 encoder on a fixed random canvas; cosine below 0.98 -> PyTorch is used
     (TensorRT 10.3 has computed a wrong attention before: geoloc.accel.trt_dinov2._attention_forward)
  4. any failure or timeout -> PyTorch fp16 (slower, correct). The path taken is written to stderr.

All four engines (DINOv2 and the three XoFTR parts) are built FIRST by `build_engines`, before any PyTorch model or the feature store is loaded, so a
TensorRT build never competes for memory with them (a Jetson shares one RAM between CPU and GPU; a build that ran out of memory used to fall back to PyTorch,
and a fallback changes the answers). A build child that FAILS (not one that times out: the start-up has 10 minutes) is retried once after gc + empty_cache
+ a pause. Every build logs MemAvailable before and after.
"""

import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
MIN_COSINE = 0.98
RETRY_PAUSE_S = 3.0
_UNSET = object()


def strict() -> bool:
    """UAVLOC_TRT_STRICT=1: any engine-build failure, engine/PyTorch disagreement or PyTorch fallback is a hard error (dev and test runs).
    Serve default: keep the fallback, but say so loudly ("TRT FALLBACK" lines at start-up, `fb=` in every STAGES line)."""
    return os.environ.get("UAVLOC_TRT_STRICT") == "1"


def _text(x) -> str:
    return x.decode("utf-8", "replace") if isinstance(x, bytes) else (x or "")


def run_build(cmd: list, limit: float, log, what: str):
    """Run an engine build in a CHILD process and return the CompletedProcess; on a failure or timeout the child's FULL stdout/stderr go to the log
    (they used to be cut to the last 300 characters) and an exception is raised.

    The child is a fresh interpreter (`python -m geoloc.accel...`, i.e. spawn semantics, never a fork): this process already holds a CUDA context
    and TensorRT state, and a forked copy of it must not be used. Same for DINOv2 and the three XoFTR parts."""
    env = {**os.environ, "PYTHONPATH": f"{CODE_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=limit, env=env)
    except subprocess.TimeoutExpired as e:
        log(f"{what}: the build child timed out after {limit:.0f} s; its output so far:\n--- stderr\n{_text(e.stderr)}\n--- stdout\n{_text(e.stdout)}")
        raise
    if r.returncode:
        log(f"{what}: the build child exited with status {r.returncode}; full output:\n--- stderr\n{r.stderr}\n--- stdout\n{r.stdout}")
        raise RuntimeError(f"engine build failed (exit {r.returncode}); the child's full output is in the log above")
    return r


def mem_line() -> str:
    """'MemAvailable 5123 MiB of 7620 MiB (swap free 3800 MiB)' from /proc/meminfo; 'MemAvailable n/a' where there is none."""
    try:
        kv = {}
        for ln in open("/proc/meminfo"):
            k, _, v = ln.partition(":")
            if k in ("MemTotal", "MemAvailable", "SwapFree"):
                kv[k] = int(v.split()[0]) // 1024
        return f"MemAvailable {kv['MemAvailable']} MiB of {kv['MemTotal']} MiB (swap free {kv.get('SwapFree', 0)} MiB)"
    except (OSError, KeyError, ValueError):
        return "MemAvailable n/a"


def release_memory() -> None:
    """Give back what this process can before a build child starts: Python garbage, then PyTorch's cached CUDA blocks."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def build_with_retry(cmd: list, limit: float, log, what: str):
    """run_build with memory released first, MemAvailable logged before and after, and ONE retry when the child fails (a timeout is not retried:
    it is not the memory problem and the start-up is limited to 10 minutes)."""
    release_memory()
    log(f"{what}: build starts; {mem_line()}")
    try:
        r = run_build(cmd, limit, log, what)
    except subprocess.TimeoutExpired:
        log(f"{what}: build timed out; {mem_line()}")
        raise
    except Exception as e:                                                  # noqa: BLE001 - the child failed (often: out of memory)
        log(f"{what}: the first build failed ({type(e).__name__}); {mem_line()}; freeing memory and retrying once")
        release_memory()
        time.sleep(RETRY_PAUSE_S)
        log(f"{what}: retry starts; {mem_line()}")
        r = run_build(cmd, limit, log, what)
        log(f"{what}: the retry worked")
    log(f"{what}: build done; {mem_line()}")
    return r


def fallback_line(what: str, why: str) -> str:
    """The one loud start-up line per part that runs in PyTorch although TensorRT was asked for."""
    return f"TRT FALLBACK {what}: {why}"


def engine_key(onnx: Path, profile: dict) -> str:
    import tensorrt as trt
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "nogpu"
    h = hashlib.sha256(onnx.read_bytes()).hexdigest()[:16]
    return hashlib.sha256(repr([h, trt.__version__, gpu, "fp16", sorted(profile.items())]).encode()).hexdigest()[:12]


def _agree(trt_enc, torch_enc, cell_px: int, log) -> float:
    rng = np.random.default_rng(0)
    n = 27
    tiles = rng.integers(0, 256, size=(2, n * cell_px, n * cell_px, 3), dtype=np.uint8)
    a, b = trt_enc(tiles), torch_enc(tiles)
    a, b = a.reshape(-1, a.shape[-1]).astype(np.float32), b.reshape(-1, b.shape[-1]).astype(np.float32)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    log(f"encoder check: TensorRT vs PyTorch fp16 cosine mean {cos.mean():.5f} min {cos.min():.5f}")
    return float(cos.mean())


def encoder_plan(cfg: dict, models_dir, log):
    """The DINOv2 TensorRT engine file (prebuilt or built now in a child process), or None when the PyTorch encoder is to be used (reason logged)."""
    from geoloc.accel.trt_dinov2 import DEFAULT_PROFILE
    fcfg = cfg["features"]
    mcfg = fcfg["model"]
    models = Path(models_dir)
    onnx = models / "dinov2_blocks.onnx"
    wanted = fcfg.get("engine", "torch") == "trt"
    if not wanted or not onnx.is_file():
        log(f"encoder: PyTorch fp16 ({'features.engine is torch' if not wanted else 'no ONNX in models/'})")
        if wanted:                                                         # TensorRT was asked for and cannot be used
            log(fallback_line("encoder", "no dinov2_blocks.onnx in models/; running PyTorch fp16"))
            if strict():
                raise RuntimeError("UAVLOC_TRT_STRICT: the encoder has no ONNX in models/")
        return None
    try:
        key = engine_key(onnx, DEFAULT_PROFILE)
        plan = models / "engines" / f"dinov2_{key}.plan"
        if plan.is_file():
            log(f"encoder: prebuilt TensorRT engine {plan.name}")
            return plan
        out = Path(os.environ.get("TMPDIR", "/tmp")) / "trt"
        out.mkdir(parents=True, exist_ok=True)
        plan = out / f"dinov2_{key}.plan"
        cmd = [sys.executable, "-m", "geoloc.accel.trt_dinov2", "build", str(onnx), str(plan), "--dim", str(mcfg["dim"]), "--n-extra", "5"]
        cin, cout = timing_cache_paths(models, "trt_timing.cache")
        if cin:
            cmd += ["--timing-cache-in", str(cin)]
        if cout:
            cmd += ["--timing-cache-out", str(cout)]
        limit = float((cfg.get("serve") or {}).get("trt_build_timeout_s", 240))
        log(f"encoder: building the TensorRT engine in a child process (limit {limit:.0f} s, timing cache: {'read ' + cin.name if cin else 'none'}"
            f"{', writing to ' + str(cout.parent) if cout else ''})")
        build_with_retry(cmd, limit, log, "encoder")
        if not plan.is_file():
            raise RuntimeError("the build child finished without writing the engine")
        return plan
    except Exception as e:                                                  # noqa: BLE001 - includes subprocess.TimeoutExpired
        log(f"encoder: TensorRT unavailable ({type(e).__name__}: {str(e)[:300]}); using PyTorch fp16")
        log(fallback_line("encoder", f"{type(e).__name__}: {str(e)[:200]}; running PyTorch fp16"))
        if strict():
            raise
        return None


def prepare_encoder(cfg: dict, models_dir, log, plan=_UNSET):
    """The query encoder: the TensorRT engine `plan` (from build_engines; built here when not given) checked against PyTorch fp16, else PyTorch fp16."""
    from geoloc.accel.trt_dinov2 import Dinov2TrtEncoder
    from geoloc.offline.features import Dinov2Encoder
    fcfg = cfg["features"]
    mcfg = fcfg["model"]
    torch_encoder = lambda: Dinov2Encoder(mcfg, fp16=fcfg["fp16"])         # noqa: E731
    if plan is _UNSET:
        plan = encoder_plan(cfg, models_dir, log)
    if plan is None:
        return torch_encoder()
    t0 = time.monotonic()
    try:
        enc = Dinov2TrtEncoder(mcfg, engine_path=plan)
        ref = torch_encoder()
        cos = _agree(enc, ref, int(mcfg["patch_px"]), log)
        if cos < MIN_COSINE:
            raise RuntimeError(f"TensorRT engine disagrees with PyTorch (cosine {cos:.4f} < {MIN_COSINE})")
        enc.fallback, enc.fallback_fp16 = ref, bool(fcfg["fp16"])           # kept for calls outside the engine's profile (PyTorch, per call)
        log(f"encoder: TensorRT engine loaded and checked in {time.monotonic() - t0:.0f} s; sequence lengths {enc.seq_range[0]}-{enc.seq_range[1]} "
            "(a longer canvas runs on PyTorch fp16 for that call)")
        return enc
    except Exception as e:                                                  # noqa: BLE001
        log(f"encoder: TensorRT unavailable ({type(e).__name__}: {str(e)[:300]}); using PyTorch fp16")
        log(fallback_line("encoder", f"{type(e).__name__}: {str(e)[:200]}; running PyTorch fp16"))
        if strict():
            raise
        return torch_encoder()


def timing_cache_paths(models, name: str):
    """(cache to read or None, cache to write or None). Read: models/<name> (shipped, built on the target device). Write: only when
    UAVLOC_TIMING_CACHE_OUT names a folder (the one-off run that makes the cache, docs/RUN_NANO.md); the three XoFTR builds then share one file
    in that folder, each build starting from what the earlier ones wrote."""
    cin = Path(models) / name
    d = os.environ.get("UAVLOC_TIMING_CACHE_OUT")
    cout = Path(d) / name if d else None
    if cout is not None and cout.is_file():
        cin = cout
    return (cin if cin.is_file() else None), cout


# ---- the XoFTR matcher ---------------------------------------------------------------------------------------------------------

XOFTR_MIN_COSINE = 0.97


def _cos(a, b) -> float:
    a, b = a.reshape(a.shape[0], -1).float(), b.reshape(b.shape[0], -1).float()
    return float(((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)).mean())


def _check_part(part: str, trt_part, net) -> float:
    """Cosine between one engine and the PyTorch module it replaces, on fixed random inputs of a realistic shape (seed 0)."""
    import torch

    from geoloc.accel import trt_xoftr as T
    g = torch.Generator(device="cpu").manual_seed(0)
    dev = next(net.parameters()).device
    rnd = lambda *s: torch.randn(*s, generator=g).to(dev)                  # noqa: E731
    cfg = net.config
    with torch.inference_mode():
        if part == "backbone":
            x = rnd(1, 1, 384, 448)
            ref = T.make_modules(net)[0](x)
            got = trt_part(image=x)
            return min(_cos(r, got[k]) for r, k in zip(ref, ("c", "m", "f")))
        if part == "coarse":
            d = cfg["coarse"]["d_model"]
            x0, x1 = rnd(1, 1400, d), rnd(1, 2100, d)
            ref = net.loftr_coarse(x0, x1)
            got = trt_part(x0=x0, x1=x1)
            return min(_cos(ref[0], got["y0"]), _cos(ref[1], got["y1"]))
        bd = cfg["resnet"]["block_dims"]
        shapes = [(1, bd[1]), (1, bd[1]), (9, bd[1]), (9, bd[1]), (25, bd[0]), (25, bd[0])]
        names = ("c0", "c1", "m0", "m1", "f0", "f1")
        win = [rnd(64, *s) for s in shapes]
        ref = T.make_modules(net)[2](*win)
        got = trt_part(**dict(zip(names, win)))
        return min(_cos(ref[0], got["g0"]), _cos(ref[1], got["g1"]))


def matcher_plans(cfg: dict, models_dir, log):
    """{part: engine file or None} for the three XoFTR parts (backbone, coarse, fine): prebuilt or built now in a child process each with its own time limit
    (serve.xoftr_build_timeout_s, default 300 s), the timing cache models/trt_timing_xoftr.cache as input when it exists. None for a part whose ONNX is missing or
    whose build fails or times out (that part then runs in PyTorch; counted, logged). Returns None when verify.engine is not trt. Loads no model."""
    from geoloc.accel import trt_xoftr as T
    vcfg = cfg["verify"]
    mode = str(vcfg.get("engine") or "torch")
    if mode not in ("trt", "trt_fp32"):
        return None
    fp16 = mode == "trt"
    xc = vcfg.get("xoftr_trt") or {}
    profile = xc.get("profile")
    tf32 = bool(xc.get("tf32", True))                      # verify.xoftr_trt.tf32: false clears TensorRT's TF32 flag (an fp32 engine then is full fp32)
    models = Path(models_dir)
    limit = float((cfg.get("serve") or {}).get("xoftr_build_timeout_s", 300))
    out = Path(os.environ.get("TMPDIR", "/tmp")) / "trt"
    plans = {}
    for part in T.PARTS:
        t0 = time.monotonic()
        try:
            onnx = models / T.onnx_name(part)
            if not onnx.is_file():
                raise FileNotFoundError(f"{onnx.name} is not in models/")
            key = T.serve_key(onnx, part, profile or {}, fp16, tf32)
            plan = models / "engines" / f"xoftr_{part}_{key}.plan"
            if plan.is_file():
                log(f"matcher: {part}: prebuilt TensorRT engine {plan.name}")
            else:
                out.mkdir(parents=True, exist_ok=True)
                plan = out / f"xoftr_{part}_{key}.plan"
                cin, cout = timing_cache_paths(models, "trt_timing_xoftr.cache")
                cmd = [sys.executable, "-m", "geoloc.accel.trt_xoftr", "build", str(onnx), str(plan), "--part", part,
                       "--timing-cache-out", str(cout or out / f"xoftr_{part}.timing.cache")]
                if fp16:
                    cmd.append("--fp16")
                if not tf32:
                    cmd.append("--no-tf32")
                if profile:
                    cmd += ["--profile", json.dumps(profile)]
                if cin:
                    cmd += ["--timing-cache-in", str(cin)]
                log(f"matcher: {part}: building the TensorRT engine in a child process (limit {limit:.0f} s, timing cache: {'read ' + cin.name if cin else 'none'}"
                    f"{', writing to ' + str(cout.parent) if cout else ''})")
                build_with_retry(cmd, limit, log, f"matcher: {part}")
                if not plan.is_file():
                    raise RuntimeError("the build child finished without writing the engine")
            log(f"matcher: {part}: engine ready after {time.monotonic() - t0:.1f} s")
            plans[part] = plan
        except Exception as e:                                         # noqa: BLE001 - includes subprocess.TimeoutExpired
            log(f"matcher: {part}: TensorRT unavailable after {time.monotonic() - t0:.1f} s ({type(e).__name__}: {str(e)[:300]}); this part runs in PyTorch")
            log(fallback_line(f"matcher/{part}", f"{type(e).__name__}: {str(e)[:200]}; this part runs in PyTorch"))
            if strict():
                raise
            plans[part] = None
    return plans


def build_engines(cfg: dict, models_dir, log) -> dict:
    """Build (or find) EVERY TensorRT engine of the serve path first: {"encoder": file or None, "xoftr": {part: file or None} or None}. Nothing else is loaded
    yet (no PyTorch model, no feature store), so the builds have the whole RAM. The result goes to prepare_encoder(plan=) and prepare_matcher(plans=)."""
    t0 = time.monotonic()
    log(f"engines: building / locating all engines before anything large is loaded; {mem_line()}")
    plans = {"encoder": encoder_plan(cfg, models_dir, log), "xoftr": matcher_plans(cfg, models_dir, log)}
    log(f"engines: done in {time.monotonic() - t0:.0f} s; {mem_line()}")
    return plans


def prepare_matcher(cfg: dict, models_dir, log, matcher=None, plans=None):
    """The XoFTR matcher of the verify stage; with verify.engine trt, its three static parts as TensorRT engines (`plans` from build_engines; built here when not
    given; submission plan section 5, item "engines at start-up"). Each engine is then compared with the PyTorch module on fixed random inputs (cosine >= 0.97),
    else dropped; a part without a usable engine runs in PyTorch (counted, logged). A call whose shapes leave the profile also falls back to PyTorch (counted per
    candidate in the stage log)."""
    from geoloc.accel import trt_xoftr as T
    from geoloc.verify.matchers import make_matcher
    vcfg = cfg["verify"]
    mode = str(vcfg.get("engine") or "torch")
    matcher = matcher or make_matcher({**vcfg, "engine": "torch"})
    if mode not in ("trt", "trt_fp32"):
        log(f"matcher: PyTorch ({'verify.engine is ' + mode})")
        return matcher
    t_all = time.monotonic()
    if plans is None:
        plans = matcher_plans(cfg, models_dir, log)
    plans = dict(plans)
    net = matcher.model
    for part, plan in list(plans.items()):
        if plan is None:
            continue
        try:
            cos = _check_part(part, T.TrtPart(plan), net)
            log(f"matcher: {part}: TensorRT vs PyTorch cosine {cos:.5f}")
            if cos < XOFTR_MIN_COSINE:
                raise RuntimeError(f"cosine {cos:.4f} < {XOFTR_MIN_COSINE}")
        except Exception as e:                                         # noqa: BLE001
            log(f"matcher: {part}: engine dropped ({type(e).__name__}: {str(e)[:200]}); this part runs in PyTorch")
            log(fallback_line(f"matcher/{part}", f"engine dropped ({type(e).__name__}: {str(e)[:200]}); this part runs in PyTorch"))
            if strict():
                raise
            plans[part] = None
    matcher.model = T.XoftrTrt(net, plans, log=log, strict=strict())
    matcher.engine = mode
    log(f"matcher: XoFTR ready after {time.monotonic() - t_all:.0f} s; parts in TensorRT: {[p for p, v in plans.items() if v] or 'none'}"
        f"{'' if all(plans.values()) else '; in PyTorch: ' + str([p for p, v in plans.items() if not v])}")
    return matcher
