"""Same inputs, same answer: process-level settings for the serve path (SPEC section 6; submission plan section 5).

    determinism.prepare_environment()      # BEFORE torch / numpy are imported (environment variables read at import)
    determinism.configure_torch()          # once, after torch is imported
    determinism.reseed()                   # at the start of EVERY image

Measured on the development laptop (scripts/serve_attribution.py, 8 frames, TensorRT 10.16, torch 2.6): with an engine file that is
already built, the same frames twice in one process, in the opposite order, and in a fresh process give bit-identical positions.
The remaining sources of run-to-run differences, and what this module does about each:
  * TensorRT: an engine BUILD times kernel tactics, so two builds can differ (different fp16 rounding in the encoder). Fix: the
    builder reads a timing cache (geoloc.accel.trt_dinov2, models/trt_timing.cache) and a prebuilt engine is preferred;
    scripts/trt_determinism.py measures the difference between builds with and without the cache.
  * cuDNN / cuBLAS: algorithm choice and split-K reductions. Fix: cudnn.benchmark off (no timing-based autotune), cudnn.deterministic,
    CUBLAS_WORKSPACE_CONFIG fixed, torch.use_deterministic_algorithms(warn_only).
  * random numbers: every library that has a global generator is reseeded with a constant before each image, so a draw cannot depend on
    what came before (the constant is not derived from the file name, the order or the time).
Nothing here reads a file name, the order of the images or a clock.
"""

import os
import random

SEED = 0
CUBLAS = ":4096:8"


def prepare_environment() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS)
    os.environ.setdefault("PYTHONHASHSEED", str(SEED))      # only takes effect for child processes; set for the record
    os.environ.setdefault("OMP_NUM_THREADS", "4")            # a reduction over threads is order dependent when the thread count varies
    os.environ.setdefault("MKL_NUM_THREADS", os.environ["OMP_NUM_THREADS"])


THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def fix_threads(n: int, log=None) -> dict:
    """Pin the number of math threads to n whatever the host has or the environment says (the preprocess: SPEC section 4, same result on a re-run).

    A BLAS / torch reduction (the PCA covariance, a CPU matmul) adds in an order that depends on the thread count, so two machines with different
    core counts, or one machine with another OMP_NUM_THREADS, would store different float16 features. Environment variables first (read when
    numpy / torch load), then, for libraries that are already loaded, threadpoolctl and torch.set_num_threads. Overrides, unlike prepare_environment.
    """
    for k in THREAD_VARS:
        os.environ[k] = str(n)
    done = []
    try:
        from threadpoolctl import threadpool_limits
        global _LIMITS
        _LIMITS = threadpool_limits(limits=n)                 # kept alive: dropping the object would restore the old limits
        done.append("threadpoolctl")
    except Exception:                                         # noqa: BLE001 - optional
        pass
    try:
        import sys
        if "torch" in sys.modules:
            sys.modules["torch"].set_num_threads(n)
            done.append("torch")
    except Exception:                                         # noqa: BLE001
        pass
    if log:
        log(f"determinism: math threads fixed to {n} ({', '.join(done) or 'environment only'})")
    return {"threads": n, "applied": done}


_LIMITS = None


def one_thread():
    """Context manager: BLAS / OpenMP math on ONE thread inside the block (the answer gates' small scikit-learn predictions).

    The gate predicts on a single row, so extra threads only add start-up and contention with the GPU / torch threads of the same
    process; the numbers are the same (measured on 30 frames of run 3a2206: identical outputs, base gate 29 -> 26 ms, V7 22 -> 21 ms
    offline). Without threadpoolctl it does nothing.
    """
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1)
    except Exception:                                         # noqa: BLE001 - optional
        import contextlib
        return contextlib.nullcontext()


def configure_torch(log=print) -> dict:
    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    stream = "default"
    try:
        if torch.cuda.is_available():
            torch.cuda.set_stream(torch.cuda.Stream())                  # TensorRT warns (and syncs the device) when enqueued on the default stream
            stream = "dedicated"
    except Exception as e:                                              # noqa: BLE001 - the default stream still works
        stream = f"default ({type(e).__name__})"
    state = {"cuda_stream": stream, "cudnn_benchmark": False, "cudnn_deterministic": True, "deterministic_algorithms": "warn_only",
             "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}
    log(f"determinism: {state}")
    return state


def reseed(seed: int = SEED) -> None:
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import cv2
        cv2.setRNGSeed(seed)
    except Exception:                                        # noqa: BLE001 - OpenCV is optional here
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:                                        # noqa: BLE001
        pass
