"""One activation buffer for every TensorRT execution context of the serve process.

A context normally owns its activation ("device") memory, sized for the largest shape of its optimisation profile. The four engines of the
serve path (DINOv2 blocks, XoFTR backbone / coarse / fine) need 1.0 + 0.5 + 0.7 + 1.1 GB, i.e. 3.2 GB, although they never run at the same time:
every call waits for the caller's stream before it starts and the caller waits for it after it finishes (trt_dinov2.Dinov2TrtEncoder._run,
trt_xoftr.TrtPart.__call__). On a Jetson with 7.6 GB shared between CPU and GPU that 3.2 GB is what makes allocations fail (NvMap error 12).
Here the contexts are created with user-managed memory and all point at one buffer of the size of the largest engine (about 1.1 GB).
The arithmetic is unchanged. UAVLOC_TRT_SHARE=0 restores one buffer per context.
"""
from __future__ import annotations

import os

_pool = None
_contexts: list = []


def make_context(engine):
    import tensorrt as trt
    import torch
    if os.environ.get("UAVLOC_TRT_SHARE", "1") == "0":
        return engine.create_execution_context()
    try:
        strategy = trt.ExecutionContextAllocationStrategy.USER_MANAGED
        need = int(engine.device_memory_size_v2)
    except AttributeError:                                              # an older TensorRT: keep one buffer per context
        return engine.create_execution_context()
    ctx = engine.create_execution_context(strategy)
    if ctx is None:
        raise RuntimeError("TensorRT could not create an execution context")
    _ensure(need, torch)
    ctx.set_device_memory(_pool.data_ptr(), _pool.numel())
    _contexts.append(ctx)
    return ctx


def _ensure(need: int, torch) -> None:
    """Grow the shared buffer to at least `need` bytes. Only runs while an engine is being loaded (no engine call is in flight)."""
    global _pool
    if _pool is not None and _pool.numel() >= need:
        return
    new = torch.empty(need + (1 << 20), dtype=torch.uint8, device="cuda")      # torch allocations are 512-byte aligned (TensorRT wants 256)
    for c in _contexts:
        c.set_device_memory(new.data_ptr(), new.numel())
    _pool = new
