"""DINOv2 as a TensorRT engine for the ONLINE query side (features.engine: trt).

    python scripts/export_dinov2.py              # ONNX + engine (+ a check against PyTorch)
    enc = make_online_encoder(cfg)               # Dinov2TrtEncoder if features.engine is trt

The model is split. Patch embedding, the position-embedding interpolation (shape dependent, bicubic)
and the CLS / register tokens stay in PyTorch (`prepare_tokens_with_masks`); the 12 transformer blocks
plus the final norm run in TensorRT with a dynamic batch and sequence length, so ONE engine serves every
canvas size (n x n cells, n odd) of the coarse query and of CropTTA. fp16 inside the engine, like the
PyTorch encoder; the engine's input and output stay float32.

Only the unmasked forward is accelerated (query.fill zero | mean | pushpull); a masked fill (attnmask)
needs the PyTorch encoder and raises here. Offline map encoding stays on the PyTorch encoder, so the feature
store is unchanged. An engine is specific to the GPU and the TensorRT version: build it on the machine
that runs it (the file name carries both).
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from geoloc.offline.features import Dinov2Encoder

ENGINE_DIR = Path("outputs/engines")
IN_NAME, OUT_NAME = "tokens", "patch_tokens"
# optimisation profile: batch 1..16 (R rotations, CropTTA crops, or an offline tile batch of 16),
# canvases n = 17..95 cells (n * n patches) with `opt` for the typical n = 27. 95 covers the ideaforge sets (dev 29..83, held-out test up to 95 real
# cells at the 8 m level; Thermal-UAV needs <= 49). The engine file name hashes the profile, so the loader and the
# preflight only find an engine built with exactly this profile (scripts/export_dinov2.py with no --n-* options).
DEFAULT_PROFILE = {"batch": (1, 5, 16), "n": (17, 27, 95)}


def _attention_forward(self, x, is_causal: bool = False):
    """DINOv2's Attention.forward with q, k, v split on the channel axis instead of
    torch.unbind(reshape(B, N, 3, H, D), 2): the same maths, but TensorRT 10.3 computes the unbind
    version wrongly (cosine ~0.1 against PyTorch on the attention block alone; found by bisecting)."""
    import torch
    B, N, C = x.shape
    H = self.num_heads
    q, k, v = [t.reshape(B, N, H, C // H).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1)]
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=is_causal)
    return self.proj(o.transpose(1, 2).reshape(B, N, C))


def _blocks_module(model):
    """tokens (B, 1 + registers + N, C) -> patch tokens (B, N, C): the blocks and the final norm.
    The attention forward is replaced (see _attention_forward) on the model passed in."""
    import types

    import torch

    for blk in model.blocks:
        blk.attn.forward = types.MethodType(_attention_forward, blk.attn)

    class Blocks(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.blocks, self.norm, self.n_extra = m.blocks, m.norm, 1 + m.num_register_tokens

        def forward(self, t):
            for blk in self.blocks:
                t = blk(t)
            return self.norm(t)[:, self.n_extra:]
    return Blocks(model).eval()


def export_onnx(model_cfg: dict, path, opset: int = 17) -> Path:
    """Export the blocks of the fp32 PyTorch model with a dynamic batch and sequence length."""
    import torch
    base = Dinov2Encoder(model_cfg, device="cpu", fp16=False)
    m = base.model
    dummy = torch.randn(2, 1 + m.num_register_tokens + 27 * 27, base.dim)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(_blocks_module(m), (dummy,), str(path), input_names=[IN_NAME],
                          output_names=[OUT_NAME], opset_version=opset, dynamo=False,
                          dynamic_axes={IN_NAME: {0: "batch", 1: "seq"}, OUT_NAME: {0: "batch", 1: "seq"}})
    return path


def build_engine(onnx_path, engine_path, dim: int, n_extra: int, profile: dict | None = None,
                 workspace_gb: float = 1.0, fp16: bool = True, timing_cache_in=None, timing_cache_out=None) -> Path:
    """ONNX -> serialized TensorRT engine with one dynamic-shape optimisation profile.

    timing_cache_in / timing_cache_out: a TensorRT timing cache. The builder times kernel tactics and keeps the fastest; two builds
    without a cache can pick different tactics (different fp16 rounding, so slightly different features). Building with the cache of an
    earlier build on the same GPU and TensorRT version reuses its choices (the cache is only valid there: a cache from another device is
    ignored by TensorRT, and the build then times everything again)."""
    import tensorrt as trt
    prof = {**DEFAULT_PROFILE, **(profile or {})}
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i))
                                                            for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    cache = cfg.create_timing_cache(Path(timing_cache_in).read_bytes() if timing_cache_in and Path(timing_cache_in).is_file() else b"")
    cfg.set_timing_cache(cache, True)                        # True: a cache from another device/version is ignored, not an error
    p = builder.create_optimization_profile()
    shape = lambda b, n: (b, n_extra + n * n, dim)           # noqa: E731
    p.set_shape(IN_NAME, shape(prof["batch"][0], prof["n"][0]), shape(prof["batch"][1], prof["n"][1]),
                shape(prof["batch"][2], prof["n"][2]))
    cfg.add_optimization_profile(p)
    blob = builder.build_serialized_network(network, cfg)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed (see the log above)")
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(blob))
    if timing_cache_out:
        Path(timing_cache_out).parent.mkdir(parents=True, exist_ok=True)
        Path(timing_cache_out).write_bytes(bytes(cfg.get_timing_cache().serialize()))
    engine_path.with_suffix(".json").write_text(json.dumps(
        {"profile": prof, "fp16": fp16, "tensorrt": trt.__version__, "onnx": Path(onnx_path).name,
         "dim": dim, "n_extra": n_extra}, indent=2))
    return engine_path


def engine_path_for(model_cfg: dict, profile: dict | None = None, fp16: bool = True) -> Path:
    """outputs/engines/dinov2_<key>.plan; the key hashes weights, TensorRT version, GPU, precision, profile."""
    import tensorrt as trt
    import torch
    enc_name = model_cfg["name"]
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    ck = sorted(hub.glob(f"{enc_name.replace('_reg', '')}_reg*" if "_reg" in enc_name else f"{enc_name}_*"))
    wsha = hashlib.sha256(ck[0].read_bytes()).hexdigest()[:12] if ck else "noweights"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "nogpu"
    key = hashlib.sha256(json.dumps([wsha, trt.__version__, gpu, fp16, {**DEFAULT_PROFILE, **(profile or {})}],
                                    sort_keys=True).encode()).hexdigest()[:10]
    return ENGINE_DIR / f"dinov2_{enc_name}_{key}.plan"


class Dinov2TrtEncoder(Dinov2Encoder):
    """Dinov2Encoder with the transformer blocks in a TensorRT engine (unmasked forward only)."""

    def __init__(self, model_cfg: dict, engine_path=None, device: str | None = None):
        import tensorrt as trt
        super().__init__(model_cfg, device=device, fp16=False)        # fp32 front end (patch embed, pos)
        if self.device != "cuda":
            raise RuntimeError("the TensorRT encoder needs a CUDA device")
        self.model.blocks = self.torch.nn.ModuleList()                # blocks live in the engine now
        path = Path(engine_path) if engine_path else engine_path_for(model_cfg)
        if not path.exists():
            raise FileNotFoundError(f"TensorRT engine {path} not found: run "
                                    "`uv run python scripts/export_dinov2.py` on this machine first")
        self.engine_file = str(path)
        self.meta = json.loads(path.with_suffix(".json").read_text())
        self._trt = trt
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(path.read_bytes())
        self.context = self.engine.create_execution_context()
        prof = self.meta["profile"]
        self.max_batch = int(prof["batch"][2])
        self._side = self.torch.cuda.Stream()      # TensorRT is enqueued on a stream of its own (the default stream makes it warn and sync the device)
        n_extra = int(self.meta["n_extra"])
        self.seq_range = (n_extra + prof["n"][0] ** 2, n_extra + prof["n"][2] ** 2)

    def describe(self, model_cfg: dict) -> dict:
        d = super().describe(model_cfg)
        eng = Path(self.engine_file)
        return {**d, "engine": {"file": eng.name, "sha256": hashlib.sha256(eng.read_bytes()).hexdigest(),
                                "tensorrt": self._trt.__version__, "precision": "fp16" if self.meta["fp16"]
                                else "fp32", "profile": self.meta["profile"],
                                "split": "front end (patch embed, pos interp, tokens) in PyTorch fp32; "
                                         "blocks + norm in TensorRT"}}

    def _run(self, tokens):
        """tokens (B, S, C) float32 cuda -> patch tokens (B, S - n_extra, C) float32 (engine call)."""
        torch = self.torch
        b, s, c = tokens.shape
        if not self.seq_range[0] <= s <= self.seq_range[1]:
            raise ValueError(f"sequence length {s} is outside the engine profile {self.seq_range}; "
                             "rebuild with a wider --n-max / --n-min")
        cur, side = torch.cuda.current_stream(), self._side
        side.wait_stream(cur)                                      # the tokens are finished before the engine starts
        tokens.record_stream(side)
        with torch.cuda.stream(side):
            out = torch.empty((b, s - int(self.meta["n_extra"]), c), dtype=torch.float32, device=tokens.device)
            ctx = self.context
            ctx.set_input_shape(IN_NAME, tuple(tokens.shape))
            ctx.set_tensor_address(IN_NAME, tokens.data_ptr())
            ctx.set_tensor_address(OUT_NAME, out.data_ptr())
            ok = ctx.execute_async_v3(side.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execution failed")
        cur.wait_stream(side)                                      # the next kernels on the caller's stream see the finished output
        out.record_stream(cur)
        return out

    def __call__(self, tiles: np.ndarray, masks: np.ndarray | None = None,
                 mask_mode: str = "token") -> np.ndarray:
        if masks is not None:
            raise NotImplementedError("the TensorRT encoder has no masked forward: use features.engine: "
                                      "torch with query.fill attnmask")
        torch = self.torch
        b, h, w, _ = tiles.shape
        outs = []
        with torch.inference_mode():
            for i in range(0, b, self.max_batch):
                x = torch.from_numpy(np.ascontiguousarray(tiles[i:i + self.max_batch])).to(self.device)
                x = x.permute(0, 3, 1, 2).float().div_(255.0).sub_(self.mean).div_(self.std)
                t = self.model.prepare_tokens_with_masks(x).contiguous()
                outs.append(self._run(t))
            tok = torch.cat(outs) if len(outs) > 1 else outs[0]
            torch.cuda.current_stream().synchronize()
            return tok.reshape(b, h // self.patch_px, w // self.patch_px, -1).cpu().numpy()


def main(argv=None):
    """python -m geoloc.accel.trt_dinov2 build ONNX ENGINE --dim 384 --n-extra 5 [--timing-cache-in F] [--timing-cache-out F]
    (the serve start-up runs this in a child process with a time limit; scripts/trt_determinism.py runs it twice)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("onnx")
    ap.add_argument("engine")
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--n-extra", type=int, required=True)
    ap.add_argument("--timing-cache-in")
    ap.add_argument("--timing-cache-out")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--n-max", type=int, help="largest canvas (cells per side) of the profile; default 95 (tests use a small one)")
    a = ap.parse_args(argv)
    profile = {"n": (DEFAULT_PROFILE["n"][0], min(27, a.n_max), a.n_max)} if a.n_max else None
    build_engine(a.onnx, a.engine, a.dim, a.n_extra, profile=profile, fp16=not a.no_fp16,
                 timing_cache_in=a.timing_cache_in, timing_cache_out=a.timing_cache_out)
    print(a.engine)
    return 0


def make_online_encoder(cfg: dict):
    """The encoder for the online query side: features.engine torch (default) | trt.
    coarse.encoder.query: spectradino swaps in the thermal student (PyTorch only: it has no engine)."""
    fcfg = cfg["features"]
    kind = fcfg.get("engine", "torch")
    if ((cfg.get("coarse") or {}).get("encoder") or {}).get("query", "dinov2") != "dinov2":
        if kind != "torch":
            raise ValueError(f"features.engine {kind!r} is built for DINOv2 only; the SpectraDINO-T "
                             "student runs in PyTorch (features.engine: torch)")
        from geoloc.train.spectradino.encoder import make_query_encoder
        return make_query_encoder(cfg)
    if kind == "torch":
        from geoloc.offline import features     # looked up here, so a test can swap features.Dinov2Encoder
        return features.Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])
    if kind == "trt":
        return Dinov2TrtEncoder(fcfg["model"])
    raise ValueError(f"features.engine must be torch or trt, got {kind!r}")


if __name__ == "__main__":
    raise SystemExit(main())
