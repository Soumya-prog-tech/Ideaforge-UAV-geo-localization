"""TensorRT DINOv2 encoder: the patched attention is the same maths, the factory, and (when an engine and a
GPU are available) the engine against the PyTorch encoder. The engine tests skip without TensorRT / an engine."""

import types
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
from geoloc.accel.trt_dinov2 import _attention_forward, make_online_encoder   # noqa: E402

FCFG = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))["features"]
HUB = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"


def test_unknown_engine_is_rejected():
    with pytest.raises(ValueError, match="engine"):
        make_online_encoder({"features": {**FCFG, "engine": "onnx"}})


@pytest.mark.skipif(not HUB.exists(), reason="DINOv2 is not in the local torch hub cache")
def test_patched_attention_equals_the_original():
    from geoloc.offline.features import Dinov2Encoder
    attn = Dinov2Encoder(FCFG["model"], device="cpu", fp16=False).model.blocks[0].attn
    x = torch.randn(3, 5 + 17 * 17, 384)
    with torch.inference_mode():
        ref = attn(x)
        attn.forward = types.MethodType(_attention_forward, attn)
        out = attn(x)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def _engine_encoder():
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from geoloc.accel.trt_dinov2 import Dinov2TrtEncoder
    try:
        return Dinov2TrtEncoder(FCFG["model"])
    except FileNotFoundError:
        pytest.skip("no TensorRT engine built here (scripts/export_dinov2.py)")


@pytest.mark.parametrize("n,b", [(17, 2), (25, 5)])
def test_engine_matches_pytorch_encoder(n, b):
    from geoloc.offline.features import Dinov2Encoder
    enc = _engine_encoder()
    ref = Dinov2Encoder(FCFG["model"], fp16=True)
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (n * 14 // 7, n * 14 // 7, 3), dtype=np.uint8)
    tiles = np.stack([np.kron(base, np.ones((7, 7, 1), np.uint8))] * b)        # blocky, image-like canvases
    a, r = enc(tiles), ref(tiles)
    assert a.shape == r.shape == (b, n, n, 384)
    a, r = a.reshape(-1, 384), r.reshape(-1, 384)
    cos = (a * r).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(r, axis=-1))
    assert cos.mean() > 0.999 and cos.min() > 0.99


def test_engine_has_no_masked_forward():
    enc = _engine_encoder()
    with pytest.raises(NotImplementedError, match="masked"):
        enc(np.zeros((1, 238, 238, 3), np.uint8), masks=np.zeros((1, 17, 17), bool))


# ---- a call outside the engine's profile runs on PyTorch (no GPU: the engine and the PyTorch encoder are stand-ins) ----------------------

def _stub_encoder(n_max: int = 5):
    """A Dinov2TrtEncoder without __init__: profile n 3..n_max, the engine call and the PyTorch encoder replaced by recorders."""
    from geoloc.accel.trt_dinov2 import Dinov2TrtEncoder
    enc = object.__new__(Dinov2TrtEncoder)
    enc.torch, enc.device, enc.patch_px, enc.max_batch = torch, "cpu", 14, 16
    enc.mean, enc.std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    enc.meta = {"n_extra": 5, "profile": {"batch": (1, 5, 16), "n": (3, 3, n_max)}}
    enc.seq_range = (5 + 9, 5 + n_max ** 2)
    enc.model_cfg, enc.fallback_fp16, enc.n_calls, enc.fallbacks, enc.last_fallback = FCFG["model"], True, 0, 0, ""
    calls = {"engine": [], "torch": []}

    class Model:                                   # prepare_tokens_with_masks: (B, 3, H, W) -> (B, 5 + n*n, 384)
        def prepare_tokens_with_masks(self, x):
            b, _, h, w = x.shape
            return torch.zeros(b, 5 + (h // 14) * (w // 14), 384)
    enc.model = Model()

    def run(t):
        calls["engine"].append(tuple(t.shape))
        return torch.ones(t.shape[0], t.shape[1] - 5, 384)

    def fallback(tiles):
        calls["torch"].append(tiles.shape)
        b, h, w, _ = tiles.shape
        return np.full((b, h // 14, w // 14, 384), 2.0, np.float32)
    enc._run, enc.fallback = run, fallback
    return enc, calls


def test_a_canvas_inside_the_profile_runs_on_the_engine(monkeypatch):
    monkeypatch.delenv("UAVLOC_TRT_STRICT", raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: types.SimpleNamespace(synchronize=lambda: None))
    enc, calls = _stub_encoder()
    out = enc(np.zeros((10, 5 * 14, 5 * 14, 3), np.uint8))
    assert out.shape == (10, 5, 5, 384) and (out == 1).all() and calls["engine"] == [(10, 30, 384)] and not calls["torch"]
    assert enc.engine_stats() == {"calls": 1, "fallbacks": 0, "last": ""} and enc.fits(5 * 14, 5 * 14) and not enc.fits(7 * 14, 7 * 14)


def test_a_canvas_outside_the_profile_runs_on_pytorch_and_is_counted(monkeypatch):
    """253766: canvases of 97-123 cells against the old profile of 17-95. The call runs on PyTorch (the frame keeps its features)."""
    monkeypatch.delenv("UAVLOC_TRT_STRICT", raising=False)
    enc, calls = _stub_encoder()
    tiles = np.zeros((10, 7 * 14, 7 * 14, 3), np.uint8)
    out = enc(tiles)
    assert out.shape == (10, 7, 7, 384) and (out == 2).all() and calls["torch"] == [tiles.shape] and not calls["engine"]
    st = enc.engine_stats()
    assert st["calls"] == 1 and st["fallbacks"] == 1 and "sequence length 54 (7 x 7 cells) outside the engine profile (14, 30)" in st["last"]
    enc(np.zeros((2, 14, 14, 3), np.uint8))                                    # too small (1 cell): PyTorch too
    assert enc.engine_stats()["fallbacks"] == 2 and "sequence length 6" in enc.engine_stats()["last"]


def test_strict_mode_makes_the_encoder_fallback_an_error(monkeypatch):
    monkeypatch.setenv("UAVLOC_TRT_STRICT", "1")
    enc, calls = _stub_encoder()
    with pytest.raises(RuntimeError, match="UAVLOC_TRT_STRICT: PyTorch fallback for the encoder"):
        enc(np.zeros((1, 7 * 14, 7 * 14, 3), np.uint8))
    assert not calls["torch"]


def test_the_engine_call_still_refuses_a_sequence_outside_the_profile():
    """_run itself keeps its check: only __call__ routes around it."""
    from geoloc.accel.trt_dinov2 import Dinov2TrtEncoder
    enc, _ = _stub_encoder()
    with pytest.raises(ValueError, match="outside the engine profile"):
        Dinov2TrtEncoder._run(enc, torch.zeros(1, 5 + 49, 384))


def test_the_profile_is_the_one_that_builds_and_larger_canvases_fall_back():
    """n <= 95 builds on the 8 GB laptop (n <= 135 did not: ~5.4 GB of attention scratch); canvases beyond it (ideaforge_high up to 123)
    run on PyTorch per call (the tests above)."""
    from geoloc.accel.trt_dinov2 import DEFAULT_PROFILE
    assert DEFAULT_PROFILE == {"batch": (1, 5, 16), "n": (17, 27, 104)}
