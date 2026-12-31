"""XoFTR in TensorRT parts (geoloc.accel.trt_xoftr): everything that does not need a GPU or TensorRT.

The engines themselves are checked on a GPU by scripts/export_xoftr_trt.py (match-level) and by the equivalence runs; here: the attention
rewrites are the same maths, the ONNX export works, a model with NO engine reproduces the original network exactly and counts every
PyTorch fallback, and the build command / key helpers behave."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

CKPT = Path(__file__).resolve().parents[1] / "submission/models_testonly/xoftr.ckpt"
needs_ckpt = pytest.mark.skipif(not CKPT.is_file(), reason="the F4 XoFTR checkpoint is not in submission/models_testonly")


@pytest.fixture(scope="module")
def net():
    from geoloc.verify.matchers import XoftrMatcher
    return XoftrMatcher({"matcher": "xoftr", "xoftr": {"weights": str(CKPT)}}, device="cpu").model.eval()


def _pair(seed=0, hq=160, wq=176, hm=240, wm=264):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((hm + 40, wm + 40)).astype(np.float32), (0, 0), 2.5)
    base = (base - base.min()) / (base.max() - base.min())
    m = base[20:20 + hm, 20:20 + wm]
    q = base[40:40 + hq, 36:36 + wq]
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a))[None, None].float()          # noqa: E731
    return to(q), to(m)


@needs_ckpt
def test_the_rewritten_attention_is_the_same_maths(net):
    from geoloc.accel import trt_xoftr as T
    ref = copy.deepcopy(net).eval()
    new = T._patch_attention(copy.deepcopy(net).eval())
    T.warm_up(ref), T.warm_up(new)
    g = torch.Generator().manual_seed(0)
    x0, x1 = torch.randn(1, 700, 256, generator=g), torch.randn(1, 1100, 256, generator=g)
    with torch.no_grad():
        a, b = ref.loftr_coarse(x0, x1), new.loftr_coarse(x0, x1)
        assert max(float((p - q).abs().max()) for p, q in zip(a, b)) < 1e-3
        win = [torch.randn(11, *s, generator=g) for s in ((1, 196), (1, 196), (9, 196), (9, 196), (25, 128), (25, 128))]
        fa, fb = T.make_modules(ref)[2](*win), T.make_modules(new)[2](*win)
        assert max(float((p - q).abs().max()) for p, q in zip(fa, fb)) < 1e-3


@needs_ckpt
def test_a_model_without_engines_equals_the_original_network_and_counts_every_fallback(net):
    from geoloc.accel.trt_xoftr import XoftrTrt
    q, m = _pair()
    d0 = {"image0": q, "image1": m}
    with torch.inference_mode():
        net(d0)
    logged = []
    wrapped = XoftrTrt(net, {}, log=logged.append)
    d1 = {"image0": q, "image1": m}
    with torch.inference_mode():
        wrapped(d1)
    assert d0["mkpts0_f"].shape == d1["mkpts0_f"].shape and len(d0["mkpts0_f"]) > 5
    assert torch.allclose(d0["mkpts0_f"], d1["mkpts0_f"], atol=1e-3) and torch.allclose(d0["mkpts1_f"], d1["mkpts1_f"], atol=1e-3)
    st = wrapped.engine_stats()
    assert st["calls"] == 1 and st["fallbacks"] == 4          # backbone twice (query, map), coarse once, fine once
    assert set(st["by_part"]) == {"backbone: no engine", "coarse: no engine", "fine: no engine"} and st["by_part"]["backbone: no engine"] == 2
    assert len(logged) == 4 and "backbone" in logged[0]
    assert wrapped.describe()["parts_in_pytorch"] == ["backbone", "coarse", "fine"]


@needs_ckpt
def test_log_is_capped_but_every_fallback_is_still_counted(net):
    from geoloc.accel.trt_xoftr import XoftrTrt
    logged = []
    w = XoftrTrt(net, {}, log=logged.append, max_log=2)
    for _ in range(5):
        w._fallback("fine", "outside the profile", (3, 4))
    assert w.engine_stats()["fallbacks"] == 5 and len(logged) == 3 and "not logged one by one" in logged[-1]


@needs_ckpt
def test_onnx_export_of_the_three_parts(net, tmp_path):
    pytest.importorskip("onnx")
    from geoloc.accel import trt_xoftr as T
    out = T.export_all_onnx(net, tmp_path)
    assert set(out) == set(T.PARTS) and all(Path(p).is_file() and Path(p).stat().st_size > 1e6 for p in out.values())
    assert (tmp_path / "xoftr_fine.onnx").name == T.onnx_name("fine")


def test_profiles_come_from_the_network_constants_and_the_cli_parses():
    from geoloc.accel import trt_xoftr as T
    p = T._profiles(None, "backbone", {**T.DEFAULT_PROFILE, "hw": (192, 384, 704)})
    assert p == {"image": ((1, 1, 192, 192), (1, 1, 384, 384), (1, 1, 704, 704))}
    c = T._profiles(None, "coarse", T.DEFAULT_PROFILE)
    assert c["x0"][0] == (1, T.DEFAULT_PROFILE["seq"][0], 256) and c["x1"][2] == (1, 16384, 256)
    f = T._profiles(None, "fine", {**T.DEFAULT_PROFILE, "m": (1, 256, 256)})                   # a fixed shape: min = opt = max for M
    assert f["f0"] == ((1, 25, 128), (256, 25, 128), (256, 25, 128)) or f["f0"][1] == f["f0"][2]
    json.dumps(T.DEFAULT_PROFILE)
