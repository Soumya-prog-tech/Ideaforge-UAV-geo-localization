"""GPU test (skipped without a CUDA device, TensorRT, onnx or the F4 checkpoint): the XoFTR backbone engine is built through the REAL start-up path,
i.e. geoloc.serve.engine.prepare_matcher -> run_build -> a child process `python -m geoloc.accel.trt_xoftr build ... --part backbone`, then loaded and checked
against PyTorch (cosine). Only the backbone ONNX is present, so the coarse and fine parts must fall back to PyTorch with one loud TRT FALLBACK line each.

    CUDA: .venv/bin/python -m pytest tests/test_trt_build_child_gpu.py -v -s        (about 1-2 min: one engine build with a narrow profile)
"""

import copy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
CKPT = Path(__file__).resolve().parents[1] / "submission/models_testonly/xoftr.ckpt"

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
    pytest.mark.skipif(not CKPT.is_file(), reason="the F4 XoFTR checkpoint is not in submission/models_testonly"),
]


def test_backbone_engine_builds_in_a_child_process_and_agrees_with_pytorch(tmp_path, monkeypatch):
    pytest.importorskip("tensorrt")
    pytest.importorskip("onnx")
    from geoloc.accel import trt_xoftr as T
    from geoloc.serve import engine
    from geoloc.verify.matchers import XoftrMatcher

    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))                    # the engine goes to $TMPDIR/trt, as in the container
    monkeypatch.delenv("UAVLOC_TRT_STRICT", raising=False)
    monkeypatch.delenv("UAVLOC_TIMING_CACHE_OUT", raising=False)
    matcher = XoftrMatcher({"matcher": "xoftr", "xoftr": {"weights": str(CKPT)}}, device="cuda")
    net = T._patch_attention(copy.deepcopy(matcher.model).cpu().eval())
    T.warm_up(net)
    models = tmp_path / "models"
    models.mkdir()
    T.export_onnx(net, "backbone", models / T.onnx_name("backbone"))        # the coarse and fine ONNX files are deliberately missing
    cfg = {"verify": {"engine": "trt_fp32", "xoftr_trt": {"profile": {"hw": [160, 448, 448]}}}, "serve": {"xoftr_build_timeout_s": 600}}
    logged = []
    m = engine.prepare_matcher(cfg, models, logged.append, matcher)
    text = "\n".join(logged)
    assert "matcher: backbone: building the TensorRT engine in a child process" in text
    assert list(m.model.parts) == ["backbone"], text
    assert (tmp_path / "tmp" / "trt").is_dir() and list((tmp_path / "tmp" / "trt").glob("xoftr_backbone_*.plan"))
    cos = [float(ln.split("cosine")[1]) for ln in logged if "matcher: backbone: TensorRT vs PyTorch cosine" in ln]
    assert cos and cos[0] >= engine.XOFTR_MIN_COSINE
    assert [ln.split(":")[0] for ln in logged if ln.startswith("TRT FALLBACK")] == ["TRT FALLBACK matcher/coarse", "TRT FALLBACK matcher/fine"]
