"""ONNX export of the merged student matches PyTorch (skipped if onnx/onnxruntime are missing)."""

from pathlib import Path

import pytest
import torch
import yaml

from geoloc.train.spectradino import model as M

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from geoloc.train.spectradino import export as X  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs/default.yaml"))["features"]["model"]

pytestmark = pytest.mark.skipif(not (M._hub_local(CFG).exists() and M.teacher_weights_file(CFG)),
                                reason="DINOv2 weights are not in the torch hub cache")


def test_onnx_matches_pytorch_and_has_only_a_batch_axis(tmp_path):
    s = M.SpectraDinoStudent(CFG, rank=2, alpha=2)
    with torch.no_grad():
        for n, p in s.named_parameters():
            if "lora_" in n:
                p.add_(0.05 * torch.randn_like(p))
    merged = M.merge_and_export(s, tmp_path / "m.pt")
    onnx_path = X.export_onnx(merged, tmp_path / "m.onnx", height=70, width=98)     # 5 x 7 patches, non-square
    diff = X.check_onnx(merged, onnx_path, 70, 98, batch=3)
    print(f"\nONNX vs PyTorch (3 x 70 x 98): max abs diff {diff:.2e}")
    assert diff < 1e-3
    vit, _ = M.load_merged(merged, "cpu")
    x = torch.rand(2, 1, 70, 98)
    with torch.no_grad():
        plain = vit.forward_features(x)["x_norm_patchtokens"].reshape(2, 5, 7, 384)      # run-time resize
        frozen = X.PatchTokens(vit, 70, 98)(x)                                              # baked-in embedding
    assert (plain - frozen).abs().max() < 1e-5          # baking the position embedding changes nothing
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert sess.run(None, {"image": torch.rand(1, 1, 70, 98).numpy()})[0].shape == (1, 5, 7, 384)   # dynamic batch
    ops = {n.op_type for n in __import__("onnx").load(str(onnx_path)).graph.node}
    assert not any(o.startswith(("Xformers", "Custom")) for o in ops)


def test_size_must_be_a_multiple_of_the_patch(tmp_path):
    s = M.SpectraDinoStudent(CFG, rank=2, alpha=2)
    m = M.merge_and_export(s, tmp_path / "m.pt")
    with pytest.raises(ValueError, match="multiple"):
        X.export_onnx(m, tmp_path / "x.onnx", height=100, width=98)
