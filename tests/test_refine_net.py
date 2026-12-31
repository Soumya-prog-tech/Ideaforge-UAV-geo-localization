"""geoloc/refine/net.py: level shapes, normalisation, MobileOne re-parameterisation, ONNX export (CPU)."""

import io

import pytest
import torch

from geoloc.refine.net import MobileOneBlock, RefineNet, reparameterize


def _randomise_bn(net):
    g = torch.Generator().manual_seed(0)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            n = m.num_features
            dt = m.weight.dtype
            m.weight.data = 0.5 + torch.rand(n, generator=g).to(dt)
            m.bias.data = (torch.randn(n, generator=g) * 0.1).to(dt)
            m.running_mean = (torch.randn(n, generator=g) * 0.1).to(dt)
            m.running_var = (0.5 + torch.rand(n, generator=g)).to(dt)


def test_levels_shapes_and_normalisation():
    torch.manual_seed(0)                                                # random init + input: fixed, so the test cannot flake
    net = RefineNet().eval()
    assert net.encoder.out_channels == (48, 48, 128)
    x = torch.rand(2, 1, 64, 96)
    out = net(x)
    assert [tuple(f.shape) for f, _ in out] == [(2, 32, 64, 96), (2, 32, 32, 48), (2, 32, 16, 24)]
    assert [tuple(c.shape) for _, c in out] == [(2, 1, 64, 96), (2, 1, 32, 48), (2, 1, 16, 24)]
    for f, c in out:
        assert torch.allclose(f.norm(dim=1), torch.ones_like(f[:, 0]), atol=1e-5)
        assert (c > 0).all() and (c <= 1).all()                         # sigmoid: float32 rounds values near 1 to exactly 1.0


def test_reparameterised_net_gives_the_same_outputs():
    """float64, so the folding is checked exactly (float32 differs by rounding, about 1e-5 on the confidence)."""
    net = RefineNet().double()
    _randomise_bn(net)
    net.eval()
    fused = reparameterize(net)
    assert not any(isinstance(m, MobileOneBlock) and m.fused is None for m in fused.modules())
    assert any(isinstance(m, MobileOneBlock) and len(m.convs) == 4 for m in net.modules())       # the original is untouched (k = 4)
    x = torch.rand(2, 1, 64, 96, dtype=torch.float64)
    with torch.no_grad():
        a, b = net(x), fused(x)
    for (fa, ca), (fb, cb) in zip(a, b):
        assert (fa - fb).abs().max() < 1e-10 and (ca - cb).abs().max() < 1e-10
    n_fused = sum(p.numel() for p in fused.encoder.parameters())
    n_train = sum(p.numel() for p in net.encoder.parameters())
    assert n_fused < n_train


def test_onnx_export_of_the_fused_net():
    onnx = pytest.importorskip("onnx")
    fused = reparameterize(RefineNet())
    buf = io.BytesIO()
    torch.onnx.export(fused, torch.rand(1, 1, 64, 96), buf, opset_version=17, dynamo=False,
                      input_names=["image"], output_names=["f0", "c0", "f1", "c1", "f2", "c2"])
    m = onnx.load_from_string(buf.getvalue())
    onnx.checker.check_model(m)
    assert len(m.graph.output) == 6
